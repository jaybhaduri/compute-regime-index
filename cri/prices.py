"""Turn raw quotes into weekly market signals.

Matched-model method: a price change is only measured between two readings of the *same* provider and
product. Items are averaged within a provider first, then across providers, so each provider has one
equal vote however many products it lists.
"""
import collections
import datetime as dt
import math

from . import config as C


def _changes(rows, end, stop=None, spread=False):
    """{week: {provider: mean log change}}, plus the number of quotes dropped as relistings.

    With `spread`, a move above MAX_WEEKLY_MOVE is not dropped but counted in weekly instalments of at most that size.
    Dropping it would let a provider raise its price in steps, return to the start in one jump, and leave the rises in
    the index for good.

    A posted price stands until it is changed, so a product with no new reading this week counts as
    "no change" for up to MAX_GAP_WEEKS. Leaving it out would let one provider's move swing the average.
    """
    series = collections.defaultdict(dict)
    for r in rows:
        series[r["source"], r["provider"], r["sku"], r["item"], r["kind"]][r["week"]] = float(r["price"])
    out, dropped = collections.defaultdict(lambda: collections.defaultdict(list)), 0
    for (source, provider, sku, *_), points in series.items():
        last = (stop or {}).get((source, provider, sku), end)
        weeks, owed = sorted(w for w in points if w <= last), 0.0
        for a, b in zip(weeks, weeks[1:] + [None]):
            start = dt.date.fromisoformat(a)
            gap = (dt.date.fromisoformat(b or last) - start).days // 7
            quiet = min(gap - 1 if b else gap, C.MAX_GAP_WEEKS)
            for k in range(1, quiet + 1):
                step = min(max(owed, -C.MAX_WEEKLY_MOVE), C.MAX_WEEKLY_MOVE)
                owed -= step
                out[(start + dt.timedelta(weeks=k)).isoformat()][provider].append(step)
            if not b or gap > C.MAX_GAP_WEEKS:
                continue
            move = math.log(points[b] / points[a]) + owed
            if spread:
                step = min(max(move, -C.MAX_WEEKLY_MOVE), C.MAX_WEEKLY_MOVE)
                owed = move - step
                out[b][provider].append(step)
                continue
            if abs(move) > C.MAX_WEEKLY_MOVE:
                dropped += 1
                continue
            out[b][provider].append(move)
    return {w: {p: sum(v) / len(v) for p, v in d.items()} for w, d in out.items()}, dropped


def _mean(xs):
    xs = list(xs)
    return sum(xs) / len(xs) if xs else None


def _scaled(x, scale):
    return x * scale if x is not None and scale else None


def week_range(first, last):
    d, end = dt.date.fromisoformat(first), dt.date.fromisoformat(last)
    while d <= end:
        yield d.isoformat()
        d += dt.timedelta(days=7)


def level(rows, week, sku, tier="neocloud"):
    """Typical on-demand price: the mean of the middle half of providers, and how many providers there are."""
    cutoff = (dt.date.fromisoformat(week) - dt.timedelta(weeks=C.MAX_GAP_WEEKS)).isoformat()
    latest, stop = {}, handover(rows)
    for r in rows:
        if r["week"] > stop.get((r["source"], r["provider"], r["sku"]), r["week"]):
            continue
        if (r["sku"] == sku and r["tier"] == tier and r["kind"] == "on_demand" and cutoff < r["week"] <= week
                and r["provider"] != "shadeform"):
            key = (r["provider"], r["source"], r["item"])
            if key not in latest or r["week"] > latest[key][0]:
                latest[key] = (r["week"], float(r["price"]))
    per = collections.defaultdict(list)
    for (provider, *_), (_, price) in latest.items():
        per[provider].append(price)
    values = sorted(sum(v) / len(v) for v in per.values())
    if not values:
        return None, 0
    n = len(values)
    middle = values[n // 4:n - n // 4]
    return sum(middle) / len(middle), n


def make_anchor(rows, weeks=13):
    """Dollar level for each GPU on the base date, averaged over the last quarter so that no single week or
    provider list decides it. Computed once, then frozen in data/anchor.json: afterwards the dollar index moves
    only when the same provider changes the price of the same GPU, never because the provider list changed."""
    table, _ = features(rows, {})
    base = table[-1]["week"]
    usd = {}
    for s in C.SKUS:
        ratios = [level(rows, r["week"], s)[0] / r[f"idx_{s}"] for r in table[-weeks:]]
        usd[s] = round(sum(ratios) / len(ratios) * table[-1][f"idx_{s}"], 4)
    return dict(week=base, usd=usd)


def handover(rows):
    """Where both sources cover a provider's GPU, stop using the older source once the newer one starts."""
    first = {}
    for r in rows:
        if r["source"] == "gpurentalprices":
            key = ("skypilot", r["provider"], r["sku"])
            first[key] = min(r["week"], first.get(key, r["week"]))
    return first


def features(rows, anchor):
    """Weekly table of the model inputs and the rental index levels."""
    rent_rows = [r for r in rows if r["tier"] == "neocloud" and r["kind"] == "on_demand"
                 and r["provider"] != "shadeform"]
    spot_rows = [r for r in rows if r["tier"] == "hyperscaler" and r["kind"] == "spot"]
    stock_rows = [r for r in rows if r["provider"] in C.STOCK_LISTS and r["kind"] == "on_demand"
                  and r["source"] == "skypilot"]
    end = max(r["week"] for r in rows)
    stop = handover(rows)
    rent, dropped = _changes(rent_rows, end, stop, spread=True)
    per_sku = {s: _changes([r for r in rent_rows if r["sku"] == s], end, stop, spread=True)[0] for s in C.SKUS}
    spot, spot_dropped = _changes(spot_rows, end)
    spot_seen = {r["week"] for r in spot_rows}

    stock = collections.defaultdict(lambda: collections.defaultdict(int))
    for r in stock_rows:
        stock[r["provider"]][r["week"]] += int(r["offers"])

    weeks = sorted({r["week"] for r in rent_rows + spot_rows})
    out, chain, sku_chain = [], 100.0, {s: 100.0 for s in C.SKUS}
    spot_chain = 100.0
    for w in week_range(weeks[0], weeks[-1]):
        prev = (dt.date.fromisoformat(w) - dt.timedelta(days=7)).isoformat()
        moves = rent.get(w, {})
        d_rent, d_spot = _mean(moves.values()), (
            _mean(spot.get(w, {}).values()) if w in spot_seen else None)
        d_stock = _mean(math.log((1 + s[w]) / (1 + s[prev])) for s in stock.values() if w in s and prev in s)
        chain *= math.exp(d_rent or 0)
        spot_chain *= math.exp(d_spot or 0)
        row = dict(week=w, d_rent=d_rent, d_spot=d_spot, d_stock=d_stock, providers=len(moves),
                   raising=sum(m > 0.001 for m in moves.values()), cutting=sum(m < -0.001 for m in moves.values()),
                   rent_index=chain, spot_index=spot_chain)
        for s in C.SKUS:
            sku_chain[s] *= math.exp(_mean(per_sku[s].get(w, {}).values()) or 0)
            started = any(w0 <= w for w0 in per_sku[s])
            row[f"idx_{s}"] = sku_chain[s] if started else None
        out.append(row)
    if anchor:
        base = next(r for r in out if r["week"] == anchor["week"])
        for s in C.SKUS:
            scale = anchor["usd"][s] / base[f"idx_{s}"] if base[f"idx_{s}"] else None
            for row in out:
                row[f"usd_{s}"] = _scaled(row[f"idx_{s}"], scale)
    return out, dict(dropped=dropped + spot_dropped)
