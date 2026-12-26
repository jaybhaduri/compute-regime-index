"""Data in, index out."""
import csv
import datetime as dt
import json
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from . import config as C, dashboard, model as M, prices, sources

ALTERNATIVE_PRIORS = {
    "regimes last twice as long": M.Prior(stay_steps=13),
    "regimes last 4 months": M.Prior(stay_steps=4),
    "smaller typical moves": M.Prior(mean=((-0.02, -0.03), (0, 0), (0.02, 0.03))),
    "larger typical moves": M.Prior(mean=((-0.045, -0.075), (0, 0), (0.045, 0.075))),
}


def matrix(feats):
    return M.to_steps(np.array([[np.nan if r[k] is None else r[k] for k in M.INPUTS] for r in feats], float))


def _as_of(y):
    params = M.fit(y)
    return len(y) - 1, M.filter_weekly(y, params)[-1], params


def walk_forward(y):
    """Re-estimate every week on data up to that week only, then read off that week's probability."""
    with ProcessPoolExecutor(max_workers=4) as pool:
        return list(pool.map(_as_of, [y[:t + 1] for t in range(C.BURN_IN_WEEKS, len(y))], chunksize=8))


def scoreboard(y, walk, rent):
    """Out-of-sample test: did the regime-weighted forward beat two simple forecasts?"""
    result = []
    for name, steps in C.HORIZONS.items():
        errors = {"regime": [], "no_change": [], "one_regime": []}
        for t, prob, params in walk:
            later = t + steps * M.STEP
            if later >= len(rent):
                break
            actual = np.log(rent[later] / rent[t])
            errors["regime"].append(np.log(M.forward(prob, params, steps, 1.0)[0]) - actual)
            errors["no_change"].append(-actual)
            errors["one_regime"].append(np.nanmean(y[:t + 1, 0]) * steps - actual)
        n = len(errors["regime"])
        if n:
            result.append(dict(horizon=name, forecasts=n, independent=max(1, n // (steps * M.STEP)),
                               **{f"{k}_mae": float(np.mean(np.abs(v))) for k, v in errors.items()},
                               **{f"{k}_bias": float(np.mean(v)) for k, v in errors.items()}))
    return result


def residual_bands(prob, params):
    """GPU value at a loan's end as a percentage of its value today, overall and by regime on that date."""
    a = C.RESIDUAL
    life = round(a["earning_years"] * 52 / M.STEP)
    offsets = {"12 months": 13, "24 months": 26}
    x, states = M.simulate(prob, params, max(offsets.values()) + life)
    years = np.arange(x.shape[1]) * M.STEP / 52
    rent = np.exp(x) * (1 - a["ageing_per_year"]) ** years
    cash = np.maximum(rent - a["opex_share"], 0)

    def value(start):
        disc = (1 + a["discount_rate"]) ** -(np.arange(1, life + 1) * M.STEP / 52)
        return cash[:, start + 1:start + 1 + life] @ disc

    today, out = float(np.mean(value(0))), []
    for name, start in offsets.items():
        v = 100 * value(start) / today
        by_state = {s: float(np.median(v[states[:, start - 1] == k])) if (states[:, start - 1] == k).sum() > 50 else None
                    for k, s in enumerate(M.STATES)}
        p10, p50, p90 = np.percentile(v, [10, 50, 90])
        out.append(dict(at=name, p10=float(p10), p50=float(p50), p90=float(p90), by_regime=by_state))
    return out


def _score_without(job):
    rows, provider, start, last = job
    feats, _ = prices.features([r for r in rows if r["provider"] != provider], None)
    feats = [r for r in feats if start <= r["week"] <= last]
    if not feats or feats[-1]["week"] != last:
        return provider, None
    y = matrix(feats)
    return provider, float(M.score(M.filter_weekly(y, M.fit(y))[-1]))


def sensitivity(rows, feats):
    """How far the latest score moves under other assumptions, or without any one provider."""
    y = matrix(feats)
    priors = {k: float(M.score(M.filter_weekly(y, M.fit(y, p))[-1])) for k, p in ALTERNATIVE_PRIORS.items()}
    start, last = feats[0]["week"], feats[-1]["week"]
    jobs = [(rows, p, start, last) for p in sorted({r["provider"] for r in rows})]
    with ProcessPoolExecutor(max_workers=4) as pool:
        without = {p: s for p, s in pool.map(_score_without, jobs, chunksize=4) if s is not None}
    values = list(priors.values()) + list(without.values())
    return dict(low=min(values), high=max(values), priors=priors, without_provider=without)


def _write(name, rows):
    with open(C.DATA / name, "w", newline="", encoding="utf8") as f:
        w = csv.DictWriter(f, list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows([{k: (f"{v:.4f}" if isinstance(v, float) else v) for k, v in r.items()} for r in rows])


def publish(entry):
    """Append today's value. A date already published is never rewritten."""
    path = C.DATA / "published.csv"
    old = path.read_text(encoding="utf8").splitlines() if path.exists() else []
    if any(line.startswith(entry["date"] + ",") for line in old):
        return False
    with open(path, "a", newline="", encoding="utf8") as f:
        w = csv.DictWriter(f, list(entry), lineterminator="\n")
        if not old:
            w.writeheader()
        w.writerow(entry)
    return True


def build(asof=None, errors=None, official=False):
    rows = sources.load()
    path = C.DATA / "anchor.json"
    if not path.exists():
        path.write_text(json.dumps(prices.make_anchor(rows), indent=1) + "\n", encoding="utf8")
    feats, quality = prices.features(rows, json.loads(path.read_text(encoding="utf8")))
    feats = [r for r in feats if r["week"] >= C.MODEL_START]
    asof = asof or max(r["asof"] for r in rows)
    y, rent = matrix(feats), [r["rent_index"] for r in feats]
    walk = walk_forward(y)
    _, prob, params = walk[-1]
    last = feats[-1]

    levels = {s: (last[f"usd_{s}"], prices.level(rows, last["week"], s)[1]) for s in C.SKUS}
    forwards = {}
    for s, (usd, n) in levels.items():
        if usd:
            forwards[s] = dict(now=usd, providers=n, forward={
                name: dict(usd=float(f), by_regime={k: float(v) for k, v in zip(M.STATES, cond)})
                for name, steps in C.HORIZONS.items() for f, _, cond in [M.forward(prob, params, steps, usd)]})

    history = []
    done = {t: (p, q) for t, p, q in walk}
    for t, r in enumerate(feats):
        p, q = done.get(t, (None, None))
        history.append(dict(week=r["week"], score=float(M.score(p)) if p is not None else "",
                            **{s: float(p[k]) if p is not None else "" for k, s in enumerate(M.STATES)},
                            volatility=M.volatility(p, q) if p is not None else "",
                            rent_index=r["rent_index"], spot_index=r["spot_index"],
                            **{f"usd_{s}": r[f"usd_{s}"] if r[f"usd_{s}"] else "" for s in C.SKUS},
                            providers=r["providers"], raising=r["raising"], cutting=r["cutting"]))

    band = sensitivity(rows, feats)
    value = float(M.score(prob))
    spot_moved = [r["week"] for r in feats if r["d_spot"]]
    latest = dict(
        date=asof, score=value, band=[min(band["low"], value), max(band["high"], value)],
        regime=M.STATES[int(np.argmax(prob))], probabilities={s: float(prob[k]) for k, s in enumerate(M.STATES)},
        next_month={s: float(v) for s, v in zip(M.STATES, prob @ params.P)},
        transition=params.P.tolist(), typical_weeks=dict(zip(M.STATES, M.durations(params.P).tolist())),
        monthly_drift=dict(zip(M.STATES, params.mu[:, 0].tolist())),
        volatility=M.volatility(prob, params),
        volatility_by_regime={s: M.volatility(np.eye(3)[k], params) for k, s in enumerate(M.STATES)},
        forwards=forwards, residual=residual_bands(prob, params), scoreboard=scoreboard(y, walk, rent),
        gauges=dict(providers=last["providers"], raising=last["raising"], cutting=last["cutting"],
                    largest_provider_share=1 / last["providers"] if last["providers"] else None,
                    rent_4_weeks=float(np.exp(y[-1, 0]) - 1), spot_4_weeks=float(np.exp(y[-1, 1]) - 1)),
        quality=dict(quotes_dropped=quality["dropped"], failed_sources=errors or {}, last_spot_move=spot_moved[-1]),
        sensitivity=band)
    _write("history.csv", history)
    (C.DATA / "latest.json").write_text(json.dumps(latest, indent=1) + "\n", encoding="utf8")
    if official:
        publish(dict(date=asof, score=f"{value:.1f}", regime=latest["regime"],
                     **{s: f"{latest['probabilities'][s]:.3f}" for s in M.STATES},
                     volatility=f"{latest['volatility']:.4f}",
                     **{f"usd_{s}": f"{levels[s][0]:.3f}" if levels[s][0] else "" for s in C.SKUS},
                     h100_12m_forward=f"{forwards['H100']['forward']['12 months']['usd']:.3f}",
                     providers=last["providers"], failed_sources=" ".join(errors or {})))
    dashboard.write(latest, history)
    print(f"{asof}: score {value:.0f} (range {latest['band'][0]:.0f}-{latest['band'][1]:.0f}), {latest['regime']}")
    return latest


def backfill():
    """Rebuild all history from the public archives, then build the index."""
    rows = sources.backfill()
    live, errors = sources.fetch_live()
    sources.save(sources.merge(rows + live))
    build(errors=errors)


def update():
    """The daily run: read today's prices, publish today's value."""
    old = sources.load()
    if not old:
        raise SystemExit("No history yet. Run: python -m cri backfill")
    live, errors = sources.fetch_live()
    if len(errors) > 3 or "gpurentalprices" in errors:
        raise SystemExit(f"Too many sources failed, nothing published: {errors}")
    today = dt.datetime.now(dt.timezone.utc).date()
    # Past weeks are frozen: a source that rewrites its own history cannot change ours.
    newest = max(r["week"] for r in old)
    rows = sources.merge(old + [r for r in live if r["week"] >= newest and r["asof"] <= today.isoformat()])
    sources.save(rows)
    build(asof=today.isoformat(), errors=errors, official=True)
