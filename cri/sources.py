"""Collect posted GPU prices from free, openly licensed sources.

Everything is reduced to one small table, data/observations.csv:
  week, source, provider, tier, sku, item, kind, price, offers
`week` is the Sunday ending the week; the last reading in a week wins.
"""
import collections
import csv
import datetime as dt
import json
import statistics
import subprocess
import urllib.request
from concurrent.futures import ThreadPoolExecutor

from . import config as C

FIELDS = ["week", "asof", "source", "provider", "tier", "sku", "item", "kind", "price", "offers"]


def week_end(day):
    return day + dt.timedelta(days=6 - day.weekday())


def canonical_sku(name):
    """Map a catalog GPU name to (sku, variant), or None when out of scope."""
    n = name.upper().replace("_", "-")
    if n.startswith("A100"):
        return ("A100", n) if "80G" in n else None  # the 40 GB card is a different product
    for sku in ("H100", "H200", "B200"):
        if n == sku or n.startswith(sku + "-"):
            return (sku, n)
    return None


def _number(text):
    try:
        value = float(text)
    except (TypeError, ValueError):
        return None
    return value if value > 0 else None


def parse_catalog(text, provider, day):
    """Rows for one provider's SkyPilot vms.csv."""
    groups = collections.defaultdict(list)
    header, _, body = text.partition("\n")
    wanted = [line for line in body.splitlines() if any(s in line for s in C.SKUS)]  # skip CPU-only rows
    for row in csv.DictReader([header, *wanted]):
        sku = canonical_sku(row.get("AcceleratorName") or "")
        count = _number(row.get("AcceleratorCount"))
        if not sku or not count:
            continue
        region = row.get("Region") or ""
        place = row.get("AvailabilityZone") or region
        if provider in C.HYPERSCALERS:
            if not region.startswith("us-"):
                continue
            sku = (sku[0], f"{sku[1]}@{region}")  # track each US region, so new regions cannot move the median
        for kind, column in (("on_demand", "Price"), ("spot", "SpotPrice")):
            price = _number(row.get(column))
            if price:
                groups[sku, kind].append((price / count, row.get("InstanceType"), place))
    tier = "hyperscaler" if provider in C.HYPERSCALERS else "neocloud"
    out = []
    for ((sku, variant), kind), quotes in groups.items():
        out.append(_row(day, "skypilot", provider, tier, sku, variant, kind,
                        statistics.median(q[0] for q in quotes), len({q[1:] for q in quotes})))
    return out


def _row(day, source, provider, tier, sku, item, kind, price, offers):
    return dict(week=week_end(day).isoformat(), asof=day.isoformat(), source=source, provider=provider,
                tier=tier, sku=sku, item=item, kind=kind, price=f"{price:.4f}", offers=str(offers))


def parse_grp(payload):
    """Rows from the gpurentalprices.com daily index file (provider-level quotes)."""
    out = []
    variants = {"h100-sxm", "h100-pcie", "h100-nvl", "h200", "b200", "a100-sxm-80", "a100-pcie-80"}
    for gpu in payload["gpus"]:
        if gpu["slug"] not in ("h100", "h200", "b200", "a100") or not gpu.get("family"):
            continue
        for day in gpu["days"]:
            date = dt.date.fromisoformat(day["date"])
            for entry in day["onDemand"]["providers"]:
                provider = C.ALIASES.get(entry["provider"], entry["provider"])
                quotes = collections.defaultdict(list)
                for offer in entry["offers"]:
                    if offer["gpu"] in variants:
                        quotes[offer["gpu"]].append(float(offer["usd_hr"]))
                for item, prices in quotes.items():
                    tier = "hyperscaler" if provider in C.ADMINISTERED else "neocloud"
                    out.append(_row(date, "gpurentalprices", provider, tier, gpu["slug"].upper(), item,
                                    "on_demand", statistics.median(prices), len(prices)))
    return out


def merge(rows):
    """Keep the latest reading of each series in each week."""
    best = {}
    for r in rows:
        key = tuple(r[k] for k in ("week", "source", "provider", "sku", "item", "kind"))
        if key not in best or r["asof"] >= best[key]["asof"]:
            best[key] = r
    return [best[k] for k in sorted(best)]


def load(path=None):
    path = path or C.DATA / "observations.csv"
    if not path.exists():
        return []
    with open(path, newline="", encoding="utf8") as f:
        return list(csv.DictReader(f))


def save(rows, path=None):
    path = path or C.DATA / "observations.csv"
    path.parent.mkdir(exist_ok=True)
    with open(path, "w", newline="", encoding="utf8") as f:
        w = csv.DictWriter(f, FIELDS, lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def _get(url):
    req = urllib.request.Request(url, headers={"User-Agent": "compute-regime-index/0.1"})
    with urllib.request.urlopen(req, timeout=90) as r:
        return r.read().decode("utf8")


def fetch_live(today=None):
    """Today's reading from each source. A source that fails is reported, never invented."""
    today = today or dt.datetime.now(dt.timezone.utc).date()
    active = [p for p in C.SKYPILOT_PROVIDERS if p not in ("vast", "fluidstack")]  # those two ended upstream
    rows, errors = [], {}
    with ThreadPoolExecutor(4) as pool:
        jobs = {f"skypilot/{p}": pool.submit(lambda p=p: parse_catalog(_get(C.SKYPILOT_RAW.format(p)), p, today))
                for p in active}
        jobs["gpurentalprices"] = pool.submit(lambda: parse_grp(json.loads(_get(C.GRP_URL))))
        for name, job in jobs.items():
            try:
                rows += job.result()
            except Exception as e:
                errors[name] = repr(e)
    return rows, errors


# ---------------------------------------------------------------- history

def _git(repo, *args, **kw):
    return subprocess.run(["git", "-C", str(repo), *args], check=True, capture_output=True, **kw).stdout


def plan_backfill(log_text):
    """From `git log --raw`, choose the last catalog version of each week per provider."""
    best, when = {}, None
    for line in log_text.splitlines():
        if line.startswith("C "):
            when = int(line[2:])
        elif line.startswith(":"):
            meta, path = line.split("\t")
            _, version, provider, name = (path.split("/") + [""] * 4)[:4]
            oid = meta.split()[3]
            if name != "vms.csv" or provider not in C.SKYPILOT_PROVIDERS or not oid.strip("0"):
                continue
            schema = int(version[1:])
            if schema < 5:
                continue
            day = dt.datetime.fromtimestamp(when, dt.timezone.utc).date()
            key, rank = (provider, week_end(day)), (schema, when)
            if key not in best or rank > best[key][0]:
                best[key] = (rank, oid, day)
    return sorted((p, day, oid) for (p, _), (_, oid, day) in best.items())


def backfill(repo=None):
    """Rebuild history from the public git history of SkyPilot's price catalog."""
    repo = repo or C.CACHE / "skypilot.git"
    if not repo.exists():
        repo.parent.mkdir(exist_ok=True)
        subprocess.run(["git", "clone", "-q", "--bare", "--filter=blob:none", "--single-branch",
                        C.SKYPILOT_GIT, str(repo)], check=True)
    log = _git(repo, "log", "--format=C %ct", "--raw", "--no-abbrev", "--no-renames", "--", "catalogs/*vms.csv")
    plan = plan_backfill(log.decode())
    have = _git(repo, "--no-lazy-fetch", "cat-file", "--batch-check",
                input="\n".join(o for *_, o in plan).encode()).decode().splitlines()
    missing = sorted({l.split()[0] for l in have if l.endswith("missing")})
    for i in range(0, len(missing), 40):
        print(f"  downloading catalog versions {i + 1}-{min(i + 40, len(missing))} of {len(missing)}", flush=True)
        _git(repo, "-c", "fetch.negotiationAlgorithm=noop", "fetch", "-q", "--no-tags", "--no-write-fetch-head",
             "--filter=blob:none", "--stdin", "origin", input=("\n".join(missing[i:i + 40]) + "\n").encode())
    rows = []
    for (provider, day, _), text in zip(plan, _read_blobs(repo, [o for *_, o in plan])):
        rows += parse_catalog(text, provider, day)
    return rows


def _read_blobs(repo, oids):
    """Stream many files out of one git process."""
    with subprocess.Popen(["git", "-C", str(repo), "cat-file", "--batch"], stdin=subprocess.PIPE,
                          stdout=subprocess.PIPE) as proc:
        for oid in oids:
            proc.stdin.write(oid.encode() + b"\n")
            proc.stdin.flush()
            size = int(proc.stdout.readline().split()[2])
            yield proc.stdout.read(size).decode("utf8", "replace")
            proc.stdout.read(1)
        proc.stdin.close()
