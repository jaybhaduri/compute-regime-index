"""Every number in the paper. Run from the repo root: python paper/experiments.py

Reads the frozen copy of the data in this folder, so the output does not change as the daily index grows.
Writes results.json, series.dat (figures) and tables.tex (tables).
"""
import csv
import datetime as dt
import gzip
import io
import json
import pathlib
import sys

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from cri import config as C, model as M, pipeline as PL, prices  # noqa: E402

HERE = ROOT / "paper"


def load():
    rows = list(csv.DictReader(io.StringIO(gzip.decompress((HERE / "observations.csv.gz").read_bytes()).decode("utf8"))))
    feats, quality = prices.features(rows, json.loads((HERE / "anchor.json").read_text(encoding="utf8")))
    return rows, [r for r in feats if r["week"] >= C.MODEL_START], quality


def steps(feats, keys):
    return M.to_steps(np.array([[np.nan if r[k] is None else r[k] for k in keys] for r in feats], float))


def latest(y, prior=M.Prior()):
    params = M.fit(y, prior)
    return M.score(M.filter_weekly(y, params)), params


def forecasts(y, walk, rent):
    """Signed log errors per horizon and forecaster, all made with data available at the forecast date."""
    out = {}
    for name, h in C.HORIZONS.items():
        e = {k: [] for k in ("regime", "no change", "average trend", "momentum")}
        for t, prob, params in walk:
            later = t + h * M.STEP
            if later >= len(rent):
                break
            actual = np.log(rent[later] / rent[t])
            e["regime"].append(np.log(M.forward(prob, params, h, 1.0)[0]) - actual)
            e["no change"].append(-actual)
            e["average trend"].append(np.nanmean(y[:t + 1, 0]) * h - actual)
            # AR(1) on 4-week moves, fitted on the past only and iterated forward.
            past = y[:t + 1, 0]
            a, b = past[:-M.STEP], past[M.STEP:]
            ok = ~np.isnan(a) & ~np.isnan(b)
            slope, icpt = np.polyfit(a[ok], b[ok], 1) if ok.sum() > 10 and np.ptp(a[ok]) > 0 else (0.0, 0.0)
            move, total = past[-1] if not np.isnan(past[-1]) else 0.0, 0.0
            for _ in range(h):
                move = icpt + slope * move
                total += move
            e["momentum"].append(total - actual)
        out[name] = {k: np.array(v) for k, v in e.items()}
    return out


def block_interval(d, block, n=5000, seed=1):
    """90% interval for a mean by circular block bootstrap; blocks span the forecast overlap."""
    rng, T = np.random.default_rng(seed), len(d)
    starts = rng.integers(0, T, (n, int(np.ceil(T / block))))
    idx = (starts[:, :, None] + np.arange(block)).reshape(n, -1)[:, :T] % T
    return np.percentile(d[idx].mean(axis=1), [5, 95])


def monthly_average_options(params, spot=1.0, months=(3, 6, 12), n=200_000):
    """Real-world distribution of a one-month average rent, from each starting regime, against a single lognormal
    with the same mean and variance. Weekly points inside the averaging month share that step's regime."""
    out = {}
    for k, state in enumerate(M.STATES):
        for m in months:
            h = {3: 3, 6: 6, 12: 13}[m]
            x, s = M.simulate(np.eye(3)[k], params, h, n=n, seed=11)
            rng = np.random.default_rng(5)
            # Brownian bridge between step ends gives the four weekly prices in the final step.
            a, b, sd = x[:, -2], x[:, -1], np.sqrt(params.var[s[:, -1], 0])
            w = np.cumsum(rng.standard_normal((n, 4)) * 0.5, axis=1)
            u = np.arange(1, 5) / 4
            path = a[:, None] + (b - a)[:, None] * u + sd[:, None] * (w - u * w[:, [-1]])
            avg = spot * np.exp(path).mean(axis=1)
            mean, logsd = avg.mean(), np.sqrt(np.log(1 + avg.var() / avg.mean() ** 2))
            z = np.log(avg)
            row = dict(mean=mean, vol=logsd / np.sqrt(h * M.STEP / 52), skew=float(((z - z.mean()) ** 3).mean() / z.std() ** 3))
            for label, strike, sign in (("put80", 0.8 * mean, -1), ("atm", mean, 1), ("call120", 1.2 * mean, 1)):
                mixture = np.maximum(sign * (avg - strike), 0).mean()
                g = np.random.default_rng(9).standard_normal(n)
                single = np.maximum(sign * (mean * np.exp(logsd * g - logsd ** 2 / 2) - strike), 0).mean()
                row[label] = dict(regime=100 * mixture / mean, lognormal=100 * single / mean)
            out[f"{state} {m}m"] = row
    return out


def screener(feats):
    """Agreement with an openly licensed H100 index (Compute Screener, CC BY 4.0)."""
    with open(HERE / "compute_screener_h100.csv", newline="") as f:
        other = {dt.date.fromisoformat(r["date"]): float(r["usd_per_gpu_hour"]) for r in csv.DictReader(f)}
    pairs = []
    for r in feats:
        end = dt.date.fromisoformat(r["week"])
        days = [d for d in other if 0 <= (end - d).days < 7]
        if days:
            pairs.append((r["usd_H100"], other[max(days)]))
    a = np.log(np.array(pairs))
    return dict(weeks=len(a), level=float(np.corrcoef(a.T)[0, 1]),
                change=float(np.corrcoef((a[M.STEP:] - a[:-M.STEP]).T)[0, 1]))


def tables(R):
    def tab(name, lines):
        return "\\newcommand{\\" + name + "}{%\n" + " \\\\\n".join(lines) + " \\\\}\n"

    pct = lambda x, n=1: f"{100 * x:.{n}f}"
    names = ["Glut", "Balance", "Scarcity"]
    params = [" & ".join([names[k], *(f"${100 * R['mu'][k][i]:+.1f}$ & {100 * R['sd'][k][i]:.1f}" for i in (0, 1)),
                          *(f"{v:.3f}" for v in R["P"][k]), f"{R['weeks_in_state'][k]:.0f}", pct(R["stationary"][k], 0)])
              for k in range(3)]
    ablation = [" & ".join([k.capitalize(), f"{v['latest']:.0f}", f"{v['corr']:.2f}", f"{v['mad']:.1f}"])
                for k, v in R["ablation"].items()]
    forecast = []
    for h, r in R["forecast"].items():
        d = lambda k: f"{r[k]['mae']:.1f} [${r[k]['diff'][1]:+.1f}$, ${r[k]['diff'][2]:+.1f}$]"
        forecast.append(" & ".join([h, str(r["n"]), str(r["independent"]), f"{r['regime']['mae']:.1f}", d("no change"),
                                    d("average trend"), d("momentum"), f"${r['regime']['bias']:+.1f}$"]))
    options = []
    for s, name in zip(M.STATES, names):
        for m in (6, 12):
            r = R["options"][f"{s} {m}m"]
            options.append(" & ".join([name, str(m), f"{r['mean']:.2f}", pct(r["vol"], 0), f"${r['skew']:+.2f}$",
                                       *(f"{r[k][j]:.2f}" for k in ("put80", "atm", "call120") for j in ("regime", "lognormal"))]))
    forwards = [" & ".join([name, *(f"{R['forward'][s][h]:.3f}" for h in C.HORIZONS), *(pct(v, 0) for v in R["vol"][s])])
                for s, name in zip(M.STATES, names)]
    return (tab("ParamRows", params) + tab("AblationRows", ablation) + tab("ForecastRows", forecast)
            + tab("OptionRows", options) + tab("ForwardRows", forwards))


def main():
    rows, feats, quality = load()
    y, rent = PL.matrix(feats), np.array([r["rent_index"] for r in feats])
    weeks = [r["week"] for r in feats]
    walk = PL.walk_forward(y)
    params = walk[-1][2]
    R = dict(n_rows=len(rows), n_weeks=len(feats), first=weeks[0], last=weeks[-1], scored=len(walk),
             dropped=quality["dropped"], mu=params.mu.tolist(), sd=np.sqrt(params.var).tolist(), P=params.P.tolist(),
             weeks_in_state=M.durations(params.P).tolist(), prob=walk[-1][1].tolist(),
             stationary=np.linalg.matrix_power(params.P, 500)[0].tolist(),
             series=len({(r["source"], r["provider"], r["sku"], r["item"], r["kind"]) for r in rows}),
             providers=len({r["provider"] for r in rows}))
    n = [r["providers"] for r in feats]
    pre = [k for k, w in zip(n, weeks) if w < "2026-07-05"]
    R["providers_before_jul26"] = [min(pre), max(pre)]
    R["providers_now"] = n[-1]

    score = np.array([M.score(p) for _, p, _ in walk])
    label = np.array([int(np.argmax(p)) for _, p, _ in walk])
    R["weeks_by_state"] = np.bincount(label, minlength=3).tolist()
    R["score_change"] = [float(np.abs(np.diff(score)).mean()), float(np.abs(np.diff(score)).max())]
    R["switches"] = int((np.diff(label) != 0).sum())
    years = {}
    for (t, _, _), s, k in zip(walk, score, label):
        years.setdefault(weeks[t][:4], []).append((s, k))
    R["by_year"] = {yr: dict(mean=float(np.mean([a for a, _ in v])), states=np.bincount([b for _, b in v], minlength=3).tolist())
                    for yr, v in years.items()}

    # Ablations, scored against the baseline path fitted on the full sample.
    base, _ = latest(y)
    ok = ~np.isnan(base)
    ok[:C.BURN_IN_WEEKS] = False
    def compare(s):
        return dict(latest=float(s[-1]), corr=float(np.corrcoef(base[ok], s[ok])[0, 1]), mad=float(np.abs(base[ok] - s[ok]).mean()))
    rent_only, spot_only = y.copy(), y.copy()
    rent_only[:, 1], spot_only[:, 0] = np.nan, np.nan
    stock = M.Prior(mean=((-.03, -.05, .1), (0, 0, 0), (.03, .05, -.1)), sd=(.03, .06, .35))
    R["ablation"] = {"rent only": compare(latest(rent_only)[0]), "spot only": compare(latest(spot_only)[0]),
                     "plus listings": compare(latest(steps(feats, M.INPUTS + ("d_stock",)), stock)[0]),
                     **{k: compare(latest(y, p)[0]) for k, p in PL.ALTERNATIVE_PRIORS.items()}}
    d_stock = np.array([r["d_stock"] for r in feats if r["d_stock"] is not None])
    R["listing_sd"] = float(d_stock.std())
    band = PL.sensitivity(rows, feats)
    R["leave_one_out"] = [min(band["without_provider"].values()), max(band["without_provider"].values())]

    # Forecast test.
    errors = forecasts(y, walk, rent)
    R["forecast"] = {}
    for name, e in errors.items():
        block = C.HORIZONS[name] * M.STEP
        r = dict(n=len(e["regime"]), independent=len(e["regime"]) // block)
        for k, v in e.items():
            r[k] = dict(mae=100 * float(np.abs(v).mean()), bias=100 * float(v.mean()))
            if k != "regime":
                lo, hi = block_interval(np.abs(e["regime"]) - np.abs(v), block)
                r[k]["diff"] = [100 * float((np.abs(e["regime"]) - np.abs(v)).mean()), 100 * float(lo), 100 * float(hi)]
        R["forecast"][name] = r

    # Forward and volatility by regime, and averages for futures and options.
    R["forward"] = {s: {h: float(M.forward(np.eye(3)[k], params, n_, 1.0)[0]) for h, n_ in C.HORIZONS.items()}
                    for k, s in enumerate(M.STATES)}
    R["vol"] = {s: [M.volatility(np.eye(3)[k], params, n_) for n_ in (1, 3, 6, 13)] for k, s in enumerate(M.STATES)}
    R["leave_scarcity"] = [float(1 - np.linalg.matrix_power(params.P, n_)[2, 2]) for n_ in (1, 3, 6, 13)]
    R["options"] = monthly_average_options(params)
    eig = np.linalg.eigvals(params.P)
    R["eigenvalues"] = np.real(eig).tolist()
    lam, V = np.linalg.eig(params.P)
    G = np.real(V @ np.diag(np.log(lam)) @ np.linalg.inv(V))
    R["generator"] = G.tolist()
    R["generator_valid"] = bool((G - np.diag(np.diag(G)) >= -1e-9).all())

    # External level check: the only outside figures used are ones the vendor published openly.
    at = {w: r for w, r in zip(weeks, feats)}
    a, b = at["2025-11-30"], at["2026-11-29"]
    R["levels"] = {s: [a[f"usd_{s}"], b[f"usd_{s}"], 100 * (b[f"usd_{s}"] / a[f"usd_{s}"] - 1), feats[-1][f"usd_{s}"]] for s in C.SKUS}
    R["screener"] = screener(feats)
    (HERE / "tables.tex").write_text(tables(R), encoding="utf8", newline="\n")
    (HERE / "results.json").write_text(json.dumps(R, indent=1), encoding="utf8", newline="\n")
    spot = [r["spot_index"] / feats[0]["spot_index"] * 100 for r in feats]
    with open(HERE / "series.dat", "w", newline="\n") as f:
        f.write("t score h100 spot glut balanced scarcity\n")
        for t, p, _ in walk:
            y0, m0, d0 = map(int, weeks[t].split("-"))
            f.write(f"{y0 + (m0 - 1) / 12 + (d0 - 1) / 365:.4f} {M.score(p):.2f} {feats[t]['usd_H100']:.4f} {spot[t]:.2f} "
                    f"{p[0]:.4f} {p[1]:.4f} {p[2]:.4f}\n")
    return R


if __name__ == "__main__":
    print(json.dumps(main()))
