"""Three-state Gaussian hidden Markov model with Bayesian priors (MAP-EM).

States are ordered 0 glut, 1 balanced, 2 scarcity. Missing inputs are simply skipped (their density is
marginalised out), which lets short series join when they start. Only the filtered probability, which
uses data up to that week, is ever published.
"""
from dataclasses import dataclass

import numpy as np

STATES = ("glut", "balanced", "scarcity")
INPUTS = ("d_rent", "d_spot")
STEP = 4  # weeks per model step


@dataclass(frozen=True)
class Prior:
    """What we believe before seeing data. Values are 4-week log changes."""
    mean: tuple = ((-0.03, -0.05), (0.0, 0.0), (0.03, 0.05))
    sd: tuple = (0.03, 0.06)
    mean_weight: float = 6.0    # prior means count as this many 4-week steps of evidence
    sd_weight: float = 12.0
    stay_steps: float = 6.5     # prior belief: a regime lasts about half a year
    stay_strength: float = 13.0


@dataclass
class Params:
    mu: np.ndarray      # (3, d)
    var: np.ndarray     # (3, d)
    P: np.ndarray       # (3, 3), P[i, j] = Pr(next = j | now = i)
    start: np.ndarray


def prior_transition(prior):
    stay = 1 - 1 / prior.stay_steps
    P = np.array([[stay, 0.9 * (1 - stay), 0.1 * (1 - stay)],
                  [0.5 * (1 - stay), stay, 0.5 * (1 - stay)],
                  [0.1 * (1 - stay), 0.9 * (1 - stay), stay]])
    return P


def initial(prior):
    sd = np.array(prior.sd)
    return Params(np.array(prior.mean, float), np.tile(sd ** 2, (3, 1)), prior_transition(prior), np.full(3, 1 / 3))


def log_density(y, params):
    """(T, 3) log likelihood of each week in each state; NaN inputs contribute nothing."""
    z = -0.5 * (np.log(2 * np.pi * params.var)[None] + (y[:, None, :] - params.mu[None]) ** 2 / params.var[None])
    return np.where(np.isnan(z), 0.0, z).sum(axis=2)


def hamilton_filter(y, params):
    """Filtered probabilities (T, 3), one-step predictions and the log likelihood."""
    logb = log_density(y, params)
    peak = logb.max(axis=1, keepdims=True)
    b = np.exp(logb - peak)
    filt, pred = np.empty_like(b), np.empty_like(b)
    p, ll = params.start, 0.0
    for t in range(len(b)):
        pred[t] = p
        joint = p * b[t]
        total = joint.sum()
        filt[t] = joint / total
        ll += np.log(total) + peak[t, 0]
        p = filt[t] @ params.P
    return filt, pred, ll


def smooth(filt, pred, P):
    """Backward pass. Used only inside estimation, never published."""
    T = len(filt)
    gamma, xi = np.empty_like(filt), np.zeros((3, 3))
    gamma[-1] = filt[-1]
    for t in range(T - 2, -1, -1):
        ratio = gamma[t + 1] / pred[t + 1]
        pair = filt[t][:, None] * P * ratio[None]
        gamma[t] = pair.sum(axis=1)
        xi += pair
    return gamma, xi


def to_steps(weekly):
    """(T, d) weekly moves -> (T, d) trailing 4-week moves. Posted prices change in occasional jumps, so
    single weeks say little. Rows t, t-4, t-8, ... do not overlap; see `phases`."""
    y = np.full(weekly.shape, np.nan)
    for t in range(STEP - 1, len(weekly)):
        window = weekly[t - STEP + 1:t + 1]
        enough = (~np.isnan(window)).sum(axis=0) >= 2
        y[t] = np.where(enough, np.nansum(window, axis=0), np.nan)
    return y


def phases(y):
    """The four interleaved, non-overlapping 4-week histories inside a trailing 4-week series."""
    return [np.arange(k, len(y), STEP) for k in range(STEP - 1, 2 * STEP - 1) if k < len(y)]


def filter_weekly(y, params):
    """Filtered probabilities for every week, each using only its own non-overlapping history."""
    out = np.full((len(y), 3), np.nan)
    for idx in phases(y):
        out[idx] = hamilton_filter(y[idx], params)[0]
    return out


def fit(y, prior=Prior(), iterations=200, tol=1e-6):
    """MAP-EM on trailing 4-week moves: Baum-Welch with conjugate priors on means, variances and transitions."""
    params = initial(prior)
    m0, v0 = np.array(prior.mean, float), np.array(prior.sd) ** 2
    A0 = prior_transition(prior) * prior.stay_strength
    parts = [y[idx] for idx in phases(y)]
    used = np.concatenate(parts)
    seen, filled = ~np.isnan(used), np.nan_to_num(used)
    for _ in range(iterations):
        # The four histories describe the same months, so each counts for a quarter.
        gammas, xi = [], np.zeros((3, 3))
        for part in parts:
            filt, pred, _ = hamilton_filter(part, params)
            g, x = smooth(filt, pred, params.P)
            gammas.append(g / len(parts))
            xi += x / len(parts)
        gamma = np.concatenate(gammas)
        n = gamma.T @ seen
        k = prior.mean_weight
        mu = (gamma.T @ filled + k * m0) / (n + k)
        square = np.stack([(gamma[:, [s]] * seen * (filled - mu[s]) ** 2).sum(axis=0) for s in range(3)])
        nu = prior.sd_weight
        var = (square + k * (mu - m0) ** 2 + nu * v0) / (n + nu)
        P = xi + A0
        P /= P.sum(axis=1, keepdims=True)
        # Keep the labels meaning what they say: rents fall fastest in glut, rise fastest in scarcity.
        order = np.argsort(mu[:, 0])
        new = Params(mu[order], var[order], P[np.ix_(order, order)], np.full(3, 1 / 3))
        moved = max(np.abs(new.mu - params.mu).max(), np.abs(new.P - params.P).max())
        params = new
        if moved < tol:
            break
    return params


def score(prob):
    """0-100: glut 0, balanced 50, scarcity 100, weighted by probability."""
    return 100 * (np.asarray(prob) @ np.array([0.0, 0.5, 1.0]))


def durations(P):
    """Expected weeks in each regime once in it: 1 / (1 - p_kk) steps."""
    return STEP / (1 - np.diag(P))


def forward(prob, params, steps, spot):
    """Regime-weighted forward for the rent level `steps` 4-week steps ahead.

    Returns (forward, state probabilities at the horizon, E[S | state at the horizon]). The path of
    regimes is integrated exactly: each step the state moves by P and the level grows by that state's
    expected factor, so sum_k [pi P^h]_k E[S | s=k] equals the forward.
    """
    growth = np.exp(params.mu[:, 0] + params.var[:, 0] / 2)
    mass, value = np.asarray(prob, float), np.asarray(prob, float) * spot
    for _ in range(steps):
        mass = mass @ params.P
        value = (value @ params.P) * growth
    return value.sum(), mass, value / mass


def volatility(prob, params, steps=1):
    """Annualised rent volatility over the next `steps`, including uncertainty about the regime."""
    # Track E[1], E[X], E[X^2] of the cumulative log move X, by state.
    m0 = np.asarray(prob, float)
    m1, m2 = np.zeros(3), np.zeros(3)
    mu, var = params.mu[:, 0], params.var[:, 0]
    for _ in range(steps):
        m0, m1, m2 = m0 @ params.P, m1 @ params.P, m2 @ params.P
        m2 = m2 + 2 * mu * m1 + (mu ** 2 + var) * m0
        m1 = m1 + mu * m0
    return float(np.sqrt((m2.sum() - m1.sum() ** 2) * 52 / STEP / steps))


def simulate(prob, params, steps, n=4000, seed=7):
    """Simulated cumulative log rent moves, (n, steps + 1), and the state paths (n, steps)."""
    rng = np.random.default_rng(seed)
    state = rng.choice(3, size=n, p=np.asarray(prob) / np.sum(prob))
    cdf = params.P.cumsum(axis=1)
    x, states = np.zeros((n, steps + 1)), np.empty((n, steps), int)
    sd = np.sqrt(params.var[:, 0])
    for t in range(steps):
        state = np.minimum((rng.random(n)[:, None] > cdf[state]).sum(axis=1), 2)
        states[:, t] = state
        x[:, t + 1] = x[:, t] + params.mu[state, 0] + sd[state] * rng.standard_normal(n)
    return x, states
