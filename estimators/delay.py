"""Distribution of the pool delay, for the PCC and for the fixed point.

A packet that joins VNF i while it holds x packets leaves after x + 1 exponential service times, so the distribution of the delay follows
from the rates at which packets join VNF i at each occupancy x: (kept_i(x) + a r_i(x)) p_i(x) for one scaled fixed point, averaged over the
level for the PCC. Means tolerate a coarse grid of levels, distributions do not: further scaled fixed points are computed first wherever
psi is not negligible, until neighbouring grid points differ by at most max(1, eta l).
"""
import numpy as np
from scipy.special import gammaincc


def refine_grid(result, eta=0.1, p_min=1e-10):
    """Adds scaled fixed points to result["grid"] (result of pcc); psi and all means stay as they are. Returns (added, failed)."""
    S, points = result["scaled"], result["grid"]
    levels, cum = result["levels"], np.cumsum(result["psi"])
    lo, hi = levels[np.searchsorted(cum, p_min)], levels[min(np.searchsorted(cum, 1 - p_min), len(levels) - 1)]
    added = failed = 0
    ls = sorted(points)
    for a, b in zip(ls[:-1], ls[1:]):
        if b < lo or a > hi:
            continue
        l, end = a, (points[b]["p"], np.log(points[b]["a"]))
        while True:
            new = l + max(1.0, eta * l)
            if new >= b - 0.5:
                break
            solution = S.solve(new, *(end if points[l]["a"] <= 0 else (points[l]["p"], np.log(points[l]["a"]))))
            if solution is None:
                solution = S.solve(new, *end)
            if solution is None:                        # the rest of this interval stays interpolated
                failed += 1
                break
            points[new] = dict(p=solution[0], r=S.received(solution[0]), a=np.exp(solution[3]))
            l = new
            added += 1
    return added, failed


def grid_weights(result, grid_levels):
    """Weight of every grid point in averages over the level, which interpolate linearly between the grid points."""
    return np.array([(result["psi"] * np.interp(result["levels"], grid_levels, e)).sum() for e in np.eye(len(grid_levels))])


class DelayDistribution:
    """Delay distribution of a pool from a result of pcc: of the PCC, or of the fixed point (estimator="FP").

    survival(t) = P(T > t), quantile(q) for probabilities q, mean.
    """

    def __init__(self, result, estimator="PCC", eta=0.1):
        if result["status"] != "ok":
            raise ValueError("no estimate for this pool: %s" % result["status"])
        if "refined" not in result:
            result["refined"] = refine_grid(result, eta)
        ls = np.array(sorted(result["grid"]))
        S = result["scaled"]
        if estimator == "FP":                           # all weight at the level of the fixed point
            ls = ls[[int(np.argmin(abs(ls - result["fp_level"])))]]
            weights = np.ones(1)
        else:
            weights = grid_weights(result, ls)
        self.mult, self.mu = S.mult, S.mu
        self.w = _joining_rates([result["grid"][l] for l in ls], weights, S.kept, S.mu)
        self.w = self.w[:, :np.flatnonzero((self.mult[:, None] * self.w).sum(0) > 0)[-1] + 1]
        self.stages = np.arange(1, self.w.shape[1] + 1.0)
        self.rate = (self.mult[:, None] * self.w).sum()
        self.mean = (self.mult[:, None] * self.w * self.stages[None, :] / self.mu[:, None]).sum() / self.rate
        total = self.w.sum(1, keepdims=True)
        self.used = [np.flatnonzero(self.w[c] > 1e-15 * total[c]) for c in range(len(self.mult))]

    def survival(self, t):
        t = np.atleast_1d(np.asarray(t, float))
        out = np.zeros(len(t))
        for c, x in enumerate(self.used):
            if len(x):
                out += self.mult[c] * (self.w[c, x][:, None] * gammaincc(self.stages[x][:, None], self.mu[c] * t[None, :])).sum(0)
        return out / self.rate

    def quantile(self, q, lo=1e-4, hi=1e6, points=400):
        """Quantiles for probabilities 0 < q < 1, by bisection on ln t from a grid between lo and hi, which are moved outward if needed."""
        q = np.atleast_1d(np.asarray(q, float))
        if not ((q > 0) & (q < 1)).all():
            raise ValueError("need 0 < q < 1")
        while self.survival(lo)[0] < 1 - q.min() and lo > 1e-250:
            lo /= 1e3
        while self.survival(hi)[0] > 1 - q.max() and hi < 1e250:
            hi *= 1e3
        t = np.geomspace(lo, hi, points)
        s = self.survival(t)
        out = []
        for target in 1 - q:
            i = np.searchsorted(-s, -target)
            a, b = t[max(i - 1, 0)], t[min(i, points - 1)]
            for _ in range(40):
                mid = np.sqrt(a * b)
                if self.survival(mid)[0] > target:
                    a = mid
                else:
                    b = mid
            out.append(np.sqrt(a * b))
        return np.array(out)


def delegated_share(result, estimator="PCC"):
    """Share of the client packets that are delegated, from a result of pcc: of the PCC, or of the fixed point (estimator="FP").

    VNF i delegates at rate (1 - k_i) gamma_i while it holds at least theta_i packets; for the PCC, this is averaged over the level.
    """
    if result["status"] != "ok":
        raise ValueError("no estimate for this pool: %s" % result["status"])
    S = result["scaled"]

    def share(p):
        below_theta = np.array([row[:th].sum() for row, th in zip(p, S.theta)])
        return (S.mult * (1 - S.k) * S.gamma * (1 - below_theta)).sum() / (S.mult * S.gamma).sum()
    if estimator == "FP":
        return float(share(result["fp"]["p"][S.rep]))
    ls = sorted(result["grid"])
    return float(np.interp(result["levels"], ls, [share(result["grid"][l]["p"]) for l in ls]) @ result["psi"])


def _joining_rates(points, weights, kept, mu, eps=1e-13, max_tail=20000):
    """Rate at which packets join a VNF of each class at each occupancy, with the geometric tails extended until they are below eps."""
    C, X = kept.shape
    N = X - 1
    parts, width = [], X
    for point, weight in zip(points, weights):
        if weight <= 0:
            continue
        p, b = point["p"], kept + point["a"] * point["r"]
        t = np.minimum(b[:, N] / mu, 1 - 1e-12)
        tail = (p[:, N] > 0) & (t > 0)
        need = 0
        if tail.any():
            K = np.where(tail, np.ceil(np.log(eps / np.maximum(p[:, N], 1e-300)) / np.log(np.maximum(t, 1e-300))), 0)
            need = int(min(max(K.max(), 0), max_tail))
        parts.append((weight, p, b, t, need))
        width = max(width, X + need)
    w = np.zeros((C, width))
    for weight, p, b, t, need in parts:
        w[:, :X] += weight * p * b
        if need:
            j = np.arange(1, need + 1)
            w[:, X:X + need] += weight * (p[:, N] * b[:, N])[:, None] * t[:, None] ** j[None, :]
    return w
