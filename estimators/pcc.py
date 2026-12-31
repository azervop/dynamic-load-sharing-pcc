"""Pool-Congestion Chain (PCC): Algorithm 2 of the paper, with the functions of Algorithms S1 and S2 of the Supplementary Material.

Scaled fixed points: the received rates of the fixed point are multiplied by a scale a, and a is chosen so that the mean total occupancy
equals a given level l. The level moves as a birth-death process with rates
    up(l) = Lambda - V(l),    down(l) = B(l) - V(l),
with B the service rate of the pool at level l and V the covariance of the total occupancy and the service rate within the level. The
estimates are averages over the scaled fixed points, weighted by the stationary distribution psi of the level.
"""
import numpy as np
from numba import njit

from .fixed_point import EPS_N, INITIAL_CAP, MAX_CAP, fixed_point, independent_of_cap, pool_arrays
from .policies import location_policy
from .received import ReceivedRates, binomials, common_score_rates, quadrature

EPS_S = 1e-5                     # tolerance of a scaled fixed point
NATS = 14.0                      # the grid ends where psi has fallen to exp(-NATS) of its maximum
MAX_ITER_S, STALL, MEMORY = 2000, 100, 5      # iterations; give up if the change has not halved within STALL; depth of Anderson acceleration
MAX_GRID = 300
CUT = 45.0                       # a distribution is summed until it has fallen by exp(-CUT) from its maximum


def _classes(gamma, mu, k, theta):
    """Classes of identical VNFs, single VNFs first: (class of each VNF, VNFs per class, one VNF of each class)."""
    _, first, cls, count = np.unique(np.c_[gamma, mu, k, theta.astype(float)], axis=0, return_index=True, return_inverse=True,
                                     return_counts=True)
    order = np.argsort(count > 1, kind="stable")
    position = np.empty_like(order)
    position[order] = np.arange(len(order))
    return position[cls.ravel()], count[order].astype(np.float64), first[order]


@njit(cache=True)
def _received_compiled(p, gamma, k, theta, mult, n, all_candidates, d, un, uw, binom):
    C, X = p.shape
    capped = np.zeros((C, X + 1))
    delta = np.zeros(C)
    for j in range(C):
        acc = 0.0
        for x in range(X - 1):
            capped[j, x] = p[j, x]
            acc += p[j, x]
        capped[j, X - 1] = max(0.0, 1.0 - acc)
        below = 0.0
        for x in range(theta[j]):
            below += p[j, x]
        delta[j] = (1 - k[j]) * gamma[j] * max(0.0, 1.0 - below)
    return common_score_rates(capped, delta, mult, n, all_candidates, d, un, uw, binom, 1e-14)[:, :X]


@njit(cache=True)
def _distributions(kept, r, log_a, mu):
    """Birth-death distributions with arrival rates kept + a r: (p, tail ratios, means, variances, False if a tail ratio reaches 1)."""
    C, X = kept.shape
    N = X - 1
    p = np.zeros((C, X))
    t = np.empty(C)
    mean = np.empty(C)
    var = np.empty(C)
    a = np.exp(log_a)
    lp = np.empty(X)
    for j in range(C):
        t[j] = (kept[j, N] + r[j, N] * a) / mu[j]
        if t[j] >= 1.0:
            return p, t, mean, var, False
        lp[0] = 0.0
        top = 0.0
        K = N
        for x in range(1, X):
            b = (kept[j, x - 1] + r[j, x - 1] * a) / mu[j]
            if b <= 0.0:
                K = x - 1
                break
            lp[x] = lp[x - 1] + np.log(b)
            if lp[x] > top:
                top = lp[x]
            elif lp[x] < top - CUT and b < 1.0:
                K = x
                break
        Z = 0.0
        m1 = 0.0
        m2 = 0.0
        for x in range(K + 1):
            w = np.exp(lp[x] - top)
            p[j, x] = w
            Z += w
            m1 += x * w
            m2 += x * x * w
        if K == N:                                      # geometric tail beyond N
            pN = p[j, N]
            s = t[j]
            c = 1.0 - s
            Z += pN * s / c
            m1 += pN * (N * s / c + s / c ** 2)
            m2 += pN * (N * N * s / c + (2 * N + 1) * s / c ** 2 + 2 * s * s / c ** 3)
        for x in range(K + 1):
            p[j, x] /= Z
        mean[j] = m1 / Z
        var[j] = m2 / Z - mean[j] ** 2
    return p, t, mean, var, True


@njit(cache=True)
def _find_scale(kept, r, mu, mult, level, log_a):
    """ln a for which the mean total occupancy equals level: bracketed secant, with the variance as the first slope."""
    hi = 60.0
    lo = min(log_a, 0.0) - 50.0
    log_a = min(log_a, hi - 1e-9)
    previous = 0.0
    f_previous = 0.0
    have = False
    for _ in range(200):
        p, t, mean, var, ok = _distributions(kept, r, log_a, mu)
        if not ok:
            hi = log_a
            log_a = 0.5 * (lo + hi)
            have = False
            continue
        f = (mult * mean).sum() - level
        if abs(f) < 1e-9 * max(1.0, level):
            return log_a, p, t, mean, True
        if f > 0:
            hi = log_a
        else:
            lo = log_a
        slope = (f - f_previous) / (log_a - previous) if have and log_a != previous else (mult * var).sum()
        previous = log_a
        f_previous = f
        have = True
        step = log_a - f / max(slope, 1e-300)
        log_a = step if lo < step < hi else 0.5 * (lo + hi)
        if hi - lo < 1e-14:
            break
    p, t, mean, var, ok = _distributions(kept, r, log_a, mu)
    return log_a, p, t, mean, ok and abs((mult * mean).sum() - level) < 1e-6 * max(1.0, level)


@njit(cache=True)
def _scaled_fp_compiled(level, p0, log_a, gamma, mu, k, theta, mult, kept, n, all_candidates, d, un, uw, binom):
    """ScaledFP of Algorithm S1 for a common score, with Anderson acceleration on the entries that carry mass at the start."""
    C, X = p0.shape
    start = p0.ravel()
    idx = np.flatnonzero(start > 1e-12)
    L = len(idx)
    sw = np.empty(L)
    for e in range(L):
        sw[e] = np.sqrt(mult[idx[e] // X])
    inputs = np.zeros((MEMORY + 1, L))
    outputs = np.zeros((MEMORY + 1, L))
    m = 0
    p = p0.copy()
    last = p0.copy()
    have_last = False
    accelerated = False
    best = np.inf
    best_it = 0
    mean = np.zeros(C)
    t = np.zeros(C)
    for it in range(MAX_ITER_S):
        r = _received_compiled(p, gamma, k, theta, mult, n, all_candidates, d, un, uw, binom)
        log_a2, new, t2, mean2, ok = _find_scale(kept, r, mu, mult, level, log_a)
        if not ok:
            if accelerated and have_last:               # continue from the last iterate without acceleration
                p = last.copy()
                m = 0
                accelerated = False
                continue
            return False, p, mean, t, log_a
        log_a = log_a2
        mean = mean2
        t = t2
        change = np.abs(new - p).max()
        if change < EPS_S:
            return True, new, mean, t, log_a
        if change < 0.5 * best:
            best = change
            best_it = it
        elif it - best_it > STALL:
            return False, p, mean, t, log_a
        if m == MEMORY + 1:
            inputs[:-1] = inputs[1:]
            outputs[:-1] = outputs[1:]
            m -= 1
        fp = p.ravel()
        fn = new.ravel()
        for e in range(L):
            inputs[m, e] = fp[idx[e]]
            outputs[m, e] = fn[idx[e]]
        m += 1
        last = new.copy()
        have_last = True
        p = new.copy()
        accelerated = False
        if m >= 2:
            F = outputs[:m] - inputs[:m]
            dF = F[1:] - F[:-1]
            dG = outputs[1:m] - outputs[:m - 1]
            dFw = dF * sw
            A = dFw @ dFw.T
            for i in range(A.shape[0]):
                A[i, i] = A[i, i] * (1 + 1e-10) + 1e-300
            c = np.linalg.solve(A, dFw @ (F[m - 1] * sw))
            step = outputs[m - 1] - c @ dG
            flat = p.ravel()
            for e in range(L):
                flat[idx[e]] = max(step[e], 0.0)
            accelerated = True
    return False, p, mean, t, log_a


class ScaledFixedPoints:
    """Scaled fixed points of one pool for one cap. Identical VNFs are computed once if the score is common to all VNFs."""

    def __init__(self, gamma, mu, k, theta, policy, N):
        n = self.n = len(gamma)
        self.policy = policy
        self.common = policy.score is None
        if self.common:
            self.cls, self.mult, rep = _classes(gamma, mu, k, theta)
            self.un, self.uw = quadrature(n, policy)
            self.binom = binomials(n + 1)
        else:
            self.cls, self.mult, rep = np.arange(n), np.ones(n), np.arange(n)
            self.received_scored = ReceivedRates(n, policy, mu, N)
        self.rep = rep
        self.gamma, self.mu, self.k, self.theta = gamma[rep].copy(), mu[rep].copy(), k[rep].copy(), theta[rep].copy()
        x = np.arange(N + 1)
        self.kept = np.where(x[None, :] < self.theta[:, None], self.gamma[:, None], (self.k * self.gamma)[:, None]).astype(np.float64)

    def _kernel(self):
        return self.n, self.policy.all_candidates, 1 if self.policy.all_candidates else self.policy.d, self.un, self.uw, self.binom

    def received(self, p):
        if self.common:
            return _received_compiled(np.ascontiguousarray(p), self.gamma, self.k, self.theta, self.mult, *self._kernel())
        below = np.where(self.theta == 0, 0.0, np.cumsum(p, 1)[np.arange(self.n), np.maximum(self.theta - 1, 0)])
        return self.received_scored(p, (1 - self.k) * self.gamma * np.maximum(0.0, 1.0 - below))

    def solve(self, level, p, log_a):
        """Scaled fixed point at `level`, started from p and ln a: (p, means, tail ratios, ln a), or None if the solver fails."""
        if self.common:
            ok, q, mean, t, la = _scaled_fp_compiled(float(level), np.ascontiguousarray(p, dtype=np.float64), float(log_a), self.gamma, self.mu,
                                                     self.k, self.theta, self.mult, self.kept, *self._kernel())
            return (q, mean, t, la) if ok else None
        p, inputs, outputs, accelerated, last, best, best_it = np.array(p, float), [], [], False, None, np.inf, 0
        for it in range(MAX_ITER_S):
            la, new, t, mean, ok = _find_scale(self.kept, self.received(p), self.mu, self.mult, float(level), float(log_a))
            if not ok:
                if accelerated and last is not None:
                    p, inputs, outputs, accelerated = last, [], [], False
                    continue
                return None
            log_a = la
            change = np.abs(new - p).max()
            if change < EPS_S:
                return new, mean, t, log_a
            if change < 0.5 * best:
                best, best_it = change, it
            elif it - best_it > STALL:
                return None
            inputs.append(p.ravel())
            outputs.append(new.ravel())
            last = new
            if len(inputs) > MEMORY + 1:
                inputs.pop(0)
                outputs.pop(0)
            p, accelerated = new, False
            if len(inputs) >= 2:
                G = np.array(outputs)
                F = G - np.array(inputs)
                dF, dG = np.diff(F, axis=0), np.diff(G, axis=0)
                A = dF @ dF.T
                A[np.diag_indices_from(A)] *= 1 + 1e-10
                try:
                    c = np.linalg.solve(A, dF @ F[-1])
                except np.linalg.LinAlgError:
                    c = np.zeros(len(dF))
                p, accelerated = np.maximum(G[-1] - c @ dG, 0.0).reshape(new.shape), True
        return None


def _level_quantities(p, r, kept, a, mult, mu):
    """Quantities of one scaled fixed point, from its distributions on 0..N: service rate B, same-VNF part of V, covariance sigma_i of
    occupancy and kept rate (minus that of occupancy and delegated rate) and correlation time nu_i, by the forward recursion for H_i."""
    X = p.shape[1]
    x = np.arange(X)
    b = kept + a * r
    q = p / p.sum(1, keepdims=True)
    mean = (q * x).sum(1)
    idle = q[:, 0]
    mean_kept = (q * kept).sum(1, keepdims=True)
    sigma = (q * x * kept).sum(1) - mean * mean_kept[:, 0]
    partial = np.cumsum(q * (kept - mean_kept), 1)
    den = q * b
    dH = np.where(den > 1e-200, -partial / np.maximum(den, 1e-200), 0.0)
    H = np.zeros_like(p)
    H[:, 1:] = np.cumsum(dH[:, :-1], 1)
    cov_H = (q * x * H).sum(1) - mean * (q * H).sum(1)
    nonzero = np.abs(sigma) > 1e-14
    nu = np.where(nonzero, np.maximum(cov_H / np.where(nonzero, sigma, 1.0), 0.0), 0.0)
    return dict(B=(mult * mu * (1 - idle)).sum(), same=(mult * mu * idle * mean).sum(), sigma=sigma, nu=nu, idle=idle,
                var_n=(mult * ((q * x ** 2).sum(1) - mean ** 2)).sum())


def _level_distribution(grid, Lambda, mult, fp_level):
    """LevelDistribution of Algorithm S1: values of the level, psi, B at these values, and whether psi ends or is negligible at the top."""
    l, B = grid["level"], grid["B"]
    dB = np.maximum(np.gradient(B, l), 1e-9) if len(l) > 2 else np.full(len(l), 1e-9)
    chi = grid["nu"] / np.maximum(grid["nu"] + (1 / dB)[:, None], 1e-300)
    # Cov(n_i, delta_i) = -Cov(n_i, kept_i), since kept_i + delta_i = gamma_i
    V = grid["same"] - (mult[None, :] * grid["sigma"] * grid["nu"] / np.maximum(grid["nu"] + (1 / dB)[:, None], 1e-300)).sum(1)
    base = fp_level - np.floor(fp_level - l[0])
    L = int(np.floor(l[-1] - base))
    levels = base + np.arange(L + 1.0)
    if levels[0] > l[0] + 1e-9:
        levels = np.r_[l[0], levels]
        L += 1
    B_y, V_y = np.interp(levels, l, B), np.interp(levels, l, V)
    up = np.maximum(Lambda - V_y, 0.0)
    up[0] = max(Lambda - B_y[0], 0.0)
    down = up + B_y - Lambda
    lp = np.zeros(L + 1)
    top = L
    for y in range(1, L + 1):
        if up[y - 1] <= 1e-14:
            top = y - 1
            break
        lp[y] = lp[y - 1] + np.log(up[y - 1]) - np.log(max(down[y], 1e-12))
    lp[top + 1:] = -np.inf
    lp -= lp[:top + 1].max()
    psi = np.exp(lp)
    psi /= psi.sum()
    return dict(levels=levels, psi=psi, B=B_y, V=V_y, chi=chi, finished=top < L or lp[top] < -NATS)


def _pcc_at_cap(gamma, mu, k, theta, policy, fp):
    """Algorithm 2 for the cap of the fixed point fp, without the restart for a larger cap."""
    n, Lambda, N = len(gamma), gamma.sum(), fp["N"]
    nan = np.full(n, np.nan)

    def failed(status):
        return dict(status=status, N=N, mean_occupancy=np.nan, mean_delay=np.nan, E_n=nan, E_T=nan, P_idle=nan, cap_ok=False)

    S = ScaledFixedPoints(gamma, mu, k, theta, policy, N)
    mult, cls = S.mult, S.cls
    zero = np.zeros_like(S.kept)
    fp_level = float(fp["mean_occupancy"])
    p0, t0, mean0, _, ok = _distributions(S.kept, zero, 0.0, S.mu)
    if not ok:
        return failed("no fixed point")
    lowest = float((mult * mean0).sum())                # l_0: no VNF receives delegated packets

    def estimates(mean, E_n, P_idle, **more):
        throughput = mu * (1 - P_idle)
        E_T = np.where(throughput > 1e-12, E_n / np.where(throughput > 1e-12, throughput, 1), 0.0)
        return dict(status="ok", N=N, mean_occupancy=mean, mean_delay=mean / Lambda, E_n=E_n, E_T=E_T, P_idle=P_idle, fp_level=fp_level, **more)

    if (mult * (1 - S.k) * S.gamma).sum() <= 0.0:       # no delegation: independent VNFs
        one = np.array([lowest])
        return estimates(lowest, mean0[cls], p0[:, 0][cls], beyond=0.0, levels=one, psi=np.ones(1), scaled=S,
                         grid={lowest: dict(p=p0, r=zero, a=1.0)})

    points = {}

    def add(level, solution):
        p, mean, t, log_a = solution
        r, a = S.received(p), np.exp(log_a)
        tail = (S.kept[:, -1] + a * r[:, -1]) / S.mu
        points[level] = dict(_level_quantities(p, r, S.kept, a, mult, S.mu), level=level, p=p, r=r, a=a, log_a=log_a, E_n=mean,
                             beyond=p[:, -1] * tail / (1 - tail))

    def arrays():
        ls = sorted(points)
        return {f: np.array([points[l][f] for l in ls]) for f in ("level", "B", "same", "sigma", "nu", "E_n", "idle", "beyond")}

    solution = S.solve(fp_level, fp["p"][S.rep], 0.0)
    if solution is None:
        return failed("no scaled fixed point")
    add(fp_level, solution)
    p0 = np.ascontiguousarray(p0)
    tail = S.kept[:, -1] / S.mu
    points[lowest] = dict(_level_quantities(p0, zero, S.kept, 0.0, mult, S.mu), level=lowest, p=p0, r=zero, a=0.0, log_a=-np.inf, E_n=mean0,
                          beyond=p0[:, -1] * tail / (1 - tail))

    # ExtendGrid of Algorithm S2: downward
    l, h = fp_level, 1.0
    while l > lowest + 1e-3 and len(points) < MAX_GRID:
        new = max(l - h, lowest + 0.25 * min(l - lowest, 1.0)) if l - h <= lowest else l - h
        solution = S.solve(new, points[l]["p"], points[l]["log_a"])
        if solution is None:
            break
        add(new, solution)
        l, h = new, 2 * h
        if l - lowest < 0.3:
            break
    # upward, until psi ends or is negligible
    l, h = fp_level, 1.0
    while len(points) < MAX_GRID:
        new = l + h
        solution = S.solve(new, points[l]["p"], points[l]["log_a"])
        if solution is None:
            if h <= 1.0:
                break
            h /= 2
            continue
        add(new, solution)
        l, h = new, 2 * h
        if new > fp_level + 8 and _level_distribution(arrays(), Lambda, mult, fp_level)["finished"]:
            break
    # refinement, twice
    for _ in range(2):
        ls = sorted(points)
        wide = [(a, b) for a, b in zip(ls[:-1], ls[1:]) if b - a > 1 and (b - a) * abs(np.log(points[b]["B"] / points[a]["B"])) > 1]
        if not wide or len(points) >= MAX_GRID:
            break
        for a, b in wide:
            solution = S.solve(0.5 * (a + b), points[b]["p"], points[b]["log_a"])
            if solution is not None:
                add(0.5 * (a + b), solution)

    grid = arrays()
    Y = _level_distribution(grid, Lambda, mult, fp_level)
    levels, psi = Y["levels"], Y["psi"]

    def average(field):
        return np.array([np.interp(levels, grid["level"], grid[field][:, j]) for j in range(len(mult))]) @ psi

    return estimates((psi * levels).sum(), average("E_n")[cls], average("idle")[cls], beyond=float(average("beyond").max()), levels=levels,
                     psi=psi, B=Y["B"], V=Y["V"], scaled=S, grid=points)


def pcc(gamma, mu, k, theta, policy="JSQ", N=INITIAL_CAP, N_max=MAX_CAP, eps_N=EPS_N, fp=None):
    """PCC estimates of a pool. fp: a result of fixed_point for the same pool, if it is already known.

    Returns a dict: status ("ok", or the reason why there is no estimate, as in fixed_point; "no scaled fixed point": solver failure),
    mean_occupancy, mean_delay, E_n, E_T, P_idle (per VNF), N, cap_ok (False: the result depends on the cap), levels and psi (values and
    distribution of the level), B and V at these values, fp (the fixed point), grid and scaled (used by estimators.delay).
    """
    gamma, mu, k, theta = pool_arrays(gamma, mu, k, theta)
    policy = location_policy(policy, len(gamma)) if isinstance(policy, str) else policy
    if fp is None:
        fp = fixed_point(gamma, mu, k, theta, policy, N, N_max, eps_N)
    while True:
        if fp["status"] != "ok":
            return {f: fp[f] for f in ("status", "N", "mean_occupancy", "mean_delay", "E_n", "E_T", "P_idle", "cap_ok")} | dict(fp=fp)
        r = _pcc_at_cap(gamma, mu, k, theta, policy, fp)
        r["fp"] = fp
        if r["status"] != "ok":
            return r
        N = r["N"]
        r["cap_ok"] = r["beyond"] < eps_N and (fp["beyond"] < eps_N or independent_of_cap(gamma, mu, k, policy, N))
        if r["cap_ok"] or 2 * N > N_max:
            return r
        fp = fixed_point(gamma, mu, k, theta, policy, 2 * N, N_max, eps_N, check_existence=False)
