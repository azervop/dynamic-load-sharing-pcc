"""Existence of the fixed point without a cap (existence theorem of Section 5 of the paper).

Hold the VNFs of a set A at an infinite occupancy, and let delta^A be the delegated rates of the least fixed point of the others. For
2 <= d <= |F| - 1, nondecreasing scores that grow without bound (JSQ, SED and their variants with d candidates) and k_j gamma_j < mu_j,
a fixed point exists if and only if

    excess(A) = sum_l delta^A_l q_l(A) - sum_{j in A} (mu_j - k_j gamma_j) < 0    for every A with |A| >= d,

with q_l(A) the probability that all candidates of l lie in A. The test does not evaluate every A. It answers
  "none"    if one A has excess(A) >= 0 with lower bounds of delta^A,
  "exists"  if upper bounds of the delegated rates exclude every A,
  "undecided" otherwise, and "n/a" outside the scope of the theorem (d = 1, bounded scores such as JIQ).
Bounds: one step of the iteration with the mass beyond N moved down to N (lower) or up to infinity (upper). Excesses smaller than EPS times
the service capacity are not used.
"""
from math import comb

import numpy as np

from .policies import location_policy
from .received import ReceivedRates

EPS = 1e-9


class _Pool:
    def __init__(self, gamma, mu, k, theta, policy):
        self.gamma, self.mu, self.k = (np.asarray(v, float) for v in (gamma, mu, k))
        self.theta = np.asarray(theta, np.int64)
        self.n = len(self.gamma)
        self.policy = location_policy(policy, self.n) if isinstance(policy, str) else policy
        self.d = self.n - 1 if self.policy.all_candidates else self.policy.d
        self.delegable = (1 - self.k) * self.gamma
        self.kept = self.k * self.gamma
        self.spare = self.mu - self.kept
        self.cls = np.unique(np.c_[self.gamma, self.mu, self.k, self.theta], axis=0, return_inverse=True)[1].ravel()
        self.sets = comb(self.n - 1, self.d)
        self.eps = EPS * self.mu.sum()

    def q(self, m, inside):
        """P(all candidates of l in A) for |A| = m, with l in A or not."""
        return comb(m - 1 if inside else m, self.d) / self.sets

    def excess(self, A, delta):
        inside = np.zeros(self.n, bool)
        inside[A] = True
        m = len(A)
        return float((delta * np.where(inside, self.q(m, True), self.q(m, False))).sum() - self.spare[inside].sum())

    def worst(self, U, delta, I=()):
        """Set B with I <= B <= U and |B| >= d of the largest excess; for a given size the excess is separable, so sorting finds it."""
        best = (-np.inf, None)
        I = np.asarray(I, int)
        R = np.setdiff1d(U, I)
        for m in range(max(self.d, len(I)), len(U) + 1):
            qi, qo = self.q(m, True), (self.q(m, False) if m < self.n else 0.0)
            h = self.spare[R] + (qo - qi) * delta[R]
            B = np.r_[I, R[np.argsort(h, kind="stable")[:m - len(I)]]]
            v = self.excess(B, delta)
            if v > best[0]:
                best = (v, B)
        return best

    def rates(self, A, upper, N, inflation=1.0, tol=1e-12, max_iter=20000):
        """Lower or upper bounds of delta^A; None if the upper iteration gives no verified bound."""
        n = self.n
        inside = np.zeros(n, bool)
        inside[A] = True
        outside = np.flatnonzero(~inside)
        # column N + 1: above every finite occupancy (no mass; gives the limit of the received rate), column N + 2: infinite occupancy
        table = np.empty((n, N + 3))
        table[:, :N + 1] = np.arange(N + 1.0)[None, :] if self.policy.score is None else self.policy.score(self.mu, N)
        table[:, N + 1], table[:, N + 2] = 1e300, 1e301
        received = ReceivedRates(n, self.policy, self.mu, N, score_table=table, max_points=10 ** 6)
        p = np.zeros((n, N + 3))
        p[:, 0] = 1.0
        p[inside, 0], p[inside, N + 2] = 0.0, 1.0
        kept = np.where(np.arange(N + 1)[None, :] < self.theta[:, None], self.gamma[:, None], self.kept[:, None])

        def delta(p):
            return self.delegable * np.maximum(0.0, 1.0 - np.array([p[i, :self.theta[i]].sum() for i in range(n)]))

        def step(p, factor):
            r = received(p, delta(p))
            new = p.copy()
            for i in outside:
                b = factor * (kept[i] + r[i, :N + 1])
                t = (b[N] if upper else factor * (self.kept[i] + r[i, N + 1])) / self.mu[i]
                with np.errstate(divide="ignore"):
                    lu = np.r_[0.0, np.cumsum(np.log(b / self.mu[i]))]
                w = np.exp(lu - lu.max())
                new[i] = 0.0
                if t >= 1.0:
                    new[i, N + 2 if upper else N] = 1.0
                    continue
                head, tail = w[:N + 1], w[N + 1] / (1.0 - t)
                Z = head.sum() + tail
                new[i, :N + 1] = head / Z
                new[i, N + 2 if upper else N] += tail / Z
            return new

        for _ in range(max_iter):
            new = step(p, inflation if upper else 1.0)
            change = np.abs(new - p).max()
            p = new
            if change < tol:
                break
        if upper:                                       # a bound only if one more step of the map does not raise it
            survival = lambda p: 1.0 - np.cumsum(p[:, :N + 1], 1)
            if not (survival(step(p, 1.0)) <= survival(p) + 1e-13).all():
                return None
        return delta(p)


def has_saturated_cluster(gamma, mu, k, policy="JSQ"):
    """Condition for a saturated cluster (Section 5 of the paper): a set of VNFs is overloaded even if only the client traffic is considered, i.e. some A with |A| >= d has
    sum_l (1 - k_l) gamma_l P(all candidates of l in A) >= sum_{j in A} (mu_j - k_j gamma_j). None for d = 1."""
    pool = _Pool(gamma, mu, k, np.zeros(len(gamma), int), policy)
    return None if pool.d < 2 else bool(pool.worst(np.arange(pool.n), pool.delegable)[0] >= 0)


def existence_test(gamma, mu, k, theta, policy="JSQ", N=200, N_max=1600, max_cases=200):
    """Returns dict(verdict, A (a set that violates the condition), margin (its excess over the service capacity), N)."""
    pool = _Pool(gamma, mu, k, theta, policy)
    if (pool.spare <= 0).any():                         # a VNF whose kept traffic exceeds its service rate
        return dict(verdict="none", A=np.flatnonzero(pool.spare <= 0), margin=np.nan, N=0)
    if pool.gamma.sum() >= pool.mu.sum():
        return dict(verdict="none", A=np.arange(pool.n), margin=float(pool.gamma.sum() / pool.mu.sum() - 1), N=0)
    bounded = False
    if pool.policy.score is not None:
        s = pool.policy.score(pool.mu, 4096)
        bounded = bool((s[:, 4096] <= s[:, 2048]).any())
    if pool.d < 2 or bounded:
        return dict(verdict="n/a", A=np.array([], int), margin=np.nan, N=0)
    N = max(N, int(pool.theta.max()) + 1)
    while True:
        result, tight = _decide(pool, N, max_cases)
        if result["verdict"] != "undecided" or tight or 2 * N > N_max:
            return dict(result, N=N)
        N *= 2


def _prune(pool, U, c, I):
    """Removes the VNFs of U that cannot diverge; None if one of them is in I."""
    while len(U) >= pool.d:
        a = comb(len(U) - 1, pool.d - 1) / pool.sets
        b = comb(len(U) - 2, pool.d - 1) / pool.sets if len(U) >= 2 else 0.0
        inside = np.zeros(pool.n, bool)
        inside[U] = True
        w = np.where(inside, b, a)                      # P(j and the other candidates of l in U)
        can = pool.kept[U] + (c * w).sum() - c[U] * b >= pool.mu[U] - pool.eps
        if can.all():
            return U
        if np.isin(U[~can], I).any():
            return None
        U = U[can]
    return None


def _decide(pool, N, max_cases):
    """Cases (U, I, c): the diverging VNFs lie in U, those of I diverge, and c bounds the delegated rates from above. A case is closed when
    no set can violate the condition; otherwise one VNF either diverges (joins I) or does not (leaves U)."""
    cases, tried, gap = 0, {}, 0.0
    capacity = pool.mu.sum()

    def result(verdict, A, g):
        return dict(verdict=verdict, A=np.sort(np.asarray(A, int)), margin=float(g / capacity))

    def lower_excess(A):
        key = tuple(sorted(int(a) for a in A))
        if key not in tried:
            tried[key] = pool.excess(A, pool.rates(A, False, N))
        return tried[key]

    stack = [(np.arange(pool.n), np.array([], int), pool.delegable.copy())]
    last = -np.inf
    while stack:
        if cases >= max_cases:
            return result("undecided", U, g), gap < 1e-7 * capacity
        U, I, c = stack.pop()
        cases += 1
        closed = False
        while True:
            U = _prune(pool, U, c, I)
            if U is None:
                closed = True
                break
            g, B = pool.worst(U, c, I)
            if g < -pool.eps:
                last = max(last, g)
                closed = True
                break
            for A in (B, U):
                v = lower_excess(A)
                if v >= pool.eps:
                    return result("none", A, v), True
            upper = pool.rates(U, True, N, inflation=1 + 1e-10)
            gap = max(gap, np.inf if upper is None else pool.excess(U, upper) - lower_excess(U))
            c2 = c if upper is None else np.minimum(c, upper)
            if np.allclose(c2, c, rtol=1e-9, atol=0):
                break
            c = c2
        if closed:
            continue
        free = np.setdiff1d(B, I)
        if len(free) == 0:
            free = np.setdiff1d(U, I)
        if len(free) == 0:
            return result("undecided", U, g), gap < 1e-7 * capacity
        i = free[np.argmax(pool.spare[free] / pool.mu[free])]
        same = U[pool.cls[U] == pool.cls[i]]            # identical VNFs diverge together
        stack.append((U, np.union1d(I, same), c))
        stack.append((np.setdiff1d(U, same), I, c))
    return result("exists", np.array([], int), last), True
