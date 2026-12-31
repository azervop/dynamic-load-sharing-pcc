"""Rates at which the VNFs of a pool receive delegated packets when the VNFs are independent:

    r_i(x) = sum_{j != i} delta_j Phi_ji(x),

with Phi_ji(x) the probability that a packet delegated by j goes to i while i holds x packets. Ties are broken by one uniform variable per
candidate, so that Phi_ji(x) is an integral over u in [0, 1] of the elementary symmetric polynomial of degree d - 1 in the values
g_c(u) = P(f_c(n_c) > f_i(x)) + u P(f_c(n_c) = f_i(x)), c not in {i, j}. The integrand is a polynomial in u, and Gauss-Legendre quadrature
with ceil(d / 2) points is exact; at most MAX_POINTS points are used when every other VNF is a candidate.
"""
from math import comb

import numpy as np
from numba import njit

MAX_POINTS = 24


def gauss_legendre(points):
    """Nodes and weights on [0, 1]."""
    x, w = np.polynomial.legendre.leggauss(points)
    return 0.5 * (x + 1), 0.5 * w


def quadrature(n, policy, max_points=MAX_POINTS):
    if policy.all_candidates:
        return gauss_legendre(max(1, min(max_points, -(-(n - 1) // 2))))
    return gauss_legendre(max(1, -(-policy.d // 2)))


def binomials(n):
    B = np.zeros((n + 1, n + 1))
    for a in range(n + 1):
        B[a, 0] = 1.0
        for b in range(1, a + 1):
            B[a, b] = B[a - 1, b - 1] + B[a - 1, b]
    return B


@njit(cache=True)
def common_score_rates(p, delta, mult, n, all_candidates, d, un, uw, binom, eps):
    """r[c, x] when all VNFs have the same score f(x) = x.

    p[c, x]: occupancy distributions of C classes of identical VNFs, mult[c] VNFs each (classes of one VNF first), the last column being
    empty and the one before it holding the mass at or beyond the cap. delta[c]: delegated rate of one VNF of class c.
    If every other VNF is a candidate, occupancies that at most one VNF exceeds with probability > eps are skipped (eps < 0: none).
    """
    C, X = p.shape
    r = np.zeros((C, X))
    cdf = np.zeros((C, X))
    for j in range(C):
        acc = 0.0
        for x in range(X):
            acc += p[j, x]
            cdf[j, x] = acc
    g = np.zeros(C)
    T = d - 1
    E = np.zeros(T + 1)          # elementary symmetric polynomials of all g
    E2 = np.zeros(T + 1)
    B = np.zeros(T + 1)          # the same without one VNF
    M = np.zeros(T + 1)          # coefficients of sum_j delta_j / (1 + g_j z)
    H = np.zeros(T + 1)
    sets = 1.0 if all_candidates else binom[n - 1, d]
    singles = 0
    while singles < C and mult[singles] == 1.0:
        singles += 1
    for x in range(X):
        if all_candidates:
            low = 0.0
            for c in range(C):
                if 1.0 - cdf[c, x] + p[c, x] <= eps:
                    low += mult[c]
            if low >= 2:
                break
        for q in range(len(un)):
            for c in range(C):
                g[c] = max(0.0, 1.0 - cdf[c, x]) + un[q] * p[c, x]
            if all_candidates:
                # product of all g and sum of delta / g over the nonzero g; up to two zeros are treated separately
                P = 1.0
                A = 0.0
                zeros = 0.0
                z0 = -1
                z1 = -1
                for c in range(C):
                    if g[c] <= 1e-300:
                        zeros += mult[c]
                        if z0 < 0:
                            z0 = c
                        elif z1 < 0:
                            z1 = c
                    elif c < singles:
                        P *= g[c]
                        A += delta[c] / g[c]
                    else:
                        P *= g[c] ** mult[c]
                        A += mult[c] * delta[c] / g[c]
                if zeros == 0:
                    for j in range(C):
                        r[j, x] += uw[q] * (P / g[j]) * (A - delta[j] / g[j])
                elif zeros == 1:
                    for j in range(C):
                        if j == z0:
                            r[j, x] += uw[q] * P * A
                        else:
                            r[j, x] += uw[q] * delta[z0] * P / g[j]
                elif zeros == 2:
                    if z1 >= 0:
                        r[z0, x] += uw[q] * delta[z1] * P
                        r[z1, x] += uw[q] * delta[z0] * P
                    else:
                        r[z0, x] += uw[q] * delta[z0] * P
            else:
                E[:] = 0.0
                E[0] = 1.0
                M[:] = 0.0
                for c in range(C):
                    kk = int(mult[c])
                    if kk == 1:
                        for t in range(T, 0, -1):
                            E[t] += g[c] * E[t - 1]
                    else:
                        E2[:] = 0.0
                        for a in range(T + 1):
                            gb = 1.0
                            for b in range(min(kk, T - a) + 1):
                                E2[a + b] += E[a] * binom[kk, b] * gb
                                gb *= g[c]
                        E[:] = E2
                    pw = mult[c] * delta[c]
                    for t in range(T + 1):
                        M[t] += pw
                        pw *= -g[c]
                for j in range(C):
                    B[0] = 1.0
                    for t in range(1, T + 1):
                        B[t] = E[t] - g[j] * B[t - 1]
                    pw = delta[j]
                    for t in range(T + 1):
                        H[t] = M[t] - pw
                        pw *= -g[j]
                    v = 0.0
                    for t in range(T + 1):
                        v += B[T - t] * H[t]
                    r[j, x] += uw[q] * v / sets
    for j in range(C):
        for x in range(X):
            if r[j, x] < 0.0:    # the sums alternate in sign: rounding can leave -1e-18 where the rate is 0
                r[j, x] = 0.0
    return r


# ---- scores that depend on the candidate (SED) or have ties (JIQ): every occupancy is mapped to its rank among all score values ----

class ScoreRanks:
    """Ranks of the scores table[c, x]. Entries e = ptr[s] .. ptr[s + 1] - 1 are the VNFs node[e] that have an occupancy of rank s;
    entry[c, x] is the entry of VNF c with x packets."""

    def __init__(self, table):
        n = table.shape[0]
        values, rank = np.unique(table, return_inverse=True)
        rank = rank.reshape(table.shape)
        pairs, entry = np.unique(rank.ravel() * n + np.repeat(np.arange(n), table.shape[1]), return_inverse=True)
        self.ptr = np.r_[0, np.cumsum(np.bincount(pairs // n, minlength=len(values) + 1))].astype(np.int64)
        self.node = (pairs % n).astype(np.int64)
        self.entry = entry.reshape(table.shape)


@njit(cache=True)
def _ranked_rates_all(ptr, node, prob, delta, glu, glw):
    """Received rate per entry if every other VNF is a candidate. With W_{-j} = sum_{i != j} delta_i prod_{c != i, j} g_c, the rate of j is
    the integral of W_{-j} over u. Pairs (P, W) = (prod g, sum delta_i prod_{c != i} g_c) of two sets of VNFs combine as
    (P1 P2, W1 P2 + P1 W2), so a segment tree over the VNFs gives W_{-j} in O(log n) without divisions. Only the VNFs of the current rank
    change their g; with t of them, ceil((t + 1) / 2) points are exact. Prefix and suffix products replace the tree if most VNFs share
    the rank. glu[q - 1], glw[q - 1]: the quadrature with q points."""
    ranks = len(ptr) - 1
    n = len(delta)
    size = 1
    lg = 0
    while size < n:
        size *= 2
        lg += 1
    TP = np.ones(2 * size)
    TW = np.zeros(2 * size)
    for c in range(n):
        TW[size + c] = delta[c]
    for i in range(size - 1, 0, -1):
        TP[i] = TP[2 * i] * TP[2 * i + 1]
        TW[i] = TW[2 * i] * TP[2 * i + 1] + TP[2 * i] * TW[2 * i + 1]
    cdf = np.zeros(n)
    above = np.ones(n)           # P(rank of c > current rank)
    pP = np.ones(n + 1)
    pW = np.zeros(n + 1)
    sP = np.ones(n + 1)
    sW = np.zeros(n + 1)
    g = np.zeros(n)
    r = np.zeros(len(node))
    for x in range(ranks):
        a, b = ptr[x], ptr[x + 1]
        t = b - a
        if t == 0:
            continue
        for e in range(a, b):
            c = node[e]
            cdf[c] += prob[e]
            above[c] = max(0.0, 1.0 - cdf[c])
        Q = min(glu.shape[0], (t + 2) // 2)
        full = t * max(lg, 1) > 2 * n
        for q in range(Q):
            u = glu[Q - 1, q]
            w = glw[Q - 1, q]
            if full:
                g[:] = above
                for e in range(a, b):
                    g[node[e]] += u * prob[e]
                for c in range(n):
                    pP[c + 1] = pP[c] * g[c]
                    pW[c + 1] = pW[c] * g[c] + pP[c] * delta[c]
                for c in range(n - 1, -1, -1):
                    sP[c] = sP[c + 1] * g[c]
                    sW[c] = sW[c + 1] * g[c] + sP[c + 1] * delta[c]
                for e in range(a, b):
                    j = node[e]
                    r[e] += w * (pW[j] * sP[j + 1] + pP[j] * sW[j + 1])
            else:
                for e in range(a, b):
                    i = size + node[e]
                    TP[i] = above[node[e]] + u * prob[e]
                    i //= 2
                    while i >= 1:
                        TP[i] = TP[2 * i] * TP[2 * i + 1]
                        TW[i] = TW[2 * i] * TP[2 * i + 1] + TP[2 * i] * TW[2 * i + 1]
                        i //= 2
                for e in range(a, b):
                    i = size + node[e]
                    P = 1.0
                    W = 0.0
                    while i > 1:
                        s = i ^ 1
                        W = W * TP[s] + P * TW[s]
                        P *= TP[s]
                        i //= 2
                    r[e] += w * W
        # leave the tree at the values for the next ranks
        for e in range(a, b):
            TP[size + node[e]] = above[node[e]]
        if full:
            for i in range(size - 1, 0, -1):
                TP[i] = TP[2 * i] * TP[2 * i + 1]
                TW[i] = TW[2 * i] * TP[2 * i + 1] + TP[2 * i] * TW[2 * i + 1]
        else:
            for e in range(a, b):
                i = (size + node[e]) // 2
                while i >= 1:
                    TP[i] = TP[2 * i] * TP[2 * i + 1]
                    TW[i] = TW[2 * i] * TP[2 * i + 1] + TP[2 * i] * TW[2 * i + 1]
                    i //= 2
    return r


@njit(cache=True)
def _combine(Ea, Ma, Eb, Mb, Eo, Mo, T):
    """(E, M) of the union of two sets of VNFs: E = Ea Eb truncated at degree T, M = Ma + Mb."""
    for t in range(T + 1):
        v = 0.0
        for a in range(t + 1):
            v += Ea[a] * Eb[t - a]
        Eo[t] = v
        Mo[t] = Ma[t] + Mb[t]


@njit(cache=True)
def _ranked_rates_d(ptr, node, prob, delta, un, uw, T, sets):
    """As _ranked_rates_all for d = T + 1 candidates: with E_{-j}(z) = prod_{c != j} (1 + g_c z) and
    M_{-j}(z) = sum_{l != j} delta_l / (1 + g_l z), the rate of j is the integral of [z^T] E_{-j}(z) M_{-j}(z) / C(n - 1, d).
    Pairs (E, M) combine as (E1 E2, M1 + M2)."""
    ranks = len(ptr) - 1
    n = len(delta)
    T1 = T + 1
    size = 1
    lg = 0
    while size < n:
        size *= 2
        lg += 1
    TE = np.zeros((2 * size, T1))
    TM = np.zeros((2 * size, T1))
    TE[:, 0] = 1.0
    for c in range(n):
        if T >= 1:
            TE[size + c, 1] = 1.0
        pw = delta[c]
        for t in range(T1):
            TM[size + c, t] = pw
            pw *= -1.0
    for i in range(size - 1, 0, -1):
        _combine(TE[2 * i], TM[2 * i], TE[2 * i + 1], TM[2 * i + 1], TE[i], TM[i], T)
    cdf = np.zeros(n)
    above = np.ones(n)
    g = np.zeros(n)
    PE = np.zeros((n + 1, T1))
    PM = np.zeros((n + 1, T1))
    SE = np.zeros((n + 1, T1))
    SM = np.zeros((n + 1, T1))
    LE = np.zeros(T1)
    LM = np.zeros(T1)
    Ae = np.zeros(T1)
    Am = np.zeros(T1)
    Be = np.zeros(T1)
    Bm = np.zeros(T1)
    r = np.zeros(len(node))
    for x in range(ranks):
        a, b = ptr[x], ptr[x + 1]
        if b == a:
            continue
        for e in range(a, b):
            c = node[e]
            cdf[c] += prob[e]
            above[c] = max(0.0, 1.0 - cdf[c])
        full = (b - a) * max(lg, 1) > 2 * n
        for q in range(len(un)):
            u = un[q]
            w = uw[q]
            if full:
                g[:] = above
                for e in range(a, b):
                    g[node[e]] += u * prob[e]
                PE[0, :] = 0.0
                PE[0, 0] = 1.0
                PM[0, :] = 0.0
                SE[n, :] = 0.0
                SE[n, 0] = 1.0
                SM[n, :] = 0.0
                for c in range(n):
                    LE[:] = 0.0
                    LE[0] = 1.0
                    if T >= 1:
                        LE[1] = g[c]
                    pw = delta[c]
                    for t in range(T1):
                        LM[t] = pw
                        pw *= -g[c]
                    _combine(PE[c], PM[c], LE, LM, PE[c + 1], PM[c + 1], T)
                for c in range(n - 1, -1, -1):
                    LE[:] = 0.0
                    LE[0] = 1.0
                    if T >= 1:
                        LE[1] = g[c]
                    pw = delta[c]
                    for t in range(T1):
                        LM[t] = pw
                        pw *= -g[c]
                    _combine(SE[c + 1], SM[c + 1], LE, LM, SE[c], SM[c], T)
                for e in range(a, b):
                    j = node[e]
                    _combine(PE[j], PM[j], SE[j + 1], SM[j + 1], Ae, Am, T)
                    v = 0.0
                    for t in range(T1):
                        v += Ae[T - t] * Am[t]
                    r[e] += w * v / sets
            else:
                for e in range(a, b):
                    c = node[e]
                    i = size + c
                    gc = above[c] + u * prob[e]
                    if T >= 1:
                        TE[i, 1] = gc
                    pw = delta[c]
                    for t in range(T1):
                        TM[i, t] = pw
                        pw *= -gc
                    i //= 2
                    while i >= 1:
                        _combine(TE[2 * i], TM[2 * i], TE[2 * i + 1], TM[2 * i + 1], TE[i], TM[i], T)
                        i //= 2
                for e in range(a, b):
                    i = size + node[e]
                    Ae[:] = 0.0
                    Ae[0] = 1.0
                    Am[:] = 0.0
                    while i > 1:
                        s = i ^ 1
                        _combine(Ae, Am, TE[s], TM[s], Be, Bm, T)
                        Ae[:] = Be
                        Am[:] = Bm
                        i //= 2
                    v = 0.0
                    for t in range(T1):
                        v += Ae[T - t] * Am[t]
                    r[e] += w * v / sets
        for e in range(a, b):
            c = node[e]
            i = size + c
            if T >= 1:
                TE[i, 1] = above[c]
            pw = delta[c]
            for t in range(T1):
                TM[i, t] = pw
                pw *= -above[c]
        if full:
            for i in range(size - 1, 0, -1):
                _combine(TE[2 * i], TM[2 * i], TE[2 * i + 1], TM[2 * i + 1], TE[i], TM[i], T)
        else:
            for e in range(a, b):
                i = (size + node[e]) // 2
                while i >= 1:
                    _combine(TE[2 * i], TM[2 * i], TE[2 * i + 1], TM[2 * i + 1], TE[i], TM[i], T)
                    i //= 2
    return r


class ReceivedRates:
    """r = rates(p, delta): received rates r[i, x], x = 0..N, from the distributions p[i, x], x = 0..N, and the delegated rates delta.
    Occupancies beyond N have the score of N: their mass is counted at N, and r[i, N] is the rate at every occupancy >= N.
    score_table (|F|, N + 1): overrides the score of the policy."""

    def __init__(self, n, policy, mu, N, score_table=None, max_points=MAX_POINTS):
        self.n, self.policy = n, policy
        self.un, self.uw = quadrature(n, policy, max_points)
        self.binom = binomials(n + 1)
        if score_table is None and policy.score is not None:
            score_table = policy.score(mu, N)
        self.ranks = None if score_table is None else ScoreRanks(score_table)
        if self.ranks is not None and policy.all_candidates:
            Q = len(self.un)
            self.glu, self.glw = np.zeros((Q, Q)), np.zeros((Q, Q))
            for q in range(1, Q + 1):
                self.glu[q - 1, :q], self.glw[q - 1, :q] = gauss_legendre(q)

    def __call__(self, p, delta):
        n, X = p.shape
        capped = np.empty((n, X))
        capped[:, :-1] = p[:, :-1]
        capped[:, -1] = np.maximum(0.0, 1.0 - p[:, :-1].sum(1))
        if self.ranks is None:
            return common_score_rates(np.c_[capped, np.zeros(n)], delta, np.ones(n), n, self.policy.all_candidates,
                                      1 if self.policy.all_candidates else self.policy.d, self.un, self.uw, self.binom, -1.0)[:, :X]
        s = self.ranks
        prob = np.bincount(s.entry.ravel(), capped.ravel(), len(s.node))
        if self.policy.all_candidates:
            r = _ranked_rates_all(s.ptr, s.node, prob, delta, self.glu, self.glw)
        else:
            r = _ranked_rates_d(s.ptr, s.node, prob, delta, self.un, self.uw, self.policy.d - 1, float(comb(n - 1, self.policy.d)))
        return np.maximum(r[s.entry], 0.0)
