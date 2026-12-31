"""Refined mean field (RMF) of a pool: the mean-field fixed point with the first-order correction of Gast and Van Houdt [1], in the form for
heterogeneous systems of Allmeier and Gast [2], applied to the truncated occupancy distributions of the VNFs.

This is a separate implementation of their formulas, because the tool of the authors, rmf_tool [3], covers the delegation model only for one
candidate (d = 1). For d = 1, the mean delays of both agree to within a relative 1e-13.

[1] N. Gast, B. Van Houdt. A Refined Mean Field Approximation. Proc. ACM Meas. Anal. Comput. Syst. 1(2), 2017. doi:10.1145/3154491
[2] S. Allmeier, N. Gast. Mean Field and Refined Mean Field Approximations for Heterogeneous Systems: It Works! Proc. ACM Meas. Anal. Comput.
    Syst. 6(1), 2022. doi:10.1145/3508033
[3] https://github.com/ngast/rmf_tool

The correction needs the covariance C of the fluctuations around the fixed point, from the Lyapunov equation J C + C J' = -D with J the
Jacobian of the drift and D the noise matrix, and the second derivatives of the drift: the means move by -J^-1 h, h = tr(H C) / 2.
The received rate at occupancy x depends on the pool only through S_l(x) = P(n_l > x), p_l(x) = P(n_l = x) and the delegated rates g_l, so
J and h follow from derivatives in these 3 |F| numbers. Memory grows as (|F| K)^2 and run time faster than that, K being the cutoff.
Supported policies: Random, JSQ and POdC.
"""
import time
from math import comb

import numpy as np
from numba import njit
from scipy.linalg import schur
from scipy.linalg.lapack import dtrsyl
from threadpoolctl import threadpool_limits

from .fixed_point import pool_arrays
from .policies import location_policy


@njit(cache=True)
def _births(pi, K, alpha, keep, theta, d, qt, qw, denom):
    """Arrival rates b[j, x], x < K[j], and delegated rates g; pi is padded with zeros beyond K[j]."""
    n, W = pi.shape
    b = np.zeros((n, W))
    g = np.zeros(n)
    for j in range(n):
        g[j] = alpha[j] * (1 - keep[j]) * pi[j, theta[j]:].sum()
        for x in range(K[j]):
            b[j, x] = alpha[j] if (n == 1 or x < theta[j]) else alpha[j] * keep[j]
    if n == 1:
        return b, g
    if d == 1:
        G = g.sum()
        for j in range(n):
            b[j, :K[j]] += (G - g[j]) / (n - 1)
        return b, g
    S = np.ones(n)
    E = np.zeros(d)
    F = np.zeros(d)
    for x in range(W - 1):
        for j in range(n):
            S[j] = S[j] - pi[j, x] if x < K[j] else 0.0
        for q in range(len(qt)):
            E[:] = 0.0
            F[:] = 0.0
            E[0] = 1.0
            for l in range(n):
                a = S[l] + qt[q] * pi[l, x]
                for h in range(d - 1, 0, -1):
                    F[h] += g[l] * E[h] + a * F[h - 1]
                    E[h] += a * E[h - 1]
                F[0] += g[l]
            for j in range(n):
                if x >= K[j]:
                    continue
                a = S[j] + qt[q] * pi[j, x]
                e = 1.0
                f = F[0] - g[j]
                for h in range(1, d):
                    e = E[h] - a * e
                    f = F[h] - g[j] * e - a * f
                b[j, x] += qw[q] * f / denom
    return b, g


@njit(cache=True)
def _iterate(pi, K, alpha, mu, keep, theta, d, qt, qw, denom, tol, steps):
    """At most `steps` damped iterations (factor 1/2); returns pi, iterations done, last update."""
    n, W = pi.shape
    err = np.inf
    lw = np.zeros(W)
    for it in range(steps):
        b, _ = _births(pi, K, alpha, keep, theta, d, qt, qw, denom)
        err = 0.0
        for j in range(n):
            lw[0] = 0.0
            for x in range(K[j]):
                lw[x + 1] = lw[x] + np.log(max(b[j, x], 1e-300) / mu[j])
            new = np.exp(lw[:K[j] + 1] - lw[:K[j] + 1].max())
            new /= new.sum()
            for x in range(K[j] + 1):
                err = max(err, abs(new[x] - pi[j, x]))
                pi[j, x] = .5 * pi[j, x] + .5 * new[x]
        if err < tol:
            return pi, it + 1, err
    return pi, steps, err


@njit(cache=True)
def _mul(av, ag, ah, bv, bg, bh, m, sign, cv, cg, ch, i):
    """c[i] += sign * a * b for second-order jets. Gradients: [:m] plain, [m:] plain times covariance."""
    s = 0.0
    for k in range(m):
        s += ag[k] * bg[m + k]
    for k in range(2 * m):
        cg[i, k] += sign * (ag[k] * bv + bg[k] * av)
    ch[i] += sign * (ah * bv + bh * av + s)
    cv[i] += sign * av * bv


@njit(cache=True)
def _received_derivatives(pi, K, g, d, qt, qw, denom, cov):
    """Derivatives of the received rate r_j(x) (d >= 2) in (S_l(x), p_l(x), g_l), and h = tr(H cov[x]) / 2.

    cov[x] is the 3n x 3n covariance of these scalars, or cov has length 0 (first derivatives only)."""
    n, W = pi.shape
    second = len(cov) > 0
    m = 2 * n                                        # local variables: a_l = S_l + t p_l, then g_l
    G = np.zeros((n, W, 3 * n))
    H = np.zeros((n, W))
    S = np.ones(n)
    Ev = np.zeros(d); Eg = np.zeros((d, 2 * m)); Eh = np.zeros(d)
    Fv = np.zeros(d); Fg = np.zeros((d, 2 * m)); Fh = np.zeros(d)
    ev = np.zeros(d); eg = np.zeros((d, 2 * m)); eh = np.zeros(d)
    fv = np.zeros(d); fg = np.zeros((d, 2 * m)); fh = np.zeros(d)
    av = np.zeros(n); ag = np.zeros((n, 2 * m)); gg = np.zeros((n, 2 * m))
    for x in range(W - 1):
        for j in range(n):
            S[j] = S[j] - pi[j, x] if x < K[j] else 0.0
        for q in range(len(qt)):
            t = qt[q]
            ag[:] = 0.0
            gg[:] = 0.0
            for l in range(n):
                av[l] = S[l] + t * pi[l, x]
                ag[l, l] = 1.0
                gg[l, n + l] = 1.0
                if second:
                    c = cov[x]
                    for k in range(n):
                        ag[l, m + k] = c[l, k] + t * (c[l, n + k] + c[n + l, k]) + t * t * c[n + l, n + k]
                        ag[l, m + n + k] = c[l, 2 * n + k] + t * c[n + l, 2 * n + k]
                        gg[l, m + k] = c[2 * n + l, k] + t * c[2 * n + l, n + k]
                        gg[l, m + n + k] = c[2 * n + l, 2 * n + k]
            Ev[:] = 0.0; Eg[:] = 0.0; Eh[:] = 0.0
            Fv[:] = 0.0; Fg[:] = 0.0; Fh[:] = 0.0
            Ev[0] = 1.0
            for l in range(n):
                for h in range(d - 1, 0, -1):
                    _mul(g[l], gg[l], 0.0, Ev[h], Eg[h], Eh[h], m, 1.0, Fv, Fg, Fh, h)
                    _mul(av[l], ag[l], 0.0, Fv[h - 1], Fg[h - 1], Fh[h - 1], m, 1.0, Fv, Fg, Fh, h)
                    _mul(av[l], ag[l], 0.0, Ev[h - 1], Eg[h - 1], Eh[h - 1], m, 1.0, Ev, Eg, Eh, h)
                Fv[0] += g[l]
                Fg[0] += gg[l]
            for j in range(n):
                if x >= K[j]:
                    continue
                ev[0] = 1.0; eg[0] = 0.0; eh[0] = 0.0
                fv[0] = Fv[0] - g[j]; fg[0] = Fg[0] - gg[j]; fh[0] = Fh[0]
                for h in range(1, d):
                    ev[h] = Ev[h]; eg[h] = Eg[h]; eh[h] = Eh[h]
                    _mul(av[j], ag[j], 0.0, ev[h - 1], eg[h - 1], eh[h - 1], m, -1.0, ev, eg, eh, h)
                    fv[h] = Fv[h]; fg[h] = Fg[h]; fh[h] = Fh[h]
                    _mul(g[j], gg[j], 0.0, ev[h], eg[h], eh[h], m, -1.0, fv, fg, fh, h)
                    _mul(av[j], ag[j], 0.0, fv[h - 1], fg[h - 1], fh[h - 1], m, -1.0, fv, fg, fh, h)
                w = qw[q] / denom
                for l in range(n):
                    G[j, x, l] += w * fg[d - 1, l]
                    G[j, x, n + l] += w * t * fg[d - 1, l]
                    G[j, x, 2 * n + l] += w * fg[d - 1, n + l]
                H[j, x] += w * fh[d - 1]
    return G, H


@njit(cache=True)
def _birth_jacobian(G, K, off, theta, coef):
    """d b_j(x) / d p_l(s), rows off[j] + x (x < K[j]), columns off[l] + s - 1 (s = 1..K[l])."""
    n = len(K)
    M = off[-1]
    B = np.zeros((M, M))
    for j in range(n):
        for x in range(K[j]):
            r = off[j] + x
            for l in range(n):
                dS, dp, dg = G[j, x, l], G[j, x, n + l], G[j, x, 2 * n + l] * coef[l]
                o = off[l] - 1
                if theta[l] > 0:                     # theta = 0: every state delegates, g_l is constant
                    for s in range(theta[l], K[l] + 1):
                        B[r, o + s] += dg
                for s in range(x + 1, K[l] + 1):
                    B[r, o + s] += dS
                if x == 0:                           # p_l(0) = 1 - sum_s p_l(s)
                    for s in range(1, K[l] + 1):
                        B[r, o + s] -= dp
                elif x <= K[l]:
                    B[r, o + x] += dp
    return B


@njit(cache=True)
def _drift_jacobian(pi, b, B, K, off, mu):
    """J of F_j(s) = f_j(s-1) - mu_j p_j(s) + [s < K_j] (mu_j p_j(s+1) - f_j(s)), f_j(x) = p_j(x) b_j(x)."""
    M = off[-1]
    J = np.zeros((M, M))
    row = np.zeros(M)
    for j in range(len(K)):
        o = off[j]
        for x in range(K[j]):
            row[:] = pi[j, x] * B[o + x]
            if x == 0:
                row[o:o + K[j]] -= b[j, 0]
            else:
                row[o + x - 1] += b[j, x]
            J[o + x] += row
            if x > 0:
                J[o + x - 1] -= row
        for s in range(1, K[j] + 1):
            J[o + s - 1, o + s - 1] -= mu[j]
            if s < K[j]:
                J[o + s - 1, o + s] += mu[j]
    return J


def _noise(pi, b, K, off, mu):
    """Noise matrix D: a jump x <-> x+1 of one VNF has at most 2 x 2 entries."""
    D = np.zeros((off[-1], off[-1]))
    for j in range(len(K)):
        k = K[j]
        r = pi[j, :k] * b[j, :k] + mu[j] * pi[j, 1:k + 1]      # rate of x <-> x+1, x = 0..k-1
        i = off[j] + np.arange(k)                              # index of state x+1
        D[i, i] += r
        D[i[:-1], i[:-1]] += r[1:]
        D[i[1:], i[:-1]] -= r[1:]
        D[i[:-1], i[1:]] -= r[1:]
    return D


@njit(cache=True)
def _local_covariances(C, K, off, theta, coef, W):
    """3n x 3n covariance of (S_l(x), p_l(x), g_l) for every level x < W - 1."""
    n = len(K)
    out = np.zeros((W - 1, 3 * n, 3 * n))
    for l in range(n):
        for m in range(n):
            kl, km = K[l], K[m]
            X = np.zeros((kl + 1, km + 1))                     # with state 0 = minus the sum of the others
            X[1:, 1:] = C[off[l]:off[l + 1], off[m]:off[m + 1]]
            for s in range(1, kl + 1):
                X[s, 0] = -X[s, 1:].sum()
            for s in range(km + 1):
                X[0, s] = -X[1:, s].sum()
            R = np.zeros((kl + 2, km + 2))                     # R[s, u] = sum over s' >= s, u' >= u
            for s in range(kl, -1, -1):
                acc = 0.0
                for u in range(km, -1, -1):
                    acc += X[s, u]
                    R[s, u] = R[s + 1, u] + acc
            tl, tm = theta[l], theta[m]
            gl = np.zeros(km + 1)                              # Cov(g_l, p_m(u))
            for u in range(km + 1):
                gl[u] = coef[l] * X[tl:, u].sum()
            gS = np.zeros(km + 2)                              # Cov(g_l, P(n_m >= u))
            for u in range(km, -1, -1):
                gS[u] = gS[u + 1] + gl[u]
            for x in range(W - 1):
                o = out[x]
                o[2 * n + l, 2 * n + m] = coef[l] * coef[m] * R[tl, tm]
                if x < km:
                    o[2 * n + l, m] = gS[x + 1]
                    o[m, 2 * n + l] = gS[x + 1]
                if x <= km:
                    o[2 * n + l, n + m] = gl[x]
                    o[n + m, 2 * n + l] = gl[x]
                if x < kl and x < km:
                    o[l, m] = R[x + 1, x + 1]
                if x <= kl and x < km:
                    v = R[x, x + 1] - R[x + 1, x + 1]          # Cov(p_l(x), S_m(x))
                    o[n + l, m] = v
                    o[m, n + l] = v
                if x <= kl and x <= km:
                    o[n + l, n + m] = X[x, x]
    return out


def _second_order(pi, B, H, C, K, off):
    """h of the drift: f_j(x) = p_j(x) b_j(x) gives p_j(x) h[b_j(x)] + Cov(p_j(x), b_j(x))."""
    h = np.zeros(off[-1])
    for j in range(len(K)):
        o, k = off[j], K[j]
        Cj = C[:, o:o + k]
        f = pi[j, :k] * H[j, :k]
        f[1:] += np.einsum('ij,ji->i', B[o + 1:o + k], Cj[:, :k - 1])
        f[0] -= B[o] @ Cj.sum(axis=1)
        h[o:o + k] += f
        h[o:o + k - 1] -= f[1:]
    return h


def _sylvester(T, Q):
    """T Y + Y T' = Q, T quasi-upper-triangular, Q symmetric; recursive halving so most work is matrix products."""
    n = len(T)
    if n <= 96:
        y, scale, info = dtrsyl(T, T, Q, tranb='T')
        if info < 0:
            raise ValueError('dtrsyl')
        return y / scale
    k = n // 2
    if T[k, k - 1] != 0:
        k += 1
    Y = np.empty_like(Q)
    Y[k:, k:] = _sylvester(T[k:, k:], Q[k:, k:])
    Y[:k, k:] = _sylvester2(T[:k, :k], T[k:, k:], Q[:k, k:] - T[:k, k:] @ Y[k:, k:])
    Y[k:, :k] = Y[:k, k:].T
    W = T[:k, k:] @ Y[k:, :k]
    Y[:k, :k] = _sylvester(T[:k, :k], Q[:k, :k] - W - W.T)
    return Y


def _sylvester2(A, B, Q):
    """A Y + Y B' = Q, A and B quasi-upper-triangular."""
    p, q = Q.shape
    if max(p, q) <= 96:
        y, scale, info = dtrsyl(A, B, Q, tranb='T')
        if info < 0:
            raise ValueError('dtrsyl')
        return y / scale
    Y = np.empty_like(Q)
    if p >= q:
        k = p // 2
        if A[k, k - 1] != 0:
            k += 1
        Y[k:] = _sylvester2(A[k:, k:], B, Q[k:])
        Y[:k] = _sylvester2(A[:k, :k], B, Q[:k] - A[:k, k:] @ Y[k:])
    else:
        k = q // 2
        if B[k, k - 1] != 0:
            k += 1
        Y[:, k:] = _sylvester2(A, B[k:, k:], Q[:, k:])
        Y[:, :k] = _sylvester2(A, B[:k, :k], Q[:, :k] - Y[:, k:] @ B[:k, k:].T)
    return Y


def refined_mean_field(gamma, mu, k, theta, policy="JSQ", cutoff=40, tol=1e-10, max_iter=3000, time_limit=60):
    """RMF estimates of a pool, each VNF being truncated at `cutoff` packets.

    Returns a dict: mean_delay, mean_occupancy, E_n, E_T (refined), fp_mean_delay (without the correction), p and corrected_p
    (distributions), valid (all checks in `diagnostics` passed) and diagnostics. Raises TimeoutError after time_limit seconds.
    """
    start = time.monotonic()
    gamma, mu, keep, theta = pool_arrays(gamma, mu, k, theta)
    n = len(gamma)
    policy = location_policy(policy, n) if isinstance(policy, str) else policy
    if policy.score is not None:
        raise ValueError("refined_mean_field supports Random, JSQ and POdC")
    if cutoff < 2 or (theta > cutoff).any():
        raise ValueError("the thresholds must not exceed the cutoff")
    if gamma.sum() >= mu.sum():
        raise ValueError("no steady state: the client traffic reaches the service capacity")
    d = max(1, policy.d)
    pts, wts = np.polynomial.legendre.leggauss((d + 1) // 2)
    qt, qw, denom = (pts + 1) / 2, wts / 2, float(comb(max(n - 1, 1), d))
    K = np.full(n, int(cutoff))
    off = np.concatenate(([0], np.cumsum(K)))
    W = int(cutoff) + 1
    coef = gamma * (1 - keep)
    deadline = start + time_limit

    def check_time():
        if time.monotonic() > deadline:
            raise TimeoutError("refined_mean_field: time limit reached")

    with threadpool_limits(limits=1, user_api="blas"):
        pi = np.minimum(gamma / mu, .95)[:, None] ** np.arange(W)
        pi /= pi.sum(axis=1, keepdims=True)
        iterations = 0
        while True:
            pi, done, change = _iterate(pi, K, gamma, mu, keep, theta, d, qt, qw, denom, tol, min(50, max_iter - iterations))
            iterations += done
            if change < tol:
                break
            if iterations >= max_iter:
                raise RuntimeError("the fixed point did not converge in %d iterations" % max_iter)
            check_time()
        pi[:, 0] = 1 - pi[:, 1:].sum(axis=1)
        b, g = _births(pi, K, gamma, keep, theta, d, qt, qw, denom)
        if n == 1:
            G = np.zeros((1, W, 3))
        elif d == 1:
            G = np.zeros((n, W, 3 * n))
            G[:, :, 2 * n:] = ((1 - np.eye(n)) / (n - 1))[:, None, :]
        else:
            G, _ = _received_derivatives(pi, K, g, d, qt, qw, denom, np.zeros((0, 1, 1)))
        B = _birth_jacobian(G, K, off, theta, coef)
        J = _drift_jacobian(pi, b, B, K, off, mu)
        check_time()
        D = _noise(pi, b, K, off, mu)
        T, U = schur(J, output="real")
        abscissa = float(np.max(np.diag(T)))            # LAPACK's 2 x 2 blocks have equal diagonal entries
        check_time()
        Q = -(U.T @ D @ U)
        C = U @ _sylvester(T, .5 * (Q + Q.T)) @ U.T
        C = .5 * (C + C.T)
        del T, U, Q, D
        check_time()
        H = np.zeros((n, W))
        if d > 1 and n > 1:
            _, H = _received_derivatives(pi, K, g, d, qt, qw, denom, _local_covariances(C, K, off, theta, coef, W))
        h = _second_order(pi, B, H, C, K, off)
        check_time()
        correction = np.linalg.solve(J, -h).reshape(n, W - 1)
    corrected = pi.copy()
    corrected[:, 1:] += correction
    corrected[:, 0] -= correction.sum(axis=1)
    x, Lambda = np.arange(W), float(gamma.sum())
    E_n, throughput = corrected @ x, mu * (1 - corrected[:, 0])
    lowest = float(corrected.min())
    diagnostics = dict(
        iterations=iterations, spectral_abscissa=abscissa, lowest_probability=lowest,
        probability_at_cutoff=float(max(pi[:, -1].max(), corrected[:, -1].max())),
        probabilities_valid=bool(np.isfinite(corrected).all() and lowest >= -1e-10),
        stable=bool(abscissa < -1e-9),
        flow_conserved=bool(abs(Lambda - float((mu * (1 - pi[:, 0])).sum())) <= 1e-3 * max(1., Lambda)))
    diagnostics["cutoff_sufficient"] = bool(diagnostics["probability_at_cutoff"] <= 0.01)
    valid = all(diagnostics[c] for c in ("probabilities_valid", "stable", "flow_conserved", "cutoff_sufficient"))
    return dict(mean_delay=float(E_n.sum() / Lambda), mean_occupancy=float(E_n.sum()), E_n=E_n,
                E_T=np.divide(E_n, throughput, out=np.full(n, np.nan), where=throughput > 0),
                fp_mean_delay=float((pi @ x).sum() / Lambda), p=pi, corrected_p=corrected, valid=valid, diagnostics=diagnostics)
