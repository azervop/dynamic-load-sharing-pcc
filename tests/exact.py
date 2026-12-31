"""Exact stationary distribution of small pools, from the CTMC with every VNF truncated at `cap` packets."""
from itertools import combinations

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spl

from estimators.policies import location_policy


def exact_pool(gamma, mu, k, theta, policy, cap):
    """Returns (mean occupancies, idle probabilities, states, probabilities)."""
    gamma, mu, k, theta = (np.asarray(v, float) for v in (gamma, mu, k, theta))
    n = len(gamma)
    policy = location_policy(policy, n)
    table = np.tile(np.arange(cap + 1.0), (n, 1)) if policy.score is None else policy.score(mu, cap)
    shape = (cap + 1,) * n
    X = np.indices(shape).reshape(n, -1)
    M = X.shape[1]
    stride = np.array([(cap + 1) ** (n - 1 - i) for i in range(n)])
    arrivals = np.where(X < theta[:, None], gamma[:, None], (k * gamma)[:, None])
    scores = np.array([table[c, X[c]] for c in range(n)])
    for j in range(n):
        delegated = np.where(X[j] >= theta[j], (1 - k[j]) * gamma[j], 0.0)
        sets = list(combinations([c for c in range(n) if c != j], policy.d))
        for A in sets:
            s = scores[list(A)]
            best = s == s.min(0)
            for c, chosen in zip(A, best):
                arrivals[c] += delegated * chosen / best.sum(0) / len(sets)
    rows, cols, rates = [], [], []
    for i in range(n):
        up, down = np.flatnonzero(X[i] < cap), np.flatnonzero(X[i] > 0)
        rows += [up + stride[i], down - stride[i]]
        cols += [up, down]
        rates += [arrivals[i, up], np.full(len(down), mu[i])]
    Q = sp.csc_matrix((np.concatenate(rates), (np.concatenate(rows), np.concatenate(cols))), shape=(M, M))
    Q = (Q - sp.diags(np.asarray(Q.sum(0)).ravel())).tocsc()
    p = np.r_[1.0, spl.spsolve(Q[1:, 1:], -Q[1:, 0].toarray().ravel())]
    p /= p.sum()
    return X @ p, (X == 0) @ p, X, p
