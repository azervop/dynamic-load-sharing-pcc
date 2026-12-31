"""Published methods for the dispatching designs (data/baselines/), transcribed from the papers without changes to the methods.

    python pipeline/published_methods.py

lin_raghavendra     [1], JSQ with identical servers: birth-death chain on the number of jobs with iterated service rates
abdul_jaleel        [2], shortest of two uniformly sampled queues: mean field of heterogeneous servers

[1] H.-C. Lin, C. S. Raghavendra. An analysis of the join the shortest queue (JSQ) policy. Proc. 12th International Conference on Distributed
    Computing Systems (ICDCS), pp. 362-366, 1992. doi:10.1109/icdcs.1992.235020
[2] J. Abdul Jaleel, S. Doroudi, K. Gardner. Queue-length-aware dispatching in large-scale heterogeneous systems. Queueing Systems 108(1-2),
    pp. 125-184, 2024. doi:10.1007/s11134-024-09918-x
"""
import os

import numpy as np
import pandas as pd
from scipy.special import gammaln

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def lin_raghavendra(N, rho, tol=1e-5, max_iter=20000):
    """Mean delay with N servers of rate 1, or NaN without convergence. From S jobs on, the pool is served at rate N."""
    S = int(N + np.ceil(25 / (1 - rho)))
    lam = N * rho
    k = np.arange(S + 1)
    mu = np.minimum(k, N).astype(float)
    alpha = np.minimum(k, N) - 1
    j = np.arange(N)                                            # busy servers less one
    log_comb = gammaln(np.maximum(alpha, 0) + 1)[:, None] - gammaln(j + 1) - gammaln(np.maximum(alpha[:, None] - j, 0) + 1)
    possible = j[None, :] <= alpha[:, None]
    b = j + 1
    g = np.where(b < N, b + 1.0, N)                             # busy servers after an arrival
    w = (k[:, None] + 1 - b) / b
    h = np.where(k[:, None] + 1 < 2 * b, (b - 1) * (1 - w) + b * w, b)      # and after a departure

    def distribution(mu):
        lp = np.r_[0.0, np.cumsum(np.log(lam / mu[1:]))]
        p = np.exp(lp - lp.max())
        return p / (p[:-1].sum() + p[S] / (1 - rho))

    for _ in range(max_iter):
        p = distribution(mu)
        q = np.clip((mu - 1) / np.maximum(alpha, 1), 0, 1)
        with np.errstate(divide="ignore", invalid="ignore"):
            f = np.where(possible, np.exp(log_comb + np.where(j > 0, j * np.log(q)[:, None], 0)
                                          + np.where(alpha[:, None] - j > 0, (alpha[:, None] - j) * np.log1p(-q)[:, None], 0)), 0.0)
        i = k[2:S]
        up, down = p[i - 1] * lam, p[i + 1] * mu[i + 1]
        a = up / (up + down)
        new = mu.copy()
        new[2:S] = a * np.where(i <= N, mu[i - 1] + 1, (f[i - 1] * g).sum(1)) + (1 - a) * (f[i + 1] * h[i]).sum(1)
        new[1], new[S] = 1, N
        change = abs(new / np.maximum(mu, 1e-300) - 1)[1:].max()
        mu = new
        if change < tol:
            p = distribution(mu)
            return float(((k[:S] * p[:S]).sum() + S * p[S] / (1 - rho) + rho * p[S] / (1 - rho) ** 2) / lam)
    return np.nan


def abdul_jaleel(mu, Lambda, N=400, tol=1e-11, max_iter=200000):
    """Mean delay; every server is its own class, and occupancies are truncated at N."""
    mu = np.asarray(mu, float)
    n = len(mu)
    p = np.zeros((n, N + 1))
    p[:, 0] = 1
    for _ in range(max_iter):
        m = p.mean(0)
        rate = 2 * Lambda / n * (np.r_[np.cumsum(m[::-1])[::-1][1:], 0.0] + m / 2)
        lp = np.c_[np.zeros(n), np.cumsum(np.log(np.maximum(rate[:-1], 1e-300))[None, :] - np.log(mu)[:, None], 1)]
        q = np.exp(lp - lp.max(1, keepdims=True))
        new = 0.5 * p + 0.5 * q / q.sum(1, keepdims=True)
        change = abs(new - p).max()
        p = new
        if change < tol:
            return float((p @ np.arange(N + 1)).sum() / Lambda)
    return np.nan


def main():
    folder = os.path.join(ROOT, "data", "baselines")
    V = dict(list(pd.read_csv(os.path.join(ROOT, "data", "networks", "vnfs.csv.gz")).groupby(["sfc", "stage"])))
    for file, method in (("lin_raghavendra_1992.csv", lambda v, rho: lin_raghavendra(len(v), rho)),
                         ("abdul_jaleel_2024.csv", lambda v, rho: abdul_jaleel(v.mu.values, rho * (v.load * v.mu).sum()))):
        T = pd.read_csv(os.path.join(folder, file))
        stored, T["delay"] = T.delay, [method(V[r.sfc, r.stage], r.rho) for r in T.itertuples()]
        print("%s: %d pools, largest relative change %.1e" % (file, len(T), (T.delay / stored - 1).abs().max()))
        T.to_csv(os.path.join(folder, file), index=False)


if __name__ == "__main__":
    main()
