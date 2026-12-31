"""Departures of a pool with Poisson client traffic, compared with a Poisson process, in simulations of the CTMC (data/assumptions/departures.csv).

    python pipeline/check_departures.py [--jobs 4]               all pools of the stored file (about half an hour with 6 processes)
    python pipeline/check_departures.py --check 6 [--jobs 4]     a random sample, compared with the stored values

Per pool, with the value for a Poisson process in parentheses: `scv`, the squared coefficient of variation of the times between departures (1); `lag1`, the correlation
of two consecutive times (0); `idc10` and `idc100`, the variance of the number of departures in a window of 10 and 100 mean times between departures, divided
by its mean (1). Means over 8 replications, `_ci`: half-width of the 95% confidence interval.

The simulation runs in uniformised steps, which are the events of a Poisson process with rate R. An interval of K steps therefore lasts Gamma(K, R):
Var[T] = (E[K] + Var[K]) / R^2 and Cov[T, T'] = Cov[K, K'] / R^2.
"""
import argparse
import os
import sys
from multiprocessing import get_context

import numpy as np
import pandas as pd
from numba import njit

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from estimators.policies import location_policy  # noqa: E402

FILE = os.path.join(ROOT, "data", "assumptions", "departures.csv")
POOL = ["sfc", "policy", "rho", "stage"]
MEASURES = ["scv", "lag1", "idc10", "idc100"]
REPLICATIONS, SEED, LARGEST_OCCUPANCY = 8, 1, 4000


@njit(cache=False)
def _run(gamma, mu, k, theta, d, score, steps, warmup, seed, short, long, out):
    np.random.seed(seed)
    n, G = len(gamma), gamma.sum()
    R, arrivals, services, top = G + mu.sum(), np.cumsum(gamma), np.cumsum(mu), score.shape[1] - 1
    q, others = np.zeros(n, np.int64), np.empty(n, np.int64)
    last, previous, in_short, in_long = -1, -1, 0, 0
    for t in range(warmup + steps):
        if t > warmup:                                      # a window ends
            if (t - warmup) % short == 0:
                out[5] += 1
                out[6] += in_short
                out[7] += in_short * in_short
                in_short = 0
            if (t - warmup) % long == 0:
                out[8] += 1
                out[9] += in_long
                out[10] += in_long * in_long
                in_long = 0
        u = np.random.random() * R
        if u < G:                                           # a client packet arrives at VNF i
            i = min(np.searchsorted(arrivals, u, side="right"), n - 1)
            destination = i
            if q[i] >= theta[i] and np.random.random() >= k[i]:
                m = 0
                for c in range(n):
                    if c != i:
                        others[m] = c
                        m += 1
                drawn = min(d, m)
                if drawn < m:                               # the first `drawn` entries become the candidates
                    for a in range(drawn):
                        b = a + np.random.randint(m - a)
                        others[a], others[b] = others[b], others[a]
                best, ties = np.inf, 0
                for a in range(drawn):
                    c = others[a]
                    v = score[c, min(q[c], top)]
                    if v < best:
                        best, destination, ties = v, c, 1
                    elif v == best:
                        ties += 1
                        if np.random.random() * ties < 1.0:
                            destination = c
            q[destination] += 1
        else:                                               # VNF j serves a packet, if it has one
            j = min(np.searchsorted(services, u - G, side="right"), n - 1)
            if q[j] > 0:
                q[j] -= 1
                if t >= warmup:
                    if last >= 0:
                        K = t - last
                        out[0] += 1
                        out[1] += K
                        out[2] += K * K
                        if previous >= 0:
                            out[3] += 1
                            out[4] += K * previous
                        previous = K
                    last = t
                    in_short += 1
                    in_long += 1


def measure(gamma, mu, k, theta, policy, steps, replications=REPLICATIONS, seed=SEED):
    n = len(gamma)
    policy = location_policy(policy, n)
    score = np.tile(np.arange(LARGEST_OCCUPANCY + 1.0), (n, 1)) if policy.score is None else policy.score(mu, LARGEST_OCCUPANCY)
    short = max(1, int(round(10 * (gamma.sum() + mu.sum()) / gamma.sum())))
    values = []
    for r in range(replications):
        o = np.zeros(11)
        _run(gamma, mu, k, theta, max(policy.d, 1), np.ascontiguousarray(score, dtype=float), int(steps), int(steps) // 5, seed + 7919 * r, short, 10 * short, o)
        mean, variance = o[1] / o[0], o[2] / o[0] - (o[1] / o[0]) ** 2
        row = [(mean + variance) / mean ** 2, (o[4] / o[3] - mean ** 2) / (mean + variance)]
        for count, s, s2, window in ((*o[5:8], short), (*o[8:11], 10 * short)):
            m = s / count
            row.append((s2 / count - m * m + m * m / window) / m)       # a window has a fixed number of steps: variance of its random length added
        values.append(row)
    v = np.array(values)
    ci = 2.365 * v.std(axis=0, ddof=1) / np.sqrt(replications)          # t quantile for 8 replications
    return {name + end: x for i, name in enumerate(MEASURES) for end, x in (("", v[:, i].mean()), ("_ci", ci[i]))}


def one_pool(task):
    key, gamma, mu, k, theta = task
    return dict(key, n=len(mu), **measure(gamma, mu, k, theta, key["policy"], 2e7 * max(1, len(mu) / 40)))


def tasks(pools):
    V = pd.read_csv(os.path.join(ROOT, "data", "networks", "vnfs.csv.gz"))
    V = {key: v.sort_values("vnf") for key, v in V[V.sfc.isin(pools.sfc)].groupby(["sfc", "stage"])}
    for r in pools.itertuples():
        v = V[r.sfc, r.stage]
        mu = v.mu.values.astype(float)
        yield dict(sfc=r.sfc, policy=r.policy, rho=r.rho, stage=r.stage), r.rho * v.load.values * mu, mu, v.k.values.astype(float), v.theta.values.astype(np.int64)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--jobs", type=int, default=4)
    parser.add_argument("--check", type=int, metavar="POOLS")
    args = parser.parse_args()
    stored = pd.read_csv(FILE)
    pools = stored.sample(min(args.check, len(stored)), random_state=1) if args.check else stored
    with get_context("spawn").Pool(args.jobs) as p:
        new = pd.DataFrame(p.map(one_pool, list(tasks(pools)), chunksize=1))
    if args.check:
        M = new.merge(stored, on=POOL, suffixes=("", "_stored"))
        largest = max((M[c] - M[c + "_stored"]).abs().max() for c in MEASURES)
        print(M[POOL + MEASURES].round(4).to_string(index=False))
        good = len(M) == len(pools) and largest <= 1e-6
        print("largest difference from the stored values: %.1e%s" % (largest, "" if good else "  DIFFERENT"))
        sys.exit(0 if good else 1)
    new.to_csv(FILE, index=False, float_format="%.9g")
