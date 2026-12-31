"""Simulation of the CTMC of a pool by uniformization at the constant rate sum(gamma) + sum(mu).

Every step is one transition of the uniformized chain, whose stationary distribution is that of the CTMC, so time averages are averages over
steps. A client packet that finds VNF i at or above its threshold theta_i is kept with probability k_i and delegated otherwise; the location
policy chooses its destination among the other VNFs, with ties broken uniformly at random. Replications run in parallel with their own seeds.
"""
import numpy as np
from numba import njit, prange

from estimators.policies import location_policy


@njit(cache=True)
def _pick(cumulative, u):
    lo, hi = 0, len(cumulative) - 1
    while lo < hi:
        m = (lo + hi) // 2
        if cumulative[m] > u:
            hi = m
        else:
            lo = m + 1
    return lo


@njit(cache=True)
def _run(gamma, mu, k, theta, d, all_candidates, score, steps, warmup, every, seed, total, busy, entered, occupancy, idle, samples, delegated):
    np.random.seed(seed)
    n = len(gamma)
    Lambda = gamma.sum()
    rate = Lambda + mu.sum()
    cum_gamma = np.cumsum(gamma)
    cum_mu = np.cumsum(mu)
    L = len(total) - 1
    q = np.zeros(n, np.int64)
    S = 0
    B = 0.0
    candidates = np.empty(max(n - 1, 1), np.int64)
    scored = score.shape[0] > 0
    top = score.shape[1] - 1
    for step in range(warmup + steps):
        recording = step >= warmup
        if recording:
            s = min(S, L)
            total[s] += 1
            busy[s] += B
            if (step - warmup) % every == 0:
                for j in range(n):
                    occupancy[s, j] += q[j]
                    if q[j] == 0:
                        idle[s, j] += 1
                samples[s] += 1
        u = np.random.random() * rate
        if u < Lambda:
            i = _pick(cum_gamma, u)
            destination = i
            if q[i] >= theta[i] and n > 1 and np.random.random() >= k[i]:
                if recording:
                    delegated[i] += 1
                for a in range(n - 1):
                    candidates[a] = a if a < i else a + 1
                polled = n - 1
                if not all_candidates:
                    polled = min(d, n - 1)
                    for a in range(polled):              # partial shuffle: the first `polled` entries are a uniform sample
                        b = a + np.random.randint(n - 1 - a)
                        c = candidates[a]
                        candidates[a] = candidates[b]
                        candidates[b] = c
                best = np.inf
                ties = 0
                for a in range(polled):
                    c = candidates[a]
                    v = score[c, min(q[c], top)] if scored else float(q[c])
                    if v < best:
                        best = v
                        destination = c
                        ties = 1
                    elif v == best:
                        ties += 1
                        if np.random.random() * ties < 1.0:
                            destination = c
            if recording:
                entered[min(S, L)] += 1
            if q[destination] == 0:
                B += mu[destination]
            q[destination] += 1
            S += 1
        else:
            j = _pick(cum_mu, u - Lambda)
            if q[j] > 0:
                q[j] -= 1
                S -= 1
                if q[j] == 0:
                    B -= mu[j]


@njit(parallel=True, cache=True)
def _replications(gamma, mu, k, theta, d, all_candidates, score, steps, warmup, every, seed, total, busy, entered, occupancy, idle, samples,
                  delegated):
    for r in prange(total.shape[0]):
        _run(gamma, mu, k, theta, d, all_candidates, score, steps, warmup, every, seed + 7919 * r, total[r], busy[r], entered[r], occupancy[r],
             idle[r], samples[r], delegated[r])


def simulate(gamma, mu, k, theta, policy="JSQ", steps=10**8, warmup=None, replications=8, seed=1, max_total=4000, every=8):
    """Independent replications of `steps` transitions after `warmup` (default: steps / 10) from the empty pool.

    Returns a dict of arrays with one row per replication. Index s is the total occupancy, capped at max_total:
      total[r, s]         steps with total occupancy s
      busy[r, s]          sum of the service rate of the busy VNFs over these steps
      entered[r, s]       packets that entered the pool in these steps
      samples[r, s]       samples (one every `every` steps) with total occupancy s
      occupancy[r, s, i]  sum of the occupancy of VNF i over these samples
      idle[r, s, i]       samples among them in which VNF i is idle
      delegated[r, i]     delegated packets of VNF i; delegated_rate: the same per unit of time
    """
    gamma, mu, k = (np.asarray(v, float) for v in (gamma, mu, k))
    theta = np.asarray(theta, np.int64)
    n = len(gamma)
    policy = location_policy(policy, n) if isinstance(policy, str) else policy
    score = np.zeros((0, 1)) if policy.score is None else np.ascontiguousarray(policy.score(mu, int(max_total)), float)
    steps, warmup, R, L = int(steps), int(steps // 10 if warmup is None else warmup), int(replications), int(max_total)
    total, busy, entered, samples = (np.zeros((R, L + 1)) for _ in range(4))
    occupancy, idle = np.zeros((R, L + 1, n)), np.zeros((R, L + 1, n))
    delegated = np.zeros((R, n), np.int64)
    _replications(gamma, mu, k, theta, int(policy.d), bool(policy.all_candidates), score, steps, warmup, int(every), int(seed), total, busy,
                  entered, occupancy, idle, samples, delegated)
    rate = gamma.sum() + mu.sum()
    return dict(total=total, busy=busy, entered=entered, occupancy=occupancy, idle=idle, samples=samples, delegated=delegated,
                delegated_rate=delegated * (rate / steps), rate=rate, Lambda=gamma.sum())


def summary(result):
    """Means over the replications, with 95% confidence intervals (half-widths)."""
    total = result["total"]
    s = np.arange(total.shape[1])
    means = (total * s).sum(1) / total.sum(1)
    R = len(means)
    ci = 1.96 * means.std(ddof=1) / np.sqrt(R) if R > 1 else np.nan
    count, samples = total.sum(0), result["samples"].sum()
    with np.errstate(invalid="ignore", divide="ignore"):
        service_rate = result["busy"].sum(0) / count
    return dict(mean_occupancy=means.mean(), ci=ci, mean_delay=means.mean() / result["Lambda"], ci_delay=ci / result["Lambda"],
                replication_means=means, E_n=result["occupancy"].sum((0, 1)) / samples, P_idle=result["idle"].sum((0, 1)) / samples,
                distribution=count / count.sum(), service_rate=service_rate, delegated_rate=result["delegated_rate"].mean(0),
                beyond_max_total=count[-1] / count.sum())
