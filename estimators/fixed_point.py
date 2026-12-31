"""Fixed point (FP) of a pool: Algorithm 1 of the paper.

Every VNF i is a birth-death process with arrival rate kept_i(x) + r_i(x) and service rate mu_i, where kept_i(x) is gamma_i below the
threshold and k_i gamma_i from the threshold on, and the received rates r_i follow from the distributions of the other VNFs as if all VNFs
were independent (estimators.received). Occupancies beyond the cap N follow a geometric distribution, since the rates are constant there.
"""
import numpy as np
from numba import njit

from .existence import existence_test
from .policies import location_policy
from .received import ReceivedRates

INITIAL_CAP, MAX_CAP, EPS_N = 200, 3200, 1e-4
EDGE = 1e-5                      # a tail ratio closer to one than this is not distinguished from one by the tolerance of the iteration
TOL, MAX_ITER = 1e-7, 50000
LOADS = (0.5, 0.6, 0.7, 0.8, 0.85, 0.9, 0.95, 0.975, 1.0)


def pool_arrays(gamma, mu, k, theta):
    gamma, mu, k = (np.asarray(v, float) for v in (gamma, mu, k))
    theta = np.asarray(theta, np.int64)
    if not gamma.shape == mu.shape == k.shape == theta.shape == (len(gamma),):
        raise ValueError("gamma, mu, k and theta must have one value per VNF")
    if (gamma < 0).any() or (mu <= 0).any() or ((k < 0) | (k > 1)).any() or (theta < 0).any():
        raise ValueError("need gamma >= 0, mu > 0, 0 <= k <= 1 and theta >= 0")
    return gamma, mu, k, theta


@njit(cache=True)
def birth_death_distributions(gamma, mu, k, theta, r, N):
    """Distributions on 0..N, normalized with their geometric tail, and the tail ratios t_i."""
    n = len(gamma)
    p = np.zeros((n, N + 1))
    t = np.zeros(n)
    lu = np.zeros(N + 1)
    for j in range(n):
        lu[0] = 0.0
        for x in range(1, N + 1):
            b = (gamma[j] if x - 1 < theta[j] else k[j] * gamma[j]) + r[j, x - 1]
            lu[x] = lu[x - 1] + np.log(b / mu[j])
        t[j] = (k[j] * gamma[j] + r[j, N]) / mu[j]
        top = lu.max()
        Z = 0.0
        for x in range(N + 1):
            p[j, x] = np.exp(lu[x] - top)
            Z += p[j, x]
        ratio = min(t[j], 1.0 - 1e-9)                 # t_j >= 1 is reported through t; the distribution is kept finite
        Z += p[j, N] * ratio / (1.0 - ratio)
        for x in range(N + 1):
            p[j, x] /= Z
    return p, t


def delegated_rates(p, gamma, k, theta):
    """delta_j = (1 - k_j) gamma_j P(n_j >= theta_j)."""
    below = np.array([p[j, :theta[j]].sum() for j in range(len(gamma))])
    return (1 - k) * gamma * np.maximum(0.0, 1.0 - below)


def _iterate(gamma, mu, k, theta, received, N, p, damping, tol, max_iter):
    """Successive substitution; returns (distributions, tail ratios, iterations, converged)."""
    t = np.zeros(len(gamma))
    for m in range(1, max_iter + 1):
        new, t = birth_death_distributions(gamma, mu, k, theta, received(p, delegated_rates(p, gamma, k, theta)), N)
        new = (1 - damping) * p + damping * new
        change = np.abs(new - p).max()
        p = new
        if not np.isfinite(change):
            break
        if change < tol:
            return p, t, m, True
    return p, t, m, False


def _without_delegation(gamma, mu, N):
    """Start of the iteration: every VNF with its client traffic alone (an empty VNF if that exceeds its service rate)."""
    p = np.zeros((len(gamma), N + 1))
    for j, load in enumerate(gamma / mu):
        if load < 1:
            p[j] = (1 - load) * load ** np.arange(N + 1)
        else:
            p[j, 0] = 1.0
    return p


def solve_at_cap(gamma, mu, k, theta, policy, N, tol=TOL, max_iter=MAX_ITER, load_steps=True):
    """Fixed point for the cap N. If the direct iteration fails, the traffic is increased in steps (LOADS), each solution being the start
    of the next one. The solution is unique, so the start only affects the number of iterations."""
    received = ReceivedRates(len(gamma), policy, mu, N)
    p, t, iterations, ok = _iterate(gamma, mu, k, theta, received, N, _without_delegation(gamma, mu, N), 1.0, tol, max_iter)
    if load_steps and not (ok and t.max() < 1):
        p = _without_delegation(0.5 * gamma, mu, N)
        for c in LOADS:
            p, t, m, ok = _iterate(c * gamma, mu, k, theta, received, N, p, 0.5, tol if c == 1.0 else 1e-7, max_iter)
            iterations += m
            if not ok or t.max() >= 1:
                break
    converged = bool(ok and t.max() < 1)
    ratio = np.minimum(t, 1 - 1e-9)
    E_n = (p[:, :N] * np.arange(N)).sum(1) + p[:, N] * (N / (1 - ratio) + ratio / (1 - ratio) ** 2)
    throughput = mu * (1 - p[:, 0])
    E_T = np.where(throughput > 1e-12, E_n / np.where(throughput > 1e-12, throughput, 1), 0.0)
    return dict(status="ok" if converged else "not converged" if t.max() < 1 else "no fixed point", N=N, p=p, t=t, E_n=E_n, E_T=E_T,
                P_idle=p[:, 0].copy(), iterations=iterations)


def independent_of_cap(gamma, mu, k, policy, N):
    """True if the scores do not change beyond N, there is one candidate, or no packet is delegated: the received rates are then constant
    from N on, and the fixed point does not depend on the cap."""
    if ((1 - k) * gamma <= 0).all() or (len(gamma) - 1 if policy.all_candidates else policy.d) <= 1:
        return True
    if policy.score is None:
        return False
    s = policy.score(mu, 2 * N)[:, N:]
    return bool((s == s[:, :1]).all())


def iterate_from_empty(gamma, mu, k, theta, policy, N, tol=TOL, max_iter=MAX_ITER):
    """The iteration from the empty pool. Its iterates only grow, so a tail ratio >= 1 proves that there is no fixed point for this cap."""
    received = ReceivedRates(len(gamma), policy, mu, N)
    p = np.zeros((len(gamma), N + 1))
    p[:, 0] = 1.0
    for _ in range(max_iter):
        new, t = birth_death_distributions(gamma, mu, k, theta, received(p, delegated_rates(p, gamma, k, theta)), N)
        if t.max() >= 1:
            return "no fixed point"
        change = np.abs(new - p).max()
        p = new
        if change < tol:
            return "ok"
    return "undecided"


def fixed_point(gamma, mu, k, theta, policy="JSQ", N=INITIAL_CAP, N_max=MAX_CAP, eps_N=EPS_N, tol=TOL, max_iter=MAX_ITER, check_existence=True):
    """Fixed point with the cap chosen by the algorithm: N is doubled while some VNF holds more than N packets with probability >= eps_N,
    or while there is no fixed point for the cap although one may exist without it.

    Returns a dict: status ("ok"; "no fixed point"; "undecided": not excluded by the existence test, but not found up to N_max, or a tail ratio within EDGE of one;
    "not converged": iteration limit), mean_occupancy, mean_delay, E_n, E_T, P_idle (per VNF), N, cap_ok (False: the result depends on
    the cap), beyond (largest probability of more than N packets), p and t (distributions and tail ratios), iterations.
    """
    gamma, mu, k, theta = pool_arrays(gamma, mu, k, theta)
    policy = location_policy(policy, len(gamma)) if isinstance(policy, str) else policy
    N = max(int(N), int(theta.max()))
    nan = np.full(len(gamma), np.nan)
    empty = dict(mean_occupancy=np.nan, mean_delay=np.nan, beyond=np.nan, cap_ok=False, E_n=nan, E_T=nan, P_idle=nan, p=None)
    if check_existence and existence_test(gamma, mu, k, theta, policy)["verdict"] == "none":
        return dict(empty, status="no fixed point", N=N, t=nan, iterations=0)
    while True:
        r = solve_at_cap(gamma, mu, k, theta, policy, N, tol, max_iter)
        free = independent_of_cap(gamma, mu, k, policy, N)
        if r["status"] != "ok":
            r.update(empty)
            if r["status"] == "not converged" or free:
                return r
            answer = "no fixed point"                  # a cap that is too small can cause this by itself: look for a larger one
            while 2 * N <= N_max and answer == "no fixed point":
                N *= 2
                answer = iterate_from_empty(gamma, mu, k, theta, policy, N)
            if answer != "ok":
                return dict(r, status="undecided", N=N)
            continue
        if r["t"].max() > 1 - EDGE and ((1 - k) * gamma > 0).any():
            # the iterates may converge although a VNF loses its probability to infinity, i.e. although there is no fixed point
            return dict(r | empty, status="undecided")
        r["beyond"] = float((r["p"][:, -1] * r["t"] / (1 - r["t"])).max())
        r["cap_ok"] = r["beyond"] < eps_N or free
        r["mean_occupancy"] = float(r["E_n"].sum())
        r["mean_delay"] = r["mean_occupancy"] / gamma.sum()
        if r["cap_ok"] or 2 * N > N_max:
            return r
        N *= 2
