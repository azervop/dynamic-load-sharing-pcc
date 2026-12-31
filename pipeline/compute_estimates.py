"""Step 3: estimates of every simulated pool from the network definitions.

    python pipeline/compute_estimates.py [--jobs 4]                  all pools (hours), to data/estimates/
    python pipeline/compute_estimates.py --check 100 [--jobs 4]      a random sample, compared with the stored estimates

Per pool: FP and PCC (delay, cap, occupancy and delay of every VNF, percentiles of the delay), whether it has a saturated cluster, and, for the
pools that have one stored, the RMF, the convergence rate of Algorithm 1 and the share of delegated packets. The percentiles are read from the bins of the simulator's
histograms, as the measured ones.
"""
import argparse
import os
import sys
from multiprocessing import Pool

for v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ.setdefault(v, "1")
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [ROOT, os.path.join(ROOT, "pipeline")]
from build_references import PERCENTILES, histogram_quantiles  # noqa: E402
from estimators import DelayDistribution, delegated_share, fixed_point, has_saturated_cluster, location_policy, pcc, refined_mean_field  # noqa: E402
from estimators.fixed_point import _without_delegation, birth_death_distributions, delegated_rates, solve_at_cap  # noqa: E402
from estimators.received import ReceivedRates  # noqa: E402

ESTIMATES = os.path.join(ROOT, "data", "estimates")
POOL = ["sfc", "policy", "rho", "stage"]
LOG_MIN, LOG_STEP, BINS = np.log(1e-3), np.log(1e8) / 100, 100


def binned_percentiles(distribution):
    s = distribution.survival(np.exp(LOG_MIN + LOG_STEP * np.arange(BINS + 1)))
    return histogram_quantiles(1e12 * np.r_[1 - s[0], s[:-1] - s[1:], s[-1]], LOG_MIN, LOG_STEP)


def convergence_rate(gamma, mu, k, theta, policy, N=200):
    """Asymptotic convergence rate alpha of the iteration of Algorithm 1: spectral radius of its Jacobian at the fixed point, by ARPACK with
    central differences."""
    from scipy.sparse.linalg import LinearOperator, eigs
    policy = location_policy(policy, len(gamma))
    N = max(N, int(theta.max()))
    star = solve_at_cap(gamma, mu, k, theta, policy, N, tol=1e-13, max_iter=400000)["p"]
    received = ReceivedRates(len(gamma), policy, mu, N)

    def step(p):
        return birth_death_distributions(gamma, mu, k, theta, received(p, delegated_rates(p, gamma, k, theta)), N)[0]

    def jacobian(x):
        x = np.real(x).reshape(star.shape)
        h = 1e-6 / np.abs(x).max()
        return ((step(star + h * x) - step(star - h * x)) / (2 * h)).ravel()
    value = eigs(LinearOperator((star.size,) * 2, matvec=jacobian, dtype=float), k=1, which="LM", tol=1e-9, maxiter=20000, ncv=min(star.size - 1, 40),
                 v0=(_without_delegation(gamma, mu, N) - star).ravel(), return_eigenvectors=False)
    return float(abs(value[0]))


def estimate(task):
    import warnings
    warnings.filterwarnings("ignore")
    key, gamma, mu, k, theta, cutoff, alpha, share = task
    policy = key["policy"]
    row = dict(key, n=len(gamma))
    cluster = None if policy.startswith("JIQ") else has_saturated_cluster(gamma, mu, k, policy)
    fp = fixed_point(gamma, mu, k, theta, policy)
    r = pcc(gamma, mu, k, theta, policy, fp=fp)
    row.update(status=fp["status"], saturated_cluster={None: "n/a", True: "yes", False: "no"}[cluster],
               fp_delay=fp["mean_delay"], fp_N=fp["N"], fp_cap_ok=fp["cap_ok"], fp_iterations=fp["iterations"], pcc_delay=r["mean_delay"])
    if r["status"] == "ok":
        row.update(pcc_N=r["N"], pcc_cap_ok=r["cap_ok"])
    for m in ("pcc", "fp"):
        q = binned_percentiles(DelayDistribution(r, m.upper())) if r["status"] == "ok" else [np.nan] * 5
        row.update({"%s_%s" % (m, p): x for p, x in zip(PERCENTILES, q)})
    if cutoff == cutoff:
        rmf = refined_mean_field(gamma, mu, k, theta, policy, cutoff=int(cutoff), time_limit=3600)
        row.update(rmf_delay=rmf["mean_delay"], rmf_valid=rmf["valid"], rmf_cutoff=cutoff)
    if alpha:
        row["alpha"] = convergence_rate(gamma, mu, k, theta, policy)
    if share:
        row.update(pcc_delegated_share=delegated_share(r), fp_delegated_share=delegated_share(r, "FP"))
    vnfs = pd.DataFrame(dict(key, vnf=np.arange(len(gamma)), fp_E_n=fp["E_n"], fp_E_T=fp["E_T"], pcc_E_n=r["E_n"], pcc_E_T=r["E_T"]))
    return row, vnfs


def tasks(stored):
    V = pd.read_csv(os.path.join(ROOT, "data", "networks", "vnfs.csv.gz")).sort_values(["sfc", "stage", "vnf"])
    V = {key: v for key, v in V.groupby(["sfc", "stage"])}
    alpha, share = (set(pd.read_csv(os.path.join(ESTIMATES, f + ".csv.gz"))[POOL].itertuples(index=False, name=None))
                    for f in ("convergence", "delegated_shares"))
    for r in stored.itertuples():
        v = V[r.sfc, r.stage]
        mu = v.mu.values.astype(float)
        yield (dict(sfc=r.sfc, policy=r.policy, rho=r.rho, stage=r.stage), r.rho * v.load.values * mu, mu, v.k.values.astype(float),
               v.theta.values.astype(np.int64), r.rmf_cutoff, *((r.sfc, r.policy, r.rho, r.stage) in x for x in (alpha, share)))


def check(rows, vnfs, stored):
    """Largest relative difference per column between new and stored estimates."""
    alpha = pd.read_csv(os.path.join(ESTIMATES, "convergence.csv.gz"))[POOL + ["alpha"]]
    stored = stored.merge(alpha, on=POOL, how="left").merge(pd.read_csv(os.path.join(ESTIMATES, "delegated_shares.csv.gz")), on=POOL, how="left")
    V = pd.read_csv(os.path.join(ESTIMATES, "vnfs.csv.gz"))
    good = True
    # 1e-6: the stored values of the VNFs have 7 digits. PCC: rounding differences between machines can change the levels of its grid, which moves
    # single values (a change of the input by 1e-13 does the same): 95% of them must agree within 1e-4, and all within 1e-2.
    for new, old, key in ((rows, stored, POOL), (vnfs, V, POOL + ["vnf"])):
        M = new.merge(old, on=key, suffixes=("", "_stored"))
        for c in [c for c in new if c not in key and c + "_stored" in M]:
            a, b = M[c], M[c + "_stored"]
            if pd.api.types.is_numeric_dtype(a) and not pd.api.types.is_bool_dtype(a):
                both = a.notna() & b.notna()
                difference = ((a - b).abs() / b.abs().clip(lower=1e-12))[both]
                worst = difference.max() if both.any() else 0.0
                # stored for a part of the pools only: percentiles (references), RMF, alpha and the delegated shares
                partial = c.startswith(("rmf", "alpha")) or c.endswith("share") or c.split("_")[-1] in PERCENTILES
                ok = worst <= (1e-2 if c.startswith("pcc") else 1e-5 if c == "alpha" else 1e-6)
                ok = ok and (not c.startswith("pcc") or (difference > 1e-4).mean() <= .05) and (partial or (a.isna() == b.isna()).all())
                print("%-18s %6d values, largest relative difference %.1e%s" % (c, both.sum(), worst, "" if ok else "  DIFFERENT"))
            else:
                both = a.notna() & b.notna() if c == "rmf_valid" else slice(None)
                wrong = (a[both].astype(object).fillna("").astype(str) != b[both].astype(object).fillna("").astype(str)).sum()
                ok = wrong == 0
                print("%-18s %6d values, %d different" % (c, len(a), wrong))
            good &= bool(ok)
    print("SAME" if good else "DIFFERENT")
    return good


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--check", type=int, default=0, metavar="POOLS")
    ap.add_argument("--jobs", type=int, default=4)
    a = ap.parse_args()
    stored = pd.read_csv(os.path.join(ESTIMATES, "pools.csv.gz"), keep_default_na=False, na_values=[""], low_memory=False)
    if a.check:
        stored = stored.sample(a.check, random_state=1)
        stored.loc[stored.n * stored.rmf_cutoff > 1500, "rmf_cutoff"] = np.nan          # keeps the check short
    work = sorted(tasks(stored), key=lambda t: -len(t[1]))
    with Pool(a.jobs) as pool:
        out = list(pool.imap_unordered(estimate, work, chunksize=1))
    rows, vnfs = pd.DataFrame([r for r, _ in out]).sort_values(POOL), pd.concat([v for _, v in out]).sort_values(POOL + ["vnf"])
    if a.check:
        sys.exit(not check(rows, vnfs, stored))
    rows[POOL + ["n", "alpha"]].dropna().to_csv(os.path.join(ESTIMATES, "convergence.csv.gz"), index=False)
    shares = ["pcc_delegated_share", "fp_delegated_share"]
    rows[POOL + shares].dropna().to_csv(os.path.join(ESTIMATES, "delegated_shares.csv.gz"), index=False)
    rows.drop(columns=["alpha"] + shares).to_csv(os.path.join(ESTIMATES, "pools.csv.gz"), index=False)
    vnfs.to_csv(os.path.join(ESTIMATES, "vnfs.csv.gz"), index=False, float_format="%.7g")


if __name__ == "__main__":
    main()
