"""Tests of the assumptions of the PCC against the occupancy recorders of OMNeT++ (data/assumptions/omnet.csv).

    python pipeline/check_assumptions.py [--jobs 4]

(A1): Omega, the fraction of the delegated packets that the PCC assigns to the wrong occupancy of the receiving VNF. (A3): error of the variance of the total occupancy,
with and without the covariance across VNFs (chi_i by (A3), and chi_i = 0).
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
from build_references import RUNS, half_width, read_runs  # noqa: E402
from estimators import pcc  # noqa: E402
from estimators.delay import grid_weights, refine_grid  # noqa: E402

CAMPAIGNS = ["paper_n1_20261214", "paper_n1b_20261229"]      # JSQ and JSQ-PO2C; SED, SED-PO2C and JIQ


def received_flows(result):
    """Rate at which delegated packets join a VNF of every class while it holds x packets under the PCC: probability of x times received rate at x."""
    levels = np.array(sorted(result["grid"]))
    S = result["scaled"]
    flow, mass = np.zeros(S.kept.shape), 0.0
    for w, l in zip(grid_weights(result, levels), levels):
        point = result["grid"][l]
        flow += w * point["p"] * point["a"] * point["r"]
        mass += w
    return flow / mass


def variances(result):
    """Variance of the total occupancy for chi_i = 0 and for chi_i by (A3): between the levels, within a level for independent VNFs, and the
    covariance of every VNF with the total delegated traffic that it causes."""
    grid, levels, psi = result["grid"], result["levels"], result["psi"]
    ls = sorted(grid)
    at = lambda f: np.interp(levels, ls, f)
    between = (psi * levels ** 2).sum() - result["mean_occupancy"] ** 2
    within = (psi * at([grid[l]["var_n"] for l in ls])).sum()
    time = 1 / np.maximum(np.gradient(result["B"], levels), 1e-9)
    across = 0.0
    for c, m in enumerate(result["scaled"].mult):
        sigma, nu = at([grid[l]["sigma"][c] for l in ls]), at([grid[l]["nu"][c] for l in ls])
        across += 2 * m * (psi * -sigma * nu / np.maximum(nu + time, 1e-300) * time).sum()
    return between + within, between + within + across


def one_pool(task):
    key, gamma, mu, k, theta, totals, cells = task
    r = pcc(gamma, mu, k, theta, key["policy"])
    without, with_a3 = variances(r)
    refine_grid(r, eta=0.02)                            # a distribution interpolated between distant levels is too wide; eta = 0 keeps every level in memory
    predicted = received_flows(r)[r["scaled"].cls]
    R = len(totals)
    mean = totals.area_S / totals["T"]
    var = totals.area_S2 / totals["T"] - mean ** 2 + R / (R - 1) * (mean - mean.mean()) ** 2      # includes the variance of the means of the runs
    measured = np.zeros((len(gamma), max(predicted.shape[1], cells.x.max() + 1)))
    np.add.at(measured, (cells.vnf.values, cells.x.values), cells.delegated.values / totals["T"].sum())
    predicted = np.pad(predicted, ((0, 0), (0, measured.shape[1] - predicted.shape[1])))
    misplaced = np.abs(measured - predicted).sum() / (measured.sum() + predicted.sum())
    return dict(key, n=len(gamma), runs=R, misplaced_packets=100 * misplaced, var_S=var.mean(), var_S_ci=float(half_width(var.values)),
                var_error_chi0=100 * (without / var.mean() - 1), var_error=100 * (with_a3 / var.mean() - 1))


def tasks(campaign):
    """One task per pool of the campaign."""
    runs = read_runs(campaign)
    runs["cell"] = runs.groupby(["sfc", "policy", "rho"]).ngroup()
    z = np.load(os.path.join(RUNS, campaign + "_occupancies.npz"))
    totals = pd.DataFrame(dict(cell=runs.cell.values[z["total_run"]], stage=z["total_stage"] - 1, T=z["T"], area_S=z["area_S"], area_S2=z["area_S2"]))
    cells = pd.DataFrame({k: z[k].astype(float) if k in ("time", "delegated") else z[k].astype(int) for k in ("stage", "vnf", "x", "time", "delegated")})
    cells["cell"], cells["stage"] = runs.cell.values[z["run"]], cells.stage - 1
    cells, totals = dict(list(cells.groupby(["cell", "stage"]))), dict(list(totals.groupby(["cell", "stage"])))
    V = pd.read_csv(os.path.join(ROOT, "data", "networks", "vnfs.csv.gz")).sort_values(["sfc", "stage", "vnf"])
    V = dict(list(V[V.sfc.isin(runs.sfc)].groupby(["sfc", "stage"])))
    work = []
    for c, r in runs.drop_duplicates("cell").set_index("cell").iterrows():
        for s in range(r.stages):
            v = V[r.sfc, s]
            mu = v.mu.values.astype(float)
            work.append((dict(sfc=r.sfc, policy=r.policy, rho=r.rho, stage=s), r.rho * v.load.values * mu, mu, v.k.values.astype(float),
                         v.theta.values.astype(np.int64), totals[c, s], cells[c, s]))
    return work


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--jobs", type=int, default=2)
    ap.add_argument("--out", default=os.path.join(ROOT, "data", "assumptions", "omnet.csv"))
    a = ap.parse_args()
    work = sorted((t for c in CAMPAIGNS for t in tasks(c)), key=lambda t: -len(t[1]))      # largest pools first
    with Pool(a.jobs) as pool:
        out = pd.DataFrame(pool.map(one_pool, work, chunksize=1))
    out.sort_values(["sfc", "policy", "rho", "stage"]).to_csv(a.out, index=False)
    print("%d pools; median |error| of Var S: %.1f%% (chi_i = 0: %.1f%%); misplaced packets: median %.1f%%" % (
        len(out), out.var_error.abs().median(), out.var_error_chi0.abs().median(), out.misplaced_packets.median()))


if __name__ == "__main__":
    main()
