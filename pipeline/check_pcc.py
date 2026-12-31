"""Numerical properties of the PCC that are not proved, on 120 random references per location policy (data/assumptions/scaled_fixed_points.csv).

    python pipeline/check_pcc.py [--jobs 4]               all pools of the stored file
    python pipeline/check_pcc.py --check 20 [--jobs 4]    a random sample, compared with the stored values
    python pipeline/check_pcc.py --fails 50 [--jobs 4]    counts of Fail for a random sample of all references, compared with data/assumptions/fails.csv.gz

Per pool, at the final cap N: `B_smallest_step`, the smallest relative step of the service rate B between consecutive levels of the grid (negative: B decreases);
`a_decreases`, 1 if the scale a decreases between two levels above that of the fixed point; `starts`, the levels at which two starting points of ScaledFP are
compared (those next to the 50th, 90th and 99th percentiles of psi, if above the level of the fixed point), and `starts_difference`, the largest difference
between the two resulting distributions. The starting points are the solution at the neighbouring level and the same geometric distribution for every VNF.
`down`, `up`, `refine`: calls of ScaledFP in the three phases of ExtendGrid, and `*_fail`, those that returned Fail.
"""
import argparse
import os
import sys
from multiprocessing import get_context

for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [ROOT, os.path.join(ROOT, "pipeline")]
from check_departures import POOL, tasks  # noqa: E402
from estimators import pcc  # noqa: E402

PCC = sys.modules["estimators.pcc"]
FILE, FAILS = (os.path.join(ROOT, "data", "assumptions", f) for f in ("scaled_fixed_points.csv", "fails.csv.gz"))
PHASES = ["down", "up", "refine"]
COUNTS = [p + end for p in PHASES for end in ("", "_fail")]


class Counted(PCC.ScaledFixedPoints):
    """Records the calls of ScaledFP. The estimator creates a new object for every cap, so the last one belongs to the final cap."""
    last = None

    def __init__(self, *args):
        super().__init__(*args)
        self.calls, self.solved = dict.fromkeys(COUNTS, 0), []
        Counted.last = self

    def solve(self, level, p, log_a):
        solution = super().solve(level, p, log_a)
        if self.solved:                                                 # the first call is at the level of the fixed point
            phase = "up" if level > max(self.solved) else "down" if level < min(self.solved) else "refine"
            self.calls[phase] += 1
            self.calls[phase + "_fail"] += solution is None
        if solution is not None:
            self.solved.append(level)
        return solution


def counted_pcc(task):
    key, gamma, mu, k, theta = task
    PCC.ScaledFixedPoints = Counted
    Counted.last = None
    r = pcc(gamma, mu, k, theta, policy=key["policy"])
    assert r["status"] == "ok", (key, r["status"])
    return r, dict(key, n=len(mu), N=r["N"], **(Counted.last.calls if Counted.last else dict.fromkeys(COUNTS, 0)))


def fails(task):
    return counted_pcc(task)[1]


def one_pool(task):
    r, row = counted_pcc(task)
    grid, S = r["grid"], r["scaled"]
    levels = np.array(sorted(grid))
    B, a = (np.array([grid[x][f] for x in levels]) for f in ("B", "a"))
    row["B_smallest_step"] = (np.diff(B) / B[1:]).min()
    row["a_decreases"] = int((np.diff(a[levels >= r["fp_level"] - 1e-9]) < -1e-12).any())
    differences = []
    for q in (.5, .9, .99):
        level = r["levels"][min(np.searchsorted(np.cumsum(r["psi"]), q), len(r["levels"]) - 1)]
        j = np.abs(levels - level).argmin()
        if min(level, levels[j]) <= r["fp_level"] + 1e-6:
            continue
        near = grid[levels[j - 1]]
        geometric = np.tile(.97 ** np.arange(near["p"].shape[1]), (len(near["p"]), 1))
        x, y = S.solve(levels[j], near["p"], near["log_a"]), S.solve(levels[j], geometric / geometric.sum(1, keepdims=True), 0.0)
        assert x is not None and y is not None, row
        differences.append(np.abs(x[0] - y[0]).max())
    return dict(row, starts=len(differences), starts_difference=max(differences, default=np.nan))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--jobs", type=int, default=4)
    parser.add_argument("--check", type=int, metavar="POOLS")
    parser.add_argument("--fails", type=int, metavar="POOLS")
    args = parser.parse_args()
    stored, sample = pd.read_csv(FAILS if args.fails else FILE), args.fails or args.check
    pools = stored.sample(min(sample, len(stored)), random_state=1) if sample else stored
    with get_context("spawn").Pool(args.jobs, maxtasksperchild=60) as p:
        new = pd.DataFrame(p.map(fails if args.fails else one_pool, list(tasks(pools)), chunksize=1))
    if not sample:
        new.to_csv(FILE, index=False, float_format="%.6g")
        sys.exit()
    M = new.merge(stored, on=POOL, suffixes=("", "_stored"))
    columns = ["up_fail", "down_fail"] if args.fails else ["a_decreases", "starts", "up_fail", "down_fail"]
    print(M[POOL + ["n", "N"] + columns].to_string(index=False))
    different = sum((M[c] != M[c + "_stored"]).sum() for c in columns)
    print("%d pools, %d values different from the stored ones" % (len(M), different))
    print("A single call can succeed or fail with other versions of the numerical libraries, since Fail depends on the last digits; the mean hardly changes.")
    sys.exit(0 if len(M) == len(pools) else 1)
