"""Step 2: from the per-run data (data/runs/) to the references, i.e. the measured delays with their 95% confidence intervals.

    python pipeline/build_references.py

Writes data/references/pools.csv.gz (one row per pool) and sfcs.csv.gz (end-to-end delays). The table of the single VNFs is large and quick to
rebuild; vnf_references() returns it and keeps a copy in build/.

A cell (SFC, policy, mechanism, utilization) takes its runs from the campaign that has most of them, plus the runs that were added later to
reach the precision targets (ADDED). Runs of other lengths (campaigns n1 and n3) are not used here.

Status of a pool: "reference" if it is used in the comparisons. Otherwise the reason: "growing", "borderline", "left out (CTMC)", "few runs"
(fewer than 10) or "imprecise" (half-width above 5%). A run counts as growing if the mean delay of a pool in its second half exceeds that in its
first half by more than 25%. A cell is growing with 5 growing runs or more and borderline with 2 to 4. Longer simulations of the CTMC (data/references/decisions.csv) only remove cells: a stable cell
that grows there, and a growing cell that does not, are left out. A pool of a cell with a mechanism has the status of its own runs; it is used only
if, in addition, every pool of the same cell without the mechanism is a reference.
"""
import glob
import os

import numpy as np
import pandas as pd
from scipy.stats import t as student_t

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RUNS, REFERENCES, BUILD = (os.path.join(ROOT, *p) for p in (("data", "runs"), ("data", "references"), ("build",)))
MAIN = ["paper_t1_20261031", "paper_t1b_20261105", "paper_t2_20261105", "paper_t2s_20261105", "paper_t3s_20261105", "paper_h_20261111",
        "paper_n7a_20261213", "paper_n7t_20261214", "paper_n7b_20261214", "paper_n7c_20261214", "paper_n4_20261214",
        "paper_f10_20261218", "paper_c9_20261222", "paper_c9s_20261222", "paper_jiq_20261224"]
ADDED = ["paper_n2_20261210", "paper_n2h_20261210"]
CELL = ["sfc", "policy", "mechanism", "rho"]
POOL = CELL + ["stage"]
PROBABILITIES = np.array([.5, .9, .95, .99, .999])
PERCENTILES = ["p50", "p90", "p95", "p99", "p99.9"]


def read_runs(campaign):
    return pd.read_csv(os.path.join(RUNS, campaign + "_runs.csv.gz"), keep_default_na=False, na_values=["", "nan"],
                       dtype={"mechanism": str}).fillna({"mechanism": ""})


def histogram_quantiles(counts, log_min, log_step, q=PROBABILITIES):
    """Quantiles of a histogram with bins of width log_step in the logarithm (first and last entry: below and above the bins), linear in ln t
    within a bin; NaN outside the bins."""
    counts = np.asarray(counts, float)
    cumulative = np.cumsum(counts)
    out = []
    for p in q:
        target = p * cumulative[-1]
        i = int(np.searchsorted(cumulative, target))
        if cumulative[-1] == 0 or i == 0 or i == len(counts) - 1:
            out.append(np.nan)
        else:
            out.append(np.exp(log_min + log_step * (i - 1) + log_step * (target - cumulative[i - 1]) / max(counts[i], 1e-300)))
    return np.array(out)


def half_width(x):
    """Half-width of the 95% confidence interval of the mean over the runs (rows of x)."""
    n = len(x)
    return student_t.ppf(.975, n - 1) / np.sqrt(n) * np.std(x, axis=0, ddof=1) if n > 1 else np.full(np.shape(x)[1:], np.nan)


def selected_runs():
    """Runs behind every cell; column `row`: position in the files of its campaign."""
    available = [c for c in MAIN if os.path.exists(os.path.join(RUNS, c + "_runs.csv.gz"))]
    runs = pd.concat([read_runs(c).assign(campaign=c, row=lambda d: np.arange(len(d))) for c in available], ignore_index=True)
    size = runs.groupby(CELL + ["campaign"]).size().rename("size").reset_index()
    size["order"] = size.campaign.map({c: i for i, c in enumerate(available)})
    best = size.sort_values(["size", "order"]).drop_duplicates(CELL, keep="last")[CELL + ["campaign"]]
    parts = [runs.merge(best, on=CELL + ["campaign"])]
    for c in ADDED:
        if os.path.exists(os.path.join(RUNS, c + "_runs.csv.gz")):
            more = read_runs(c).assign(campaign=c, row=lambda d: np.arange(len(d)))
            parts.append(more[more.run >= 10].merge(best[CELL], on=CELL))
    runs = pd.concat(parts, ignore_index=True)
    if runs.duplicated(CELL + ["run"]).any():
        raise ValueError("a run appears twice")
    return runs.sort_values(CELL + ["run"]).reset_index(drop=True)


def growing_runs():
    """Number of growing runs of every cell, over the campaigns MAIN and ADDED."""
    out = []
    for c in MAIN + ADDED:
        if not os.path.exists(os.path.join(RUNS, c + "_runs.csv.gz")):
            continue
        r = read_runs(c)
        ratio = np.nanmax([r["stage%d_second_half" % s] / r["stage%d_first_half" % s] for s in range(1, 6) if "stage%d_mean" % s in r], axis=0)
        out.append(r.assign(growing=ratio > 1.25)[CELL + ["run", "growing"]])
    runs = pd.concat(out).groupby(CELL + ["run"]).growing.max()
    return runs.groupby(level=CELL).sum().reset_index()


def delegated_shares(runs, vnfs):
    """Delegated packets over client packets of every pool, over all runs."""
    sizes = {sfc: v.groupby("stage").size().values for sfc, v in vnfs.groupby("sfc")}
    data = {c: np.load(os.path.join(RUNS, c + "_vnfs.npz")) for c in runs.campaign.unique()}
    data = {c: (z["first"], z["client"], z["delegated_out"]) for c, z in data.items()}
    out = []
    for cell, r in runs.groupby(CELL):
        start = np.r_[0, np.cumsum(sizes[cell[0]])[:-1]]
        delegated_packets = client_packets = 0.0
        for c, i in zip(r.campaign, r.row):
            first, client, delegated = data[c]
            part = slice(first[i], first[i + 1])
            delegated_packets = delegated_packets + np.add.reduceat(delegated[part].astype(float), start)
            client_packets = client_packets + np.add.reduceat(client[part].astype(float), start)
        out += [dict(zip(CELL, cell), stage=s, delegated_share=x) for s, x in enumerate(delegated_packets / client_packets)]
    return pd.DataFrame(out)


def build():
    runs = selected_runs()
    quantiles = {}
    for c, r in runs.groupby("campaign"):
        z = np.load(os.path.join(RUNS, c + "_delays.npz"))
        counts, first, grid = z["counts"], z["first"], (float(z["log_min"]), float(z["log_step"]))
        for i, K, row in zip(r.index, r.stages, r.row):
            quantiles[i] = np.array([histogram_quantiles(counts[first[row] + s], *grid) for s in range(K + 1)])
    pools, sfcs = [], []
    for cell, r in runs.groupby(CELL):
        K = int(r.stages.iloc[0])
        Q = np.array([quantiles[i] for i in r.index])
        base = dict(zip(CELL, cell), runs=len(r))
        for s in range(K + 1):
            delay = r[("stage%d" % (s + 1) if s < K else "e2e") + "_mean"].values
            row = dict(base, delay=delay.mean(), delay_ci=float(half_width(delay)))
            for j, p in enumerate(PERCENTILES):
                row[p], row[p + "_ci"] = Q[:, s, j].mean(), float(half_width(Q[:, s, j]))
            if s < K:
                pools.append(dict(row, stage=s))
            else:
                sfcs.append(dict(row, stages=K))
    pools, sfcs = pd.DataFrame(pools), pd.DataFrame(sfcs)
    vnfs = pd.read_csv(os.path.join(ROOT, "data", "networks", "vnfs.csv.gz"))
    pools = pools.merge(delegated_shares(runs, vnfs), on=POOL)
    pools = pools.merge(vnfs.groupby(["sfc", "stage"]).size().rename("n").reset_index(), on=["sfc", "stage"])
    pools = pools.merge(growing_runs(), on=CELL, how="left").fillna({"growing": 0})
    pools["status"] = np.select([pools.growing >= 5, pools.growing >= 2], ["growing", "borderline"], "reference")
    decisions = pd.read_csv(os.path.join(REFERENCES, "decisions.csv"))[["sfc", "policy", "rho", "ctmc"]].assign(mechanism="")
    pools = pools.merge(decisions, on=CELL, how="left")
    contradicted = ((pools.growing <= 1) & (pools.ctmc == "growing")) | ((pools.growing >= 5) & pools.ctmc.isin(["steady", "unsettled"]))
    pools.loc[contradicted, "status"] = "left out (CTMC)"
    pools.loc[pools.runs < 10, "status"] = "few runs"
    pools.loc[(pools.status == "reference") & (pools.delay_ci > .05 * pools.delay), "status"] = "imprecise"
    order = POOL + ["n", "status", "runs", "growing", "delegated_share", "delay", "delay_ci"] + [x for p in PERCENTILES for x in (p, p + "_ci")]
    pools = pools[order].sort_values(POOL).reset_index(drop=True)
    pools.to_csv(os.path.join(REFERENCES, "pools.csv.gz"), index=False)
    sfcs.sort_values(CELL).to_csv(os.path.join(REFERENCES, "sfcs.csv.gz"), index=False)
    return pools, sfcs


def vnf_references():
    """Measured quantities of every VNF of the reference pools, means over the runs: occupancy, arrivals (rate), delegated_in and delegated_out
    (rates), delay (Little's law in every run), delay_ci and runs (runs with arrivals at the VNF)."""
    path = os.path.join(BUILD, "vnf_references.pkl")
    sources = [os.path.join(REFERENCES, "pools.csv.gz")] + glob.glob(os.path.join(RUNS, "*_vnfs.npz"))
    if os.path.exists(path) and os.path.getmtime(path) > max(map(os.path.getmtime, sources)):
        return pd.read_pickle(path)
    pools = pd.read_csv(sources[0], keep_default_na=False, na_values=[""]).fillna({"mechanism": "", "status": ""})
    pools = pools[(pools.status == "reference") & (pools.mechanism == "")]
    runs = selected_runs()
    runs = runs[runs.mechanism == ""].merge(pools[["sfc", "policy", "rho"]].drop_duplicates(), on=["sfc", "policy", "rho"])
    data = {}
    for c in runs.campaign.unique():
        z = np.load(os.path.join(RUNS, c + "_vnfs.npz"))
        data[c] = {k: z[k] for k in z.files}
    stage_of = {sfc: v[["stage", "vnf"]].values for sfc, v in
                pd.read_csv(os.path.join(ROOT, "data", "networks", "vnfs.csv.gz")).sort_values(["sfc", "stage", "vnf"]).groupby("sfc")}
    parts = []
    for (sfc, policy, rho), r in runs.groupby(["sfc", "policy", "rho"]):
        take = lambda k: np.array([data[c][k][data[c]["first"][i]:data[c]["first"][i + 1]] for c, i in zip(r.campaign, r.row)], dtype=float)
        T = r.observed_time.values[:, None]
        x, client, d_in, d_out = take("occupancy"), take("client") / T, take("delegated_in") / T, take("delegated_out") / T
        arrivals = client + d_in - d_out
        with np.errstate(invalid="ignore", divide="ignore"):
            delay = np.where(arrivals > 0, x / arrivals, np.nan)
        count = np.isfinite(delay).sum(0)
        with np.errstate(invalid="ignore", divide="ignore"):
            mean = np.nansum(delay, 0) / count
            sd = np.sqrt(np.nansum((delay - mean) ** 2, 0) / (count - 1))
            ci = student_t.ppf(.975, np.maximum(count - 1, 1)) * sd / np.sqrt(count)
        ids = stage_of[sfc]
        parts.append(pd.DataFrame(dict(sfc=sfc, policy=policy, rho=rho, stage=ids[:, 0], vnf=ids[:, 1], occupancy=x.mean(0), arrivals=arrivals.mean(0),
                                       delegated_in=d_in.mean(0), delegated_out=d_out.mean(0), delay=mean, delay_ci=np.where(count > 1, ci, np.nan),
                                       runs=count)))
    out = pd.concat(parts, ignore_index=True).merge(pools[["sfc", "policy", "rho", "stage", "n"]], on=["sfc", "policy", "rho", "stage"])
    os.makedirs(BUILD, exist_ok=True)
    out.to_pickle(path)
    return out


if __name__ == "__main__":
    P, S = build()
    print("%d pools of %d cells" % (len(P), len(S)))
    print(P[P.mechanism == ""].status.value_counts().to_string())
