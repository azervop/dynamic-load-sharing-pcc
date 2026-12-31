"""Step 1: from the raw OMNeT++ output (.sca files) to the per-run data in data/runs/.

    python pipeline/extract_runs.py RAW_DIR --campaign NAME [--out data/runs] [--jobs 4]

RAW_DIR is searched for .sca files (or .sca.gz) named <sfc>__<policy>[__<mechanism>]__r<1000 rho>[__<mechanism>]-rho=<rho>-#<run>.sca. If RAW_DIR has a
folder status/, only runs with a marker of completion in it are read. Files written (columns: data/README.md):
    NAME_runs.csv.gz          one row per run: delays of the stages, of the SFC and of the M/M/1 control queue
    NAME_delays.npz           histograms of the delays, one row per row of NAME_runs.csv.gz
    NAME_vnfs.npz             mean occupancy and packet counts of every VNF
    NAME_occupancies.npz      time and received packets at every occupancy (only for runs with recordOccupancies)
"""
import argparse
import gzip
import os
import re
from multiprocessing import Pool

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
NAME = re.compile(r"^(?P<config>(?P<sfc>.+?_K(?P<K>\d)(?:_r\d+)?)__(?P<policy>[A-Za-z0-9-]+?)(?:__(?P<m1>(?:poll_r|push_T|ann[AB]_r)[0-9p]+))?__r\d+"
                  r"(?:__(?P<m2>scv\d+))?)-rho=(?P<rho>[0-9.]+)-#(?P<run>\d+)\.sca(?:\.gz)?$")
# policy names in the files of the first campaigns
POLICIES = {"PoD2": "PO2C", "PoD3": "PO3C", "SED2": "SED-PO2C", "SED3": "SED-PO3C", "JIQ2": "JIQ-PO2C", "JIQ3": "JIQ-PO3C"}
COUNTERS = {"timeAvgQueue": 0, "freshArrivals": 1, "delegatedIn": 2, "delegatedOut": 3}
VNF = re.compile(r"\.vnf(?:Manager)?(\d+)\[(\d+)\]$")
OCCUPANCY = re.compile(r"^(?:n1|occupancy)\.stage(\d+)(?:\.vnf(\d+))?:(?:(occ|time|deleg|delegated)(\d+)|(\w+))$")
AT_OCCUPANCY = {"occ": "time", "time": "time", "deleg": "delegated", "delegated": "delegated"}


def read_run(path):
    """(row, histograms [series, bin], VNF values [vnf, counter], occupancies) of one run, or None if the run did not finish."""
    m = NAME.match(os.path.basename(path))
    if m is None:
        return None
    stats, vnfs, totals, at = {}, {}, {}, {}
    with (gzip.open if path.endswith(".gz") else open)(path, "rt") as f:
        for line in f:
            if not line.startswith("scalar "):
                continue
            _, module, name, value = line.split()[:4]
            if module.endswith("chainStats"):
                o = OCCUPANCY.match(name)
                if o is None:
                    stats[name] = float(value)
                elif o[2] is None:
                    totals[int(o[1]), o[5]] = float(value)
                elif o[3] is not None:
                    at[int(o[1]), int(o[2]), AT_OCCUPANCY[o[3]], int(o[4])] = float(value)
            elif name in COUNTERS:
                v = VNF.search(module)
                if v:
                    vnfs.setdefault((int(v[1]), int(v[2])), [np.nan] * 4)[COUNTERS[name]] = float(value)
    if "warmup" not in stats:
        return None
    K = int(m["K"])
    series = ["stage%d" % (s + 1) for s in range(K)] + ["e2e", "control"]
    batches = sum(1 for k in stats if k.startswith("control:batchMean"))
    bins = sum(1 for k in stats if k.startswith("control:hist"))
    mechanism = (m["m1"] or "").replace("_r", "_r|").replace("_T", "_T|")
    mechanism = "".join(mechanism.split("|")[:1] + [x.replace("p", ".") for x in mechanism.split("|")[1:]]) or m["m2"] or ""
    row = dict(sfc=m["sfc"], policy=POLICIES.get(m["policy"], m["policy"]), mechanism=mechanism, rho=float(m["rho"]), run=int(m["run"]), stages=K,
               warmup=stats["warmup"], observed_time=stats["batchLength"] * batches)
    for s in series:
        means = np.array([stats["%s:batchMean%d" % (s, b)] for b in range(batches)])
        row[s + "_mean"], row[s + "_packets"] = stats[s + ":mean"], int(stats[s + ":count"])
        with np.errstate(invalid="ignore"):
            halves = [h[~np.isnan(h)] for h in (means[:batches // 2], means[batches // 2:])]
        row[s + "_first_half"], row[s + "_second_half"] = (h.mean() if len(h) else np.nan for h in halves)
    row.update(polls=int(stats["msgProbes"]), replies=int(stats["msgReplies"]), announcements=int(stats["msgBroadcasts"]), events=int(stats["eventCount"]),
               cpu_seconds=stats["cpuSeconds"])
    histograms = np.array([[stats["%s:hist%d" % (s, b)] for b in range(bins)] for s in series], dtype=np.uint32)
    values = np.array([vnfs[v] for v in sorted(vnfs)])
    return row, histograms, values, (totals, at), (stats["histLogMin"], stats["histLogStep"])


def occupancy_table(results):
    """Long tables of the occupancy recorders: totals (run, stage, T, areaS, areaS2) and, per VNF, time and delegated packets at occupancy x."""
    totals, rows = [], []
    for i, (_, _, _, (total, at), _) in enumerate(results):
        stages = sorted({s for s, _ in total})
        totals += [(i, s, total[s, "T"], total[s, "areaS"], total[s, "areaS2"]) for s in stages]
        index = {}
        for s in stages:                                    # the addresses increase with the index of the VNF
            index.update({(s, a): j for j, a in enumerate(sorted({k[1] for k in at if k[0] == s}))})
        cells = {}
        for (s, a, kind, x), v in at.items():
            cells.setdefault((s, index[s, a], x), {})[kind] = v
        rows += [(i, s, j, x, c.get("time", 0.0), c.get("delegated", 0.0)) for (s, j, x), c in sorted(cells.items())]
    t, r = np.array(totals), np.array(rows)
    return dict(total_run=t[:, 0].astype(np.uint32), total_stage=t[:, 1].astype(np.uint8), T=t[:, 2], area_S=t[:, 3], area_S2=t[:, 4],
                run=r[:, 0].astype(np.uint32), stage=r[:, 1].astype(np.uint8), vnf=r[:, 2].astype(np.uint16), x=r[:, 3].astype(np.uint16),
                time=r[:, 4].astype(np.float32), delegated=r[:, 5].astype(np.uint32))


def finished_files(raw_dir):
    files = [os.path.join(d, f) for d, _, names in os.walk(raw_dir) for f in names if f.endswith((".sca", ".sca.gz"))]
    status = os.path.join(raw_dir, "status")
    if os.path.isdir(status):
        def done(path):
            m = NAME.match(os.path.basename(path))
            return m and os.path.exists(os.path.join(status, m["config"], "run-%s.done.json" % m["run"]))
        files = [f for f in files if done(f)]
    return sorted(files)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("raw_dir")
    ap.add_argument("--campaign", required=True)
    ap.add_argument("--out", default=os.path.join(ROOT, "data", "runs"))
    ap.add_argument("--jobs", type=int, default=4)
    a = ap.parse_args()
    files = finished_files(a.raw_dir)
    with Pool(a.jobs) as pool:
        results = [r for r in pool.imap(read_run, files, chunksize=20) if r is not None]
    if not results:
        raise SystemExit("no finished runs in " + a.raw_dir)
    results.sort(key=lambda r: (r[0]["sfc"], r[0]["policy"], r[0]["mechanism"], r[0]["rho"], r[0]["run"]))
    grids = {r[4] for r in results}
    if len(grids) != 1:
        raise SystemExit("the runs use different histogram bins")
    path = os.path.join(a.out, a.campaign)
    os.makedirs(a.out, exist_ok=True)
    pd.DataFrame([r[0] for r in results]).to_csv(path + "_runs.csv.gz", index=False)
    log_min, log_step = grids.pop()
    np.savez_compressed(path + "_delays.npz", counts=np.concatenate([r[1] for r in results]), first=np.cumsum([0] + [len(r[1]) for r in results]),
                        log_min=log_min, log_step=log_step)
    values = np.concatenate([r[2] for r in results])
    np.savez_compressed(path + "_vnfs.npz", first=np.cumsum([0] + [len(r[2]) for r in results]), occupancy=values[:, 0].astype(np.float32),
                        **{n: values[:, i].astype(np.uint32) for i, n in ((1, "client"), (2, "delegated_in"), (3, "delegated_out"))})
    if any(r[3][0] for r in results):
        np.savez_compressed(path + "_occupancies.npz", **occupancy_table(results))
    print("%s: %d runs" % (a.campaign, len(results)))


if __name__ == "__main__":
    main()
