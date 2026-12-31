"""OMNeT++ configurations (.ini) of the simulated SFCs.

A cell is an SFC, a location policy and a utilization, with an optional mechanism. Every cell becomes one [Config] section. Inputs:
  data/networks/vnfs.csv.gz   one row per VNF: sfc, stage, vnf, mu, load (client traffic over service rate at rho = 1), k, theta, lone
  data/runs/cells.csv.gz      one row per simulated cell: campaign, config, sfc, policy, mechanism, rho, sim_time, warmup, replications
Mechanisms: poll_r<seconds>, push_T<seconds>, annA_r<seconds> and annB_r<seconds> (JIQ with announcements, with and without a registry), scv<100 x SCV of the service times>, occupancies (extra recorders), or none.

    python omnet/make_configs.py --campaign paper_h_20261111 --out omnet/configs
    python omnet/make_configs.py --sfc mixed_Ewrandom_n10_K3 --policy PO2C --rho 0.9 --sim-time 4000 --warmup 1000 --out omnet/configs
"""
import argparse
import math
import os
import re

import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TYPES = ["IDS", "FIREWALL", "ROUTER", "NAT", "STAGE5"]

GENERAL = """[General]
num-rngs = 3
seed-set = ${{repetition}}
repeat = {replications}
**.delegating = false
**.vnfManager*[*].processingTime = exponential(0.0001s, 2)
**.controlManager.processingTime = exponential(0.0001s, 2)
**.delegSwitch*.processingTime = exponential(0.0001s, 2)
**.sink.processingTime = exponential(0.0001s, 2)
**.cdelay = 0.0001s
**.ivnf_cdelay = 0.0001s
**.vnf*[*].pktQueueingDelayMean.statistic-recording = true
**.vnf*[*].pktMeanInterarrivalTime.statistic-recording = true
**.vnf*[*].pktInterarrivalCount.statistic-recording = true
**.controlVnf.pktQueueingDelayMean.statistic-recording = true
**.*.statistic-recording = false
**.vector-recording = true
**.scalar-recording = true
**.param-recording = false
"""


def num(x):
    return "%.10g" % x


def policy_parameters(policy):
    """(locationPolicy, numCandidates) of a policy name of the paper; 0 candidates stands for all other VNFs."""
    m = re.fullmatch(r"(?:(JSQ|SED|JIQ)-)?PO(\d+)C", policy)
    if m:
        return m.group(1) or "JSQ", int(m.group(2))
    if policy not in ("JSQ", "SED", "JIQ", "Random"):
        raise ValueError("unknown location policy %r" % policy)
    return policy, 0


def service_time(mean, scv=1.0):
    """Exponential, Erlang (SCV < 1) or two-phase hyperexponential with balanced means (SCV > 1)."""
    if scv == 1.0:
        return "exponential(%ss)" % num(mean)
    if scv < 1:
        return "erlang_k(%d, %ss)" % (round(1 / scv), num(mean))
    mean = float(num(mean))                                # the simulations of the paper used the mean with 10 digits here
    p = (1 + math.sqrt((scv - 1) / (scv + 1))) / 2
    return "(uniform(0, 1) < %s ? exponential(%ss) : exponential(%ss))" % (num(p), num(mean / (2 * p)), num(mean / (2 * (1 - p))))


def config_section(name, vnfs, policy, rho, sim_time, warmup, mechanism=""):
    """Lines of one [Config] section; vnfs: the rows of one SFC, ordered by stage and VNF."""
    stages = [S for _, S in vnfs.groupby("stage")]
    K, capacity = len(stages), len(stages[0])              # the service rates of every stage sum to its number of VNFs
    location_policy, d = policy_parameters(policy)
    scv = int(mechanism[3:]) / 100 if mechanism.startswith("scv") else 1.0
    end, warm = num(sim_time), num(warmup)
    L = ["[Config %s]" % name, "network = PoolChain%d" % K, "sim-time-limit = %ss" % end]
    if mechanism == "occupancies":
        L.append("**.chainStats.recordOccupancies = true")
    if mechanism.startswith(("annA_r", "annB_r")):
        L += ["**.chainStats.announceDelay = %ss" % mechanism[6:], "**.chainStats.announceRegistry = %s" % ("true" if mechanism[3] == "A" else "false")]
    L += ["**.n%d = %d" % (s + 1, len(S)) for s, S in enumerate(stages)]
    for s in range(K - 1):
        lone = bool(stages[s].lone.iloc[0])
        L.append('**.handoff%d = "%s"' % (s + 1, "lone" if lone else "weighted"))
        if not lone:
            L.append('**.handoffSwitch%d.weights = "%s"' % (s + 1, " ".join(num(x) for x in stages[s + 1].load * stages[s + 1].mu)))
    L += ['**.source[*].sfcSequenceStr = "%s"' % " ".join(TYPES[:K]), '**.chainStats.stageTypes = "%s"' % " ".join(TYPES[:K]),
          "**.chainStats.warmup = %ss" % warm, "**.chainStats.simEnd = %ss" % end, "**.warmup = %ss" % warm,
          "**.source[*].sourcePacketEnd = %ss" % end, "**.controlSource.sourcePacketEnd = %ss" % end, "**.controlSource.sourcePacketInit = 0s",
          "**.controlSource.sourcePacketInterarrival = exponential(1s / (${rho=%s} * %s))" % (num(rho), num(capacity)),
          "**.controlVnf.processingTime = exponential(%ss)" % num(1 / capacity)]
    for v in stages[0].itertuples():
        rate = v.load * v.mu
        L += ["**.source[%d].sourcePacketInit = %s" % (v.vnf, "0s" if rate > 0 else num(2 * sim_time) + "s"),     # no client traffic: never starts
              "**.source[%d].sourcePacketInterarrival = %s" % (v.vnf, "exponential(1s / (${rho} * %s))" % num(rate) if rate > 0 else "1s")]
    for i, S in enumerate(stages, 1):
        L += ["**.vnfManager%d[*].delegating = true" % i, '**.vnfManager%d[*].locationPolicy = "%s"' % (i, location_policy),
              "**.vnfManager%d[*].numCandidates = %d" % (i, d)]
        if mechanism.startswith("poll_r"):
            L.append("**.vnfManager%d[*].pollDelay = %ss" % (i, mechanism[6:]))
        if mechanism.startswith("push_T"):
            L.append("**.vnfManager%d[*].pushPeriod = %ss" % (i, mechanism[6:]))
        for v in S.itertuples():
            if location_policy == "SED":
                L.append("**.vnf%d[%d].serviceRate = %s" % (i, v.vnf, num(v.mu)))
            L += ["**.vnf%d[%d].processingTime = %s" % (i, v.vnf, service_time(1 / v.mu, scv)),
                  "**.vnfManager%d[%d].keepProbability = %s" % (i, v.vnf, num(v.k)), "**.vnfManager%d[%d].threshold = %d" % (i, v.vnf, v.theta)]
    return L


def load_vnfs(path=os.path.join(ROOT, "data", "networks", "vnfs.csv.gz")):
    return {sfc: V for sfc, V in pd.read_csv(path).sort_values(["sfc", "stage", "vnf"]).groupby("sfc")}


def write(path, cells, vnfs):
    replications = cells.replications.unique()
    if len(replications) != 1:
        raise ValueError("the cells of one file need the same number of replications")
    blocks = [config_section(c.config, vnfs[c.sfc], c.policy, c.rho, c.sim_time, c.warmup, c.mechanism) for c in cells.itertuples()]
    text = GENERAL.format(replications=replications[0]) + "".join("\n" + "\n".join(b) + "\n" for b in blocks)
    with open(path, "w") as f:
        f.write(text.replace("network = ", "network = sfcpools.networks."))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--campaign", help="all cells of this campaign in data/runs/cells.csv.gz")
    ap.add_argument("--sfc")
    ap.add_argument("--vnfs", default=os.path.join(ROOT, "data", "networks", "vnfs.csv.gz"), help="file with the VNFs, for other SFCs than those of the paper")
    ap.add_argument("--policy", default="JSQ")
    ap.add_argument("--mechanism", default="")
    ap.add_argument("--rho", type=float)
    ap.add_argument("--sim-time", type=float)
    ap.add_argument("--warmup", type=float)
    ap.add_argument("--replications", type=int, default=10)
    ap.add_argument("--out", default=os.path.join(ROOT, "omnet", "configs"))
    a = ap.parse_args()
    if a.campaign:
        cells = pd.read_csv(os.path.join(ROOT, "data", "runs", "cells.csv.gz"), keep_default_na=False)
        cells, name = cells[cells.campaign == a.campaign], a.campaign
        if cells.empty:
            ap.error("no such campaign")
    else:
        if None in (a.sfc, a.rho, a.sim_time, a.warmup):
            ap.error("need --campaign, or --sfc, --rho, --sim-time and --warmup")
        name = "__".join(x for x in (a.sfc, a.policy, a.mechanism.replace(".", "p"), "r%d" % round(1000 * a.rho)) if x)
        cells = pd.DataFrame([dict(config=name, sfc=a.sfc, policy=a.policy, mechanism=a.mechanism, rho=a.rho, sim_time=a.sim_time, warmup=a.warmup,
                                   replications=a.replications)])
    os.makedirs(a.out, exist_ok=True)
    write(os.path.join(a.out, name + ".ini"), cells, load_vnfs(a.vnfs))
    print("%s: %d configurations" % (os.path.join(a.out, name + ".ini"), len(cells)))


if __name__ == "__main__":
    main()
