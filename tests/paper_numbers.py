"""Recomputes from data/ the numbers quoted in the text of the Results section and of the Supplementary Material.

    python tests/paper_numbers.py            prints every number with the value in the paper; "DIFFERENT" if it does not round to it

A number that the data of this repository cannot give (studies on the CTMC, timings on other machines) is not listed.
"""
import os
import sys

import numpy as np
import pandas as pd
from scipy import stats

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "figures"))
from style import CELL, POOL, is_dispatching, pool_table, read, references  # noqa: E402
from build_references import RUNS, half_width, read_runs  # noqa: E402
from tables import stability_cells  # noqa: E402
from vnfs import vnf_table  # noqa: E402

results = []


def check(what, value, stated):
    """stated: the number as printed in the paper, or a tuple of numbers."""
    values, texts = (value, stated) if isinstance(stated, tuple) else ((value,), (stated,))
    ok = True
    for v, t in zip(values, texts):
        t = t.replace(",", "")
        decimals = len(t.split(".")[1]) if "." in t else 0
        ok &= bool(abs(float(v) - float(t)) <= 0.5 * 10 ** -decimals + 1e-9)
    results.append(ok)
    print("%-9s %-92s %s  [paper: %s]" % ("ok" if ok else "DIFFERENT", what, ", ".join("%.5g" % v for v in values), ", ".join(texts)))


def section(title):
    print("\n" + title)


med = lambda x: x.abs().median()
p95 = lambda x: x.abs().quantile(.95)
lohi = lambda x: (x.min(), x.max())
P, R, V = pool_table(), references(), vnf_table()
V = V[~is_dispatching(V.sfc)].merge(R[POOL + ["equal_rates"]], on=POOL)
R["half"], R["spare"] = 100 * R.delay_ci / R.delay, (R.n * (1 - R.rho)).round(3)
V["half"], V["share"] = 100 * V.delay_ci / V.delay, V.delegated_in / V.arrivals
within = lambda m: (R[m + "_delay"] - R.delay).abs() <= .05 * R.delay + R.delay_ci

section("Setup")
check("references", len(R), "15,399")
left = P[P.status.isin(["borderline", "left out (CTMC)", "imprecise"])]
check("pools left out", len(left), "232")
check("... lowest rho; all under JIQ, PO2C, SED-PO2C (1 = yes)", (left.rho.min(), left.policy.isin(["JIQ", "PO2C", "SED-PO2C"]).all()), ("0.8", "1"))
repeats = (R.equal_rates & R.policy.isin(["SED"])) | (R.equal_rates & (R.policy == "SED-PO2C")) | ((R.n == 3) & R.policy.str.contains("PO2C"))
check("references that repeat a model already counted", repeats.sum(), "307")
W = V[V.half.notna()]
check("half-width of the VNFs and of the pools: median", (W.half.median(), R.half.median()), ("2.6", "0.7"))
check("without the repeated references, change of median and p95 of the PCC below 0.05",
      (med(R[~repeats].e_pcc) - med(R.e_pcc), p95(R[~repeats].e_pcc) - p95(R.e_pcc)), ("0.0", "0.0"))

section("Accuracy")
check("PCC: median, p95", (med(R.e_pcc), p95(R.e_pcc)), ("0.54", "3.3"))
check("PCC at 0.99: median, p95", (med(R[R.rho == .99].e_pcc), p95(R[R.rho == .99].e_pcc)), ("1.0", "3.7"))
check("FP: signed median at 0.99", R[R.rho == .99].e_fp.median(), "-36")
check("% within 5% + half-width if every pool left out were an exception", 100 * within("pcc").sum() / (len(R) + len(left)), "97.4")
check("% within 5% + half-width: PCC, FP", (100 * within("pcc").mean(), 100 * within("fp").mean()), ("98.9", "65"))
U, E = R[~R.equal_rates], R[R.equal_rates]
J = U[U.policy == "JIQ"].groupby("rho")[["e_pcc", "e_fp"]].median()
check("JIQ, unequal rates: PCC at 0.95; ratio to the FP (about half)", (J.e_pcc[.95], J.e_pcc[.95] / J.e_fp[.95]), ("-6.2", "0.5"))
check("JIQ, equal rates: every median of the PCC over rho within 0.5 (1 = yes)", E[E.policy == "JIQ"].groupby("rho").e_pcc.median().abs().max() <= .5, "1")
check("JIQ, equal rates: largest underestimate", E[E.policy == "JIQ"].e_pcc.min(), "-40")
common = U.pivot_table(index=["sfc", "rho", "stage"], columns="policy", values="e_pcc").dropna()
q = common.abs().quantile(.95)
check("... p95 of the PCC: JIQ; lowest and highest of the others", (q["JIQ"], *lohi(q.drop("JIQ"))), ("6.9", "1.5", "1.8"))

section("VNFs")
g = V[V.rho >= .95].groupby(["policy", "equal_rates"]).e_pcc.apply(med)
two = [("JSQ", False), ("JIQ", True), ("JIQ", False)]
check("rho >= 0.95: median |e| per policy and set of rates, except three", lohi(g.drop(two)), ("0.5", "0.9"))
check("... JSQ, unequal rates; JIQ, equal and unequal rates", tuple(g[two]), ("1.5", "1.7", "3.2"))
X = V[(V.rho >= .9) & (V.n >= 10) & (V.occupancy > 1e-3) & (V.arrivals > 0)]
C, D = X[X.load > 0], X[X.load == 0]
check("no client traffic: PCC, FP", (D.e_pcc.median(), D.e_fp.median()), ("-0.9", "-7.2"))
check("... JSQ: PCC, FP", tuple(D[D.policy == "JSQ"][["e_pcc", "e_fp"]].median()), ("-4.7", "-26"))
C = C[(C.delegated_in / C.arrivals).between(.9, 1)]
check("more than 90% of the packets received by delegation: PCC, FP under JSQ and SED",
      tuple(C[C.policy == p]["e_" + m].median() for p in ("JSQ", "SED") for m in ("pcc", "fp")), ("-4.6", "-54", "2.5", "-9.3"))

section("RMF")
M = R[(R.n <= 20) & R.policy.isin(["JSQ", "PO2C"])]
valid = M[M.e_rmf.notna()]
share = 100 * M.e_rmf.notna().groupby(M.rho).mean()
check("% valid: lowest for rho <= 0.7; at 0.95 (about half), 0.99", (share[share.index <= .7].min(), share[.95] / 100, share[.99]), ("100", "0.5", "3"))
check("valid at 0.99", (valid.rho == .99).sum(), "13")

section("Spare capacity, pool size, designs")
s = R.groupby("spare").e_fp.median()
spare = R.n * (1 - R.rho)
b = np.digitize(spare, np.logspace(np.log10(spare.min()), np.log10(spare.max()), 16))
g = R.groupby(b).e_pcc.agg(["median", "size"])
check("PCC: largest median per bin of Fig. fp_spare(a)", g[g["size"] >= 20]["median"].abs().max(), "1.4")
b = np.digitize(spare, np.logspace(np.log10(spare.min()), np.log10(spare.max() + 1e-9), 17))
g = R.groupby([b, R.policy]).e_pcc.agg(["median", "size"])
check("... for a single location policy", g[g["size"] >= 20]["median"].abs().max(), "3.0")
name = R.sfc.str.extract(r"^(?P<design>.+)_(?P<structure>[ECX])(?P<handoff>wrandom|random|lone)_n\d+_K(?P<K>\d)(?:_r\d+)?$")
T = R.join(name)
T = T[(T.rho >= .9) & T.n.between(5, 160) & (T.structure == "E") & (T.K == "3")]


def matched(X, by):
    """Only the sizes and utilizations with references for every value of `by`."""
    k = X.groupby(["n", "rho"])[by].transform("nunique")
    return X[k == X[by].nunique()]


A = matched(T[(T.policy == "JSQ") & (T.handoff == "wrandom") & (T.design != "random")], "design").groupby("design")
fp, pc = A.e_fp.apply(med), A.e_pcc.apply(med)
check("designs, FP: theta = 2, 10", tuple(fp[["equal_2", "equal_10"]]), ("22", "6.8"))
check("designs, PCC: smallest and largest", lohi(pc), ("0.5", "1.5"))
for policy, stated in (("SED", None), ("PO2C", None), ("SED-PO2C", None), ("JIQ", "4.4")):
    g = matched(T[(T.policy == policy) & (T.handoff == "wrandom") & (T.design != "random")], "design").groupby("design").e_pcc.apply(med)
    if stated:
        check("designs, PCC, %s: largest (wide = 1)" % policy, (g.max(), g.idxmax() == "wide"), (stated, "1"))
    else:
        check("designs, PCC, %s: largest at most 2 (1 = yes)" % policy, g.max() <= 2, "1")
for policy, stated in (("JSQ", ("1.9", "1")), ("SED", ("1.7", "1")), ("JIQ", (None, "5.2"))):
    g = matched(T[(T.policy == policy) & (T.design == "mixed")], "handoff").groupby("handoff")
    for m, numbers in zip(("fp", "pcc"), stated):
        if numbers is None:
            continue
        e = g["e_" + m].apply(med)
        r = e.lone / e.wrandom if m == "fp" else e.lone
        check("%s: %s" % (policy, "FP, lone source over weighted handoff" if m == "fp" else "PCC, lone source"), r, numbers)

section("SFCs")
X = R[R.sfc.str.contains("_K5") & (R.rho >= .9)]
for handoff, F in (("weighted", X[X.sfc.str.contains("wrandom")]), ("lone", X[X.sfc.str.contains("lone")])):
    e = F.groupby(["policy", "stage"]).e_pcc.median()
    others = e.drop("JIQ").abs().max()
    if handoff == "weighted":
        check("5 pools, weighted: PCC by position, largest without JIQ; JIQ", (others, *lohi(e["JIQ"])), ("1.0", "-5.0", "-3.5"))
    else:
        check("5 pools, lone source: the same", (others, e["JIQ"].min()), ("2.1", "-7.3"))
whole = P.groupby(CELL).status.apply(lambda s: (s == "reference").all())
Z = R.merge(whole[whole].reset_index()[CELL], on=CELL).groupby(CELL + ["equal_rates"])[["pcc_delay", "fp_delay"]].agg(["sum", "size"])
Z = pd.DataFrame(dict(pcc=Z.pcc_delay["sum"], fp=Z.fp_delay["sum"], pools=Z.pcc_delay["size"])).reset_index()
F = read("references", "sfcs.csv.gz")
Z = Z.merge(F[F.mechanism.isna()][CELL + ["delay", "stages"]], on=CELL)
Z = Z[Z.pools == Z.stages]
for m, stated in (("pcc", ("0.3", "0.5", "6.0")), ("fp", ("0.9", "4.0", "61"))):
    g = (100 * (Z[m] / Z.delay - 1)).groupby([Z.policy.mask(Z.equal_rates & (Z.policy == "SED"), "JSQ"), Z.equal_rates])  # equal rates: SED is JSQ
    check("end to end, %s: lowest and highest median |e|, highest p95" % m.upper(), (*lohi(g.apply(med)), g.apply(p95).max()), stated)

section("Percentiles")
pct = ["p50", "p90", "p95", "p99", "p99.9"]
err = {m: pd.DataFrame({p: 100 * (R["%s_%s" % (m, p)] / R[p] - 1) for p in pct}) for m in ("pcc", "fp")}
check("all references, PCC: median |e|, p50 to p99 and p99.9", (*lohi(err["pcc"][pct[:4]].apply(med)), med(err["pcc"]["p99.9"])), ("0.5", "0.6", "1.1"))
H = err["pcc"][R.rho >= .95]
check("rho >= 0.95: references", len(H), "5,075")
J = H[R.policy[H.index] == "JIQ"]
check("rho >= 0.95, JIQ, PCC: median |e| of p50, p99.9", (med(J["p50"]), med(J["p99.9"])), ("3.1", "11"))

section("Assumptions")
A = read("assumptions", "covariance_ctmc.csv")[["error", "error_chi1", "error_chi0"]].median()
check("(A3), covariance: chi by (A3), 1, 0", (A.error, A.error_chi1, A.error_chi0), ("10.9", "20.6", "34.0"))
A = read("assumptions", "variance_ctmc.csv")
J = A.policy == "JIQ"
check("(A3), variance on the CTMC, policies other than JIQ: with, without", (med(A[~J].var_error), med(A[~J].var_error_chi0)), ("3.3", "9.3"))
check("(A3), variance on the CTMC, JIQ: with, without, largest", (med(A[J].var_error), med(A[J].var_error_chi0), A[J].var_error.max()), ("13", "12", "92"))
X = A[A.reference == "exact"]
check("exact CTMC: combinations; median and largest error of the mean; median under JIQ", (len(X), med(X.mean_error), X.mean_error.abs().max(), med(X[X.policy == "JIQ"].mean_error)), ("35", "0.8", "12", "2.5"))
A = A[A.reference == "simulated"]
check("(A2): median and largest change of the mean under the other rates", tuple((100 * ((1 + A.mean_error_other_rates / 100) / (1 + A.mean_error / 100) - 1)).abs().agg(["median", "max"])), ("0.05", "0.5"))
A = read("assumptions", "omnet.csv").merge(references(dispatching=True)[POOL], on=POOL)
jiq, equal = A.policy == "JIQ", A.sfc.str.startswith("equal")
check("OMNeT++: references", len(A), "253")
check("OMNeT++, all but JIQ: median |e| of the variance with and without", (med(A.var_error[~jiq]), med(A.var_error_chi0[~jiq])), ("4.1", "7.7"))
check("OMNeT++, all but JIQ: the two largest errors", tuple(A.var_error[~jiq].abs().nlargest(2)), ("42", "32"))
X = A[jiq & equal & (A.n == 10)]
check("OMNeT++, JIQ, equal service rates, |F| = 10: error of the variance with and without", (X.var_error.median(), X.var_error_chi0.median()), ("47", "10"))
M = A.misplaced_packets
by = M.groupby(A.policy).median().sort_values()
check("OMNeT++: misplaced packets, median over all; largest under SED and JSQ (1 = yes)", (M.median(), float(set(by.index[-2:]) == {"SED", "JSQ"})), ("2.0", "1"))
check("OMNeT++: largest fraction of misplaced packets; references above 5%", (M.max(), (M > 5).sum()), ("9.7", "23"))
check("OMNeT++: misplaced packets at |F| = 10, rho = 0.99, JSQ", M[(A.policy == "JSQ") & (A.n == 10) & (A.rho == .99)].median(), "1.5")

section("Numerical solution of the PCC")
A = read("assumptions", "scaled_fixed_points.csv")
check("pools; per policy", (len(A), *lohi(A.policy.value_counts())), ("600", "120", "120"))
check("smallest relative step of B, times 1e6; pools on which a decreases", (1e6 * A.B_smallest_step.min(), A.a_decreases.sum()), ("-4", "343"))
check("two starting points: cases; largest difference, times 1e4", (A.starts.sum(), 1e4 * A.starts_difference.max()), ("1,492", "1.6"))
A = read("assumptions", "fails.csv.gz")
check("references with a Fail; under JIQ; downward", (((A.up_fail + A.down_fail) > 0).sum(), (A[A.policy == "JIQ"].up_fail > 0).sum(), (A.down_fail > 0).sum()), ("4,548", "0", "5"))
A = read("assumptions", "slope.csv")
check("exact slope: pools; largest change of the mean", (len(A), A.change.abs().max()), ("200", "0.4"))
A = read("assumptions", "close_to_saturation.csv")
A["e_pcc"], A["e_fp"] = (100 * (A[m + "_occupancy"] / A.occupancy - 1) for m in ("pcc", "fp"))
high = A.rho >= .99
check("close to saturation, rho >= 0.99: largest |e| of the PCC, half-width", (A.e_pcc[high].abs().max(), A.occupancy_ci_percent.max()), ("2.4", "3.2"))
check("... FP at 0.995, at least 58 (1 = yes)", A.e_fp[A.rho == .995].max() <= -58, "1")
for p, stated in (("JSQ", ("0.6", "2.2")), ("PO2C", ("0.8", "3.7")), ("JIQ", ("0.3", "1.6"))):
    check("... PCC at 0.9 and 0.95, %s" % p, lohi(A.e_pcc[~high & (A.policy == p)]), stated)

section("Largest errors")
X = R[~within("pcc") & (R.policy == "JIQ")]
e = R.groupby("policy").e_pcc.agg(["min", "max"])
check("JIQ, lowest and highest error", (e["min"]["JIQ"], X.e_pcc.max()), ("-39.8", "8.8"))
X = R[~within("pcc")]
check("errors above 5% + half-width: references", len(X), "174")
Y = R.merge(X[(X.policy == "JIQ") & (X.e_pcc < 0)][["sfc", "rho", "stage"]], on=["sfc", "rho", "stage"]).groupby("policy").e_pcc.apply(med)
check("... the pools underestimated under JIQ: JSQ, SED, JIQ", (Y["JSQ"], Y["SED"], Y["JIQ"]), ("0.7", "0.4", "7.8"))

section("Stability")
G = stability_cells()
grows = G.outcome.isin(["growing", "short test", "other"])
check("growing cells, without a fixed point", (grows.sum(), (grows & ~G.fixed_point).sum()), ("701", "619"))
check("stable cells without a fixed point", ((G.outcome == "stable") & ~G.fixed_point).sum(), "1")
check("cells: in the table, stable, left out", (len(G), (G.outcome == "stable").sum(), (G.outcome == "left out").sum()), ("5,720", "4,961", "58"))
check("... growing in the short test only", (G.outcome == "short test").sum(), "195")
other = G[G.outcome == "other"]
check("... not simulated in full", len(other), "477")
check("no saturated cluster: cells, growing", ((G.cluster == "no").sum(), ((G.cluster == "no") & grows).sum()), ("3,791", "0"))
check("stable cells with a saturated cluster and a fixed point", ((G.cluster == "yes") & G.fixed_point & (G.outcome == "stable")).sum(), "368")
X = R[R.saturated_cluster == "yes"]
check("references with a saturated cluster: median |e| of the PCC, FP", (med(X.e_pcc), med(X.e_fp)), ("1.2", "10"))
section("Convergence of Algorithm 1")
A = read("estimates", "convergence.csv.gz").merge(R[POOL + ["fp_iterations", "equal_rates"]], on=POOL)
A["factor"] = 1 / (1 - A.alpha)
check("references", len(A), "15,399")
g = A.groupby(["rho", "policy"]).factor.median()
check("median factor per policy at 0.5 (lowest, highest)", lohi(g[.5]), ("1.1", "1.1"))
check("... at 0.9", lohi(g[.9]), ("3.0", "3.9"))
check("... at 0.99", lohi(g[.99]), ("12", "42"))
i = A.groupby("rho").fp_iterations
check("median iterations at 0.5, 0.9, 0.99", tuple(i.median()[[.5, .9, .99]]), ("8", "38", "410"))
check("most iterations: rho <= 0.9, all", (i.max()[lambda s: s.index <= .9].max(), i.max().max()), ("1,205", "36,856"))
over = A.factor > 1 / (1 - A.rho) * (1 + 1e-9)
check("factor above 1 / (1 - rho): references, %", (over.sum(), 100 * over.mean()), ("699", "4.5"))
check("largest factor", A.factor.max(), "4,930")
X = A[A.sfc.str.contains("_Ewrandom_") & (A.rho >= .9)].assign(x=lambda d: (1 - d.rho) * d.factor)
g = X.groupby(["policy", "n"]).x.median()
check("(1 - rho) x factor by pool size, without SED", lohi(g.drop("SED")), ("0.17", "0.37"))
check("(1 - rho) x factor, SED, |F| = 5 and 320", (g["SED"][5], g["SED"][320]), ("0.26", "0.92"))

section("Outside the model")
E = read("estimates", "pools.csv.gz")[POOL + ["pcc_delay", "fp_delay"]].merge(read("estimates", "delegated_shares.csv.gz"), on=POOL, how="left")
O = read("references", "pools.csv.gz")
X = O[O.mechanism.notna()].merge(E, on=POOL).merge(whole[whole].reset_index()[CELL].assign(usable=True), on=CELL, how="left")
X[["kind", "x"]] = X.mechanism.str.extract(r"^(poll_r|push_T|annA_r|annB_r|scv)([0-9.]+)$")
X["x"] = X.x.astype(float)
X["equal"] = X.sfc.str.startswith("equal_5_")
check("measured delays, left out", (len(X), (~((X.usable == True) & (X.status == "reference"))).sum()), ("4,941", "63"))  # noqa: E712
none = X[(X.kind == "annA_r") & ~X.equal & (X.n == 320) & (X.rho == .95)].groupby("x").delay.mean()
check("JIQ with a registry, unequal rates, |F| = 320, 0.95: delay at 0.5, 1, 2 s", tuple(none[[.5, 1, 2]]), ("99", "179", "234"))
X = X[(X.usable == True) & (X.status == "reference")].copy()  # noqa: E712
for m in ("pcc", "fp"):
    wait = np.where(X.kind.isin(["poll_r", "annA_r"]), X.x * X[m + "_delegated_share"], 0.0)
    X["e_" + m] = 100 * ((X[m + "_delay"] + wait) / X.delay - 1)
X = X[X.rho.isin([.8, .9, .95])]                                     # the utilizations of Fig. outside
median = lambda T: T.groupby(["x", "rho"])[["e_pcc", "e_fp"]].median()  # noqa: E731
Y = X[(X.kind == "poll_r") & ~X.equal]
both = pd.concat([median(Y[Y.policy == p]) for p in ("PO2C", "SED-PO2C")])
check("polling: PCC, lowest and highest median", lohi(both.e_pcc), ("-1.9", "0.7"))
check("polling: FP", lohi(both.e_fp), ("-5.4", "-0.8"))
check("polling, equal rates: PCC", lohi(median(X[(X.kind == "poll_r") & X.equal]).e_pcc), ("-0.9", "1.1"))
for kind, equal, levels, stated in (("annA_r", True, (.01, .1, .5), ("-0.3", "-2.2", "-12")), ("annB_r", True, (.1, .5, 2), ("-1.2", "-4.8", "-15")),
                                    ("annB_r", False, (.1, .5, 2), ("-3.9", "-12", "-32"))):
    g = median(X[(X.kind == kind) & (X.equal == equal)]).e_pcc
    check("JIQ, %s, %s rates, 0.95" % ("registry" if kind == "annA_r" else "own lists", "equal" if equal else "unequal"), tuple(g[t][.95] for t in levels), stated)
g, h = (median(X[(X.kind == "push_T") & (X.policy == p)]).e_pcc for p in ("JSQ", "SED"))
check("push, JSQ, T = 0.1: largest median of the PCC (magnitude)", g[.1].abs().max(), "1.0")
check("push, 0.95: JSQ at 1, 10 s; SED at 1 s", (g[1.][.95], g[10.][.95], h[1.][.95]), ("-12", "-70", "-15"))
g, h = (median(X[(X.kind == "scv") & (X.equal == e)]).e_pcc for e in (False, True))
for scv, stated, stated_equal in ((25, ("25", "36"), ("21", "24")), (200, ("-19", "-24"), ("-16", "-19"))):
    check("SCV %g: PCC at 0.9, 0.95" % (scv / 100), (g[scv][.9], g[scv][.95]), stated)
    check("SCV %g, equal rates" % (scv / 100), (h[scv][.9], h[scv][.95]), stated_equal)

section("Dispatching designs")
D = references(dispatching=True)
D = D[is_dispatching(D.sfc)]
A = D[D.policy.isin(["JSQ", "PO2C"])]
for X, what, stated in ((D, "all policies", ("1,260", "1.7", "7.4", "7.5", "61")),):
    check("%s: references; median of PCC, FP; p95 of PCC, FP" % what, (len(X), med(X.e_pcc), med(X.e_fp), p95(X.e_pcc), p95(X.e_fp)), stated)
check("references under JSQ and PO2C", len(A), "662")
g = A.groupby("policy")
check("PCC: median under JSQ, PO2C; p95", (*g.e_pcc.apply(med), *g.e_pcc.apply(p95)), ("1.6", "1.6", "6.2", "5.4"))
check("PCC: largest median and p95 over rho", (A.groupby("rho").e_pcc.apply(med).max(), A.groupby("rho").e_pcc.apply(p95).max()), ("2.7", "6.9"))
check("FP: % negative; signed median JSQ, PO2C", (100 * (A.e_fp < 0).mean(), *g.e_fp.median()), ("97", "-14.9", "-3.5"))
check("FP at rho >= 0.95: JSQ, PO2C", tuple(A[A.rho >= .95].groupby("policy").e_fp.median()), ("-45.6", "-12.0"))
for file, sfcs, stated in (("lin_raghavendra_1992.csv", "JSQ", ("168", "1.5", "4.9", "1.5", "6.1", "15.0", "76")), ("abdul_jaleel_2024.csv", "PO2C", ("158", "5.0", "41", "1.2", "4.5", "3.4", "24"))):
    X = A.merge(read("baselines", file)[POOL + ["delay"]].rename(columns={"delay": "published"}), on=POOL)
    X["e_published"] = 100 * (X.published / X.delay - 1)
    check("%s: references; median, p95 of the published method, PCC, FP" % sfcs, (len(X), *(f(X["e_" + m]) for m in ("published", "pcc", "fp") for f in (med, p95))), stated)
    Y = X[X.rho == .95].groupby("n")
    if sfcs == "JSQ":
        check("JSQ at 0.99, 0.95: median |e| of the PCC, published", tuple(med(X[X.rho == r]["e_" + m]) for r in (.99, .95) for m in ("pcc", "published")), ("0.7", "1.9", "3.2", "2.8"))
    else:
        check("PO2C at 0.95, |F| = 5, 160: published, FP", tuple(Y["e_" + m].median()[n] for n in (5, 160) for m in ("published", "fp")), ("-51.5", "-28.2", "-1.5", "-1.1"))
X = D[D.sfc.str.startswith("dispatch_mixed")].groupby("policy")
for p, stated in (("SED", ("168", "2.4", "5.8", "9.2", "74")), ("SED-PO2C", ("161", "1.3", "4.0", "3.9", "35"))):
    Y = X.get_group(p)
    check("%s, unequal rates: references; PCC median, p95; FP median, p95" % p, (len(Y), med(Y.e_pcc), p95(Y.e_pcc), med(Y.e_fp), p95(Y.e_fp)), stated)
Y = D[D.policy == "JIQ"]
check("JIQ: references; PCC median, p95; lowest and highest error", (len(Y), med(Y.e_pcc), p95(Y.e_pcc), *lohi(Y.e_pcc)), ("269", "2.4", "14", "-33", "36"))

section("Departures of a pool")
A = read("assumptions", "departures.csv")
check("pools; policies", (len(A), A.policy.nunique()), ("193", "5"))
for what, X, stated in (("spread client traffic", A[A.stage == 0], ("126", "0.996", "1.003", "0.002", "0.95", "1.02")), ("lone source", A[A.stage == 1], ("67", "0.98", "1.07", "0.016", "0.84", "1.02"))):
    check("%s: pools; SCV; largest |correlation|; windows of 100" % what, (len(X), *lohi(X.scv), X.lag1.abs().max(), *lohi(X.idc100)), stated)
X = A[A.stage == 1].lag1
check("lone source: lowest and highest correlation", lohi(X), ("-0.008", "0.016"))
X, Y = A.loc[A.scv.idxmax()], A.loc[A.idc100.idxmin()]
check("largest SCV: |F|, rho; lowest value for windows of 100: |F|, rho, JIQ (1 = yes)", (X.n, X.rho, Y.n, Y.rho, Y.policy == "JIQ"), ("5", "0.5", "40", "0.9", "1"))

section("Run time (stored measurements)")
T = read("timings", "pools.csv")
ratio = T.idealsim_seconds / T.pcc_seconds
high = T.rho >= .95
check("timed pools: JSQ, PO2C, SED, SED-PO2C, JIQ", tuple((T.policy == p).sum() for p in ("JSQ", "PO2C", "SED", "SED-PO2C", "JIQ")), ("1,307", "1,012", "1,075", "735", "794"))
check("half-width 1%: % of pools on which the PCC is faster, median speed-up", (100 * (ratio > 1).mean(), ratio.median()), ("93", "9.2"))
check("half-width 5%: % on which idealsim is faster; % on which the PCC is, rho >= 0.95", (100 * (ratio / 25 < 1).mean(), 100 * (ratio[high] / 25 > 1).mean()), ("74", "60"))
g = T.groupby([T.rho.round(4), "n"]).pcc_seconds.median()
check("PCC: median seconds at 0.99 for |F| = 320", g[.99][320], "11")
check("PCC over FP, median; orders of magnitude of OMNeT++ over PCC", ((T.pcc_seconds / T.fp_seconds).median(), np.log10((T.omnet_seconds / T.pcc_seconds).median())), ("3.9", "3"))
check("RMF over PCC, median above 50 (1 = yes)", (T.rmf_seconds / T.pcc_seconds).median() > 50, "1")

A = read("timings", "idealsim_precision.csv")
check("idealsim at the scaled lengths: runs, % within the half-width", (len(A), 100 * (A.error.abs() <= A.required_half_width).mean()), ("400", "90"))
A = read("timings", "percentiles.csv")
check("percentiles over the mean: lowest and highest median per policy", lohi((A.percentiles_seconds / A.mean_seconds).groupby(A.policy).median()), ("2", "5"))

section("Simulation protocol")
sets = []
for c in sorted(f[:-len("_runs.csv.gz")] for f in os.listdir(RUNS) if f.endswith("_runs.csv.gz")):
    r = read_runs(c)
    size = r.sfc.str.extract(r"_n(\d+)_")[0].astype(float)
    r["control"] = r.control_mean - (1 / (size * (1 - r.rho)) + 1e-4 / (1 - 1e-4 * r.rho * size) + 1e-4)
    sets += [(key, x) for key, x in r.groupby(CELL + ["mechanism"]) if len(x) >= 10]
cells, seen, done = [], set(), set()
for key, x in sorted(sets, key=lambda s: -len(s[1])):     # one set of runs per cell, the largest; none shares a run (equal seeds) with another
    if key in done:
        continue
    done.add(key)
    if seen.isdisjoint(x.control_mean):
        seen.update(x.control_mean)
        cells.append((key[2], x.control.mean(), abs(x.control.mean()) <= half_width(x.control.values)))
K = pd.DataFrame(cells, columns=["rho", "error", "covered"])
k, n = K.covered.sum(), len(K)
check("M/M/1 control: cells, % covered, interval",
      (n, 100 * k / n, 100 * stats.beta.ppf(.025, k, n - k + 1), 100 * stats.beta.ppf(.975, k + 1, n - k)), ("8,077", "95.1", "94.6", "95.6"))
check("... lowest and highest coverage over rho; % of positive errors", (*lohi(100 * K.groupby("rho").covered.mean()), 100 * (K.error > 0).mean()), ("93.9", "96.4", "50"))
check("shortest mean pool delay of a reference", references(dispatching=True).delay.min(), "0.25")
print("\n%d of %d statements reproduced" % (sum(results), len(results)))
sys.exit(0 if all(results) else 1)
