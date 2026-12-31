"""Tables designs, stability, overall and misses of the paper: the rows, as LaTeX, in figures/out/tab_<name>.tex."""
import os

import numpy as np
import pandas as pd

from style import CELL, OUT, POLICIES, POOL, pool_table, read, references
from vnfs import vnf_table

LATEX = {"JSQ": "JSQ", "PO2C": r"JSQ-\podc[2]", "SED": "SED", "SED-PO2C": r"SED-\podc[2]", "JIQ": "JIQ"}         # \podc[2]: PO2C
DESIGNS = [  # name in the data, name in the paper, parameters of the VNFs
    ("equal_2", r"identical, $\theta_i = 2$", r"$\mu_i = 1$, $\varrho_i = 1$, $k_i = 0.5$"),
    ("equal_3", r"identical, $\theta_i = 3$", r"as above"),
    ("equal_5", r"identical, $\theta_i = 5$", r"as above"),
    ("equal_10", r"identical, $\theta_i = 10$", r"as above"),
    ("skew", "skewed input", r"$\mu_i = 1$; about $10\%$ of the VNFs receive half the client traffic; $k_i = 0.5$, $\theta_i = 5$"),
    ("dispatch_equal", "dispatching, equal rates", r"$\mu_i = 1$, $\varrho_i \in [0.5, 1.5]$, $k_i = 0$, $\theta_i = 0$"),
    ("spread_mild", "mild spread", r"$\mu_i, \varrho_i \in [0.8, 1.25]$, $k_i \in \{0.3, 0.5, 0.7\}$, $\theta_i \in \{2, 3, 5, 10\}$"),
    ("mixed", "mixed", r"$\mu_i \in [0.5, 2]$, $\varrho_i \in [0.5, 1.5]$, $k_i$ and $\theta_i$ as for mild spread"),
    ("wide", "wide", r"$\mu_i \in [0.25, 4]$, $\varrho_i \in [0.3, 2]$, $k_i \in \{0.2, 0.4, 0.6, 0.8\}$, $\theta_i \in \{2, 3, 5, 10\}$"),
    ("classes", "classes", r"$\mu_i \in \{1, 2, 4\}$ for $50\%$, $30\%$, $20\%$ of the VNFs, $\varrho_i = 1$, $k_i$ and $\theta_i$ as for mild spread"),
    ("antislow", "slow VNFs loaded", r"$\mu_i \in [0.5, 2]$, $\varrho_i = 1/\mu_i$, $k_i = 0.5$, $\theta_i$ as for mild spread"),
    ("receivers", "receivers", r"as mixed; a quarter of the VNFs receive no client traffic"),
    ("hot_frac", "hot VNFs", r"as mixed; about $5\%$ of the VNFs with $\varrho_i \in [1.5, 2]$ and $k_i\gamma_i$ up to $0.97\mu_i$"),
    ("offload", "offloading", r"as mixed, with $k_i = 0$, $\theta_i = 5$"),
    ("dispatch_mixed", "dispatching", r"as mixed, with $k_i = 0$, $\theta_i = 0$"),
    ("random", "random pools", r"$10$ SFCs drawn per $|F|$, each fixed over the replications of its cells: $\mu_i \in [0.25, 4]$, $k_i$ and $\theta_i$ as for wide, up to $30\%$ receivers, hot "
                               r"VNFs in half of the pools"),
]
CASES = {  # causes of the largest errors of the PCC (Table misses)
    "no idle": r"JIQ: the PCC underestimates how often no candidate is idle, so VNFs near saturation receive too few delegated packets while busy (A1)",
    "few candidates": r"JIQ with $|F| \leq 5$: the received rates of the PCC rise too much with the occupancy, which the bounded score "
                      r"does not counter (A1)",
    "dependent idleness": r"JSQ near saturation: idle VNFs reappear more slowly than under the PCC, since delegated packets turn VNFs with one "
                          r"packet into VNFs with two (A1)",
    "small pool": r"small pools: overestimate of order $1/|F|$",
    "saturated cluster": r"near a saturated cluster: the occupancies of its VNFs rise and fall together (A1)",
    "threshold": r"the fastest VNF has a high threshold ($\theta_i = 10$); with $\theta_i = 2$, the pool is overestimated by $2\%$ at $\rho = 0.975$"}


def span(x, fmt="%g"):
    lo, hi = fmt % x.min(), fmt % x.max()
    return lo if lo == hi else "%s--%s" % (lo, hi)


def write(name, lines):
    os.makedirs(OUT, exist_ok=True)
    with open(os.path.join(OUT, "tab_%s.tex" % name), "w") as f:
        f.write("\n".join(lines) + "\n")


def designs():
    P = pool_table(dispatching=True)
    V = read("networks", "vnfs.csv.gz")
    V["client"] = V.load * V.mu
    g = V.groupby(["sfc", "stage"])
    P = P.merge(pd.DataFrame(dict(spread=g.mu.max() / g.mu.min(), concentration=g.client.max() / g.client.sum())).reset_index(), on=["sfc", "stage"])
    parts = P.sfc.str.extract(r"^(?P<design>.+)_(?P<structure>[ECX])(?P<handoff>wrandom|random|lone)_n\d+_K(?P<stages>\d)(?:_r\d+)?$")
    P = P.join(parts)
    lines = []
    for design, label, parameters in DESIGNS:
        X = P[P.design == design]
        handoffs = [c for c, h in (("W", "wrandom"), ("U", "random"), ("L", "lone")) if (X.handoff == h).any()]
        lines.append(r"%s & %s & %s & %s & %s & %s & %.1f & %.2f & %s & %d & %d \\" % (
            label, parameters, span(X.n, "%d"), ", ".join(sorted(X.stages.unique())), ", ".join(sorted(X.structure.unique())), ", ".join(handoffs),
            X.spread.median(), X.concentration.median(), span(X.rho), X.policy.nunique(), (X.status == "reference").sum()))
    write("designs", lines)


def stability_cells():
    """One row per cell: whether Algorithm 1 finds a fixed point on all its pools, whether a pool has a saturated cluster, and the outcome of the
    simulations (stable, growing, short test: a pool grew in a short test, so the cell was not simulated further, other: not simulated in full, since a pool
    grew in a simulation of the CTMC or in one run, or left out)."""
    P = pool_table()
    cluster = lambda s: "yes" if (s == "yes").any() else "no" if (s == "no").any() else "n/a"
    G = P.groupby(CELL).agg(fixed_point=("fp_status", lambda s: (s == "ok").all()), cluster=("saturated_cluster", cluster), status=("status", "first")).reset_index()
    G["outcome"] = G.status.map({"reference": "stable", "imprecise": "stable"}).fillna(G.status.replace({"borderline": "left out", "left out (CTMC)": "left out", "few runs": "other"}))
    T = read("references", "stability_tests.csv")
    T = T[T.policy.isin(POLICIES)]
    # cells that were not simulated in full
    other = T.assign(fixed_point=T.status == "ok", cluster=T.saturated_cluster,
                     outcome=T.outcome.map({"growing (short test)": "short test", "growing (CTMC)": "other", "growing (one run)": "other"}).fillna("left out"))
    return pd.concat([G, other])[CELL + ["fixed_point", "cluster", "outcome"]]


def stability():
    G = stability_cells()
    outcomes = ["stable", "growing", "short test", "other", "left out"]
    count = lambda X: " & ".join(str((X.outcome == o).sum()) for o in outcomes) + " & %d" % len(X)
    lines = []
    for cluster, found in (("no", True), ("yes", True), ("yes", False), ("n/a", True), ("n/a", False)):
        X = G[(G.cluster == cluster) & (G.fixed_point == found)]
        lines.append(r"%s & %s & %s \\" % (cluster if found else "", "exists" if found else "none", count(X)))
    write("stability", lines + [r"total & & %s \\" % count(G)])


def overall():
    R = references()
    everything = pool_table().groupby(CELL).status.apply(lambda s: (s == "reference").all())
    complete = everything[everything].reset_index()[CELL]
    E = read("references", "sfcs.csv.gz")
    E = E[E.mechanism.isna()].merge(complete, on=CELL)
    V = vnf_table()
    V = V[np.isfinite(V.delay_ci) & (V.delay > 0)].merge(R[POOL + ["equal_rates"]], on=POOL)
    lines = []
    for lowest, title in ((0, r"all utilizations"), (.95, r"$\rho \geq 0.95$")):
        lines.append(r"\multicolumn{18}{@{}l}{\textit{%s}} \\" % title)
        for m, name in (("pcc", "PCC"), ("fp", "FP")):
            for i, p in enumerate(POLICIES):
                fields = []
                for equal in (True, False):
                    same = next(g for g in (["JSQ", "SED"], ["PO2C", "SED-PO2C"], ["JIQ"]) if p in g) if equal else [p]     # with equal rates, SED is JSQ and SED-PO2C is JSQ-PO2C
                    pick = lambda T: T[T.policy.isin(same) & (T.equal_rates == equal) & (T.rho >= lowest)]
                    X = pick(R)
                    if len(X) == 0:
                        fields += ["0"] + ["--"] * 7
                        continue
                    Z = X.groupby(CELL).agg(estimate=(m + "_delay", "sum"), pools=("stage", "size")).reset_index().merge(E, on=CELL)
                    Z = Z[Z.pools == Z.stages]
                    show = lambda x, q: "--" if pd.isna(x) else "%.1f" % x
                    sfc = 100 * (Z.estimate / Z.delay - 1).abs()
                    pool, vnf = X["e_" + m].abs(), pick(V)["e_" + m].abs()
                    few = len(X) < 20
                    fields += ["%d" % len(X), "$%+.1f$" % X["e_" + m].median(), show(pool.median(), 0), "--" if few else show(pool.quantile(.95), 0),
                               show(vnf.median(), 0), show(vnf.quantile(.95), 0), show(sfc.median(), 0), "--" if few else show(sfc.quantile(.95), 0)]
                lines.append(r"%s & %s & %s \\" % (name if i == 0 else "", LATEX[p], " & ".join(fields)))
    write("overall", lines)


def names(X):
    """The location policies of the pools X; the two with d = 2 share one name if both occur."""
    text = ", ".join(LATEX[p] for p in POLICIES if (X.policy == p).any())
    return text.replace(r"JSQ-\podc[2], SED-\podc[2]", r"JSQ-/SED-\podc[2]")


def misses():
    """Pools on which the absolute error of the PCC exceeds 5% plus the relative half-width of the measured delay, by cause."""
    R = references()
    M = R[(R.pcc_delay - R.delay).abs() > .05 * R.delay + R.delay_ci].copy()
    under, two = M.e_pcc < 0, M.policy.isin(["PO2C", "SED-PO2C"])
    M["case"] = np.select(
        [(M.policy == "JIQ") & under, (M.policy == "JIQ") & (M.n <= 5) & ~under, (M.policy == "JSQ") & under & (M.n == 3),
         (M.policy == "JSQ") & under, two & under, two & ~under & (M.n <= 8)],
        ["no idle", "few candidates", "threshold", "dependent idleness", "saturated cluster", "small pool"], "")
    if (M.case == "").any():
        raise ValueError("errors without a known cause:\n%s" % M[M.case == ""][POOL + ["n", "e_pcc"]])
    lines = []
    # by number of pools; ties in the order of the paper
    ties = ["dependent idleness", "small pool", "saturated cluster", "no idle", "few candidates", "threshold"]
    order = sorted(M.case.unique(), key=lambda c: (-(M.case == c).sum(), ties.index(c)))
    for letter, case in zip("ABCDEFGHIJ", order):
        X = M[M.case == case]
        error = "$%+.1f$" % X.e_pcc.min() + ("" if len(X) == 1 else " to $%+.1f$" % X.e_pcc.max())
        lines.append(r"%s & %d & %d & %s & %s & %s & %s \\" % (letter, len(X), len(X.drop_duplicates(CELL)), names(X),
                                                            span(X.n, "%d"), span(X.rho), error))
        lines.append(r"\multicolumn{7}{@{}p{\tblwidth}@{}}{\hangindent=1em\hspace*{1em}%s} \\[2pt]" % CASES[case])
    write("misses", lines)


if __name__ == "__main__":
    designs()
    stability()
    overall()
    misses()
