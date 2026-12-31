"""Fig. outside: pools outside the model. Polling: the prediction is the estimate without polling plus the round trip times the delegated share
of the same estimate; the same for JIQ with a registry of the idle VNFs (annA). Push, JIQ with a list at every VNF (annB) and service times that are not
exponential: the prediction is the estimate of the model."""
import numpy as np
import pandas as pd

from style import CELL, COLOR, GREY, MARKER, NAME, POOL, plt, pool_table, read, save

LINE = {0.8: ":", 0.9: "--", 0.95: "-"}
P = read("references", "pools.csv.gz")
E = read("estimates", "pools.csv.gz")[POOL + ["pcc_delay", "fp_delay"]].merge(read("estimates", "delegated_shares.csv.gz"), on=POOL, how="left")
model = pool_table()
usable = model.groupby(CELL).status.apply(lambda s: (s == "reference").all())
usable = usable[usable].reset_index()[CELL]                            # the same cell is a reference without the mechanism
X = P[P.mechanism.notna()].merge(E, on=POOL)
kind = X.mechanism.str.extract(r"^(poll_r|push_T|annA_r|annB_r|scv)([0-9.]+)$")
X["kind"], X["x"] = kind[0], kind[1].astype(float)
X = X[X.status == "reference"].merge(usable, on=CELL)                  # stable runs, and the same cell is a reference without the mechanism
X["equal"] = X.sfc.str.startswith("equal_5_")
V = X[(X.kind == "scv") & ~X.equal].assign(x=lambda d: d.x / 100)
exponential = P[P.mechanism.isna()].merge(V[POOL].drop_duplicates(), on=POOL).merge(E, on=POOL).assign(x=1.0, kind="scv")
V = pd.concat([V, exponential])
for T in (X, V):
    for m in ("pcc", "fp"):
        wait = np.where(T.kind.isin(["poll_r", "annA_r"]), T.x * T[m + "_delegated_share"], 0.0)
        T["e_" + m] = 100 * ((T[m + "_delay"] + wait) / T.delay - 1)
    assert T.e_pcc.notna().all() and T.e_fp.notna().all()
ALL = (0.8, 0.9, 0.95)
PANELS = ((X[(X.kind == "poll_r") & (X.policy == "PO2C") & ~X.equal], ALL, "polling, JSQ-PO2C", r"round trip $T_r$ (s)"),
          (X[(X.kind == "annA_r") & X.equal], ALL, "registry, JIQ, equal rates", r"round trip $T_r$ (s)"),
          (X[(X.kind == "push_T") & (X.policy == "JSQ")], ALL, "push, JSQ", r"broadcast period $T_b$ (s)"),
          (V, ALL[1:], "service times, all policies", "service-time SCV"))
fig, axes = plt.subplots(1, 4, figsize=(7.1, 2.5))
for ax, (T, loads, title, label) in zip(axes, PANELS):
    for m in ("pcc", "fp"):
        for r in loads:
            mid = T[T.rho == r].groupby("x")["e_" + m].median()
            ax.plot(mid.index, mid.values, LINE[r], color=COLOR[m], marker=MARKER[m], ms=3, label=r"%s, $\rho$ = %g" % (NAME[m], r))
    ax.axhline(0, color=GREY, lw=.8)
    ax.set_xscale("log")
    ax.set_xlabel(label)
    ax.set_title(title, fontsize=7)
axes[0].set_ylabel("median signed error (%)")
axes[3].set_xticks([0.25, 0.5, 1, 2, 4], ["0.25", "0.5", "1", "2", "4"])
axes[3].minorticks_off()
fig.legend(*axes[0].get_legend_handles_labels(), loc="upper center", ncol=6, fontsize=6, handlelength=3)
fig.tight_layout(rect=(0, 0, 1, .92))
save(fig, "outside")
