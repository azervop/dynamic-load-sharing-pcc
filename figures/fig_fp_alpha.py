"""Fig. fp_alpha: the factor 1 / (1 - alpha) of Algorithm 1, alpha being its asymptotic convergence rate."""
import numpy as np

from style import COLUMN, GREY, POLICIES, is_dispatching, plt, read, save

COLORS = dict(zip(("JSQ", "PO2C", "SED", "JIQ", "SED-PO2C"), ("#257de0", "#f47230", "#00b894", "#8b5cf6", "#4d4d4b")))
MARKERS = {"JSQ": "o", "PO2C": "s", "SED": "^", "JIQ": "D", "SED-PO2C": "v"}
A = read("estimates", "convergence.csv.gz")
A = A[~is_dispatching(A.sfc)]
fig, ax = plt.subplots(figsize=(COLUMN, 2.6))
for p in POLICIES:
    X = A[A.policy == p]
    g = (1 / (1 - X.alpha)).groupby(X.rho)
    mid, top = g.median(), g.max()
    ax.fill_between(mid.index, g.quantile(.25), g.quantile(.75), color=COLORS[p], alpha=.15, lw=0)
    ax.plot(mid.index, mid.values, color=COLORS[p], marker=MARKERS[p], ms=3, lw=1.2, label=p)
    ax.plot(top.index, top.values, MARKERS[p], color=COLORS[p], ms=2.5, alpha=.45, mfc="none")
r = np.linspace(.5, .99, 100)
ax.plot(r, 1 / (1 - r), ":", color=GREY, lw=1, label=r"$1/(1-\rho)$")
ax.set_yscale("log")
ax.set_xlabel(r"utilization $\rho$")
ax.set_ylabel(r"$1/(1-\alpha)$")
ax.legend(loc="upper left", fontsize=6, ncol=2)
fig.tight_layout()
save(fig, "fp_alpha")
