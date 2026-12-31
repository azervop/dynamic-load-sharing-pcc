"""Fig. fp_spare: signed error against the spare capacity |F|(1 - rho) over all policies (a), and against 1/|F| for PO2C (b)-(d)."""
import numpy as np

from style import COLOR, GREY, MARKER, NAME, plt, quartile, references, save

R = references()
R["spare"] = R.n * (1 - R.rho)
R["bin"] = np.digitize(R.spare, np.logspace(np.log10(R.spare.min()), np.log10(R.spare.max()), 16))
fig = plt.figure(figsize=(7.1, 4.6))
grid = fig.add_gridspec(2, 3, height_ratios=(1.15, 1))
ax = fig.add_subplot(grid[0, :])
for m in ("fp", "pcc"):
    e = "e_" + m
    ax.scatter(R.spare, R[e], s=2, color=COLOR[m], alpha=.12, lw=0, rasterized=True)
    G = R.groupby("bin").agg(x=("spare", "median"), mid=(e, "median"), lo=(e, quartile(.25)), hi=(e, quartile(.75)), pools=(e, "size"))
    G = G[G.pools >= 20]
    ax.fill_between(G.x, G.lo, G.hi, color=COLOR[m], alpha=.25, lw=0)
    ax.plot(G.x, G.mid, color=COLOR[m], marker=MARKER[m], ms=3, label=NAME[m])
ax.axhline(0, color=GREY, lw=.8)
ax.set_xscale("log")
ax.set_ylim(-80, 20)
ax.set_xlabel(r"spare capacity $|F|(1-\rho)$")
ax.set_ylabel("signed pool error (%)")
ax.set_title("(a) every location policy (%d pools)" % len(R), loc="left")
handles, labels = ax.get_legend_handles_labels()
ax.legend(handles[::-1], labels[::-1], loc="lower right", title="median, IQR", title_fontsize=7)

P = R[(R.policy == "PO2C") & (R.n >= 5)]
first = None
for j, r in enumerate((0.9, 0.95, 0.975)):
    ax = fig.add_subplot(grid[1, j], sharey=first)
    first = first or ax
    X = P[P.rho == r]
    for m, shift in (("pcc", -0.002), ("fp", 0.002)):
        g = X.groupby("n")["e_" + m]
        mid = g.median()
        ax.errorbar(1 / mid.index.values + shift, mid.values, yerr=[mid.values - g.quantile(.25).values, g.quantile(.75).values - mid.values], color=COLOR[m],
                    marker=MARKER[m], ms=3, lw=1.2, elinewidth=.8)
    ax.axhline(0, color=GREY, lw=.8)
    ax.set_xlim(0, 0.21)
    ax.set_xlabel(r"$1/|F|$")
    ax.set_title(r"(%s) PO2C, $\rho$ = %g (%d pools)" % ("bcd"[j], r, len(X)), loc="left")
    if j == 0:
        ax.set_ylabel("signed pool error (%)")
    else:
        plt.setp(ax.get_yticklabels(), visible=False)
first.set_ylim(-55, 10)
fig.tight_layout()
save(fig, "fp_spare")
