"""Fig. dispatch: dispatching designs (k = 0, theta = 0) against a published method that applies to each."""
import matplotlib.transforms as mtr
import numpy as np

from style import COLOR, GREY, MARKER, NAME, POOL, error_axis, plt, read, references, save

R = references(dispatching=True)
fig, axes = plt.subplots(2, 2, figsize=(7.1, 5.4), sharey=True)
for j, (file, name, title) in enumerate((("lin_raghavendra_1992.csv", "Lin and Raghavendra (1992)", "equal rates, JSQ"),
                                         ("abdul_jaleel_2024.csv", "Abdul Jaleel et al. (2024)", "unequal rates, PO2C"))):
    X = R.merge(read("baselines", file)[POOL + ["delay"]].rename(columns={"delay": "published_delay"}), on=POOL)
    X["e_published"] = 100 * (X.published_delay / X.delay - 1)
    Y = X[X.rho == .95]
    top, bottom = axes[:, j]
    parts = ((top, X, "rho", r"utilization $\rho$", "(%s) %s (%d pools)" % ("ab"[j], title, len(X))),
             (bottom, Y, "n", r"pool size $|F|$", r"(%s) %s, $\rho$ = 0.95" % ("cd"[j], title)))
    for m, label, color, marker, shift in (("pcc", NAME["pcc"], COLOR["pcc"], MARKER["pcc"], 0), ("fp", NAME["fp"], COLOR["fp"], MARKER["fp"], .16),
                                           ("published", name, "#a8326e", "D", -.16)):
        for ax, Z, column, _, _ in parts:
            g = Z.groupby(column)["e_" + m]
            mid = g.median()
            ax.errorbar(np.arange(len(mid)) + shift, mid, yerr=[mid - g.min(), g.max() - mid], color=color, marker=marker, ms=3.5, lw=1.3, elinewidth=.8,
                        label=label)
    for ax, Z, column, xlabel, text in parts:
        size = Z.groupby(column).size()
        ax.set_xticks(range(len(size)), [("%g" % v).lstrip("0") for v in size.index])
        ax.set_xlabel(xlabel)
        ax.set_title(text, loc="left", pad=13)
        error_axis(ax)
        above = mtr.blended_transform_factory(ax.transData, ax.transAxes)
        for k, v in enumerate(size):
            ax.text(k, 1.02, "%d" % v, transform=above, ha="center", va="bottom", fontsize=6, color=GREY)
    bottom.legend(loc="upper center", bbox_to_anchor=(.5, -.2), ncol=3, fontsize=6.5, columnspacing=1, handletextpad=.4)
for ax in axes[:, 0]:
    ax.set_ylabel("signed error (%)")
fig.tight_layout()
save(fig, "dispatch")
