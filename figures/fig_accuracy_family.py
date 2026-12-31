"""Fig. accuracy_family: signed error in the mean pool delay by location policy and utilization, PCC and FP."""
import matplotlib.transforms as mtr
import numpy as np

from style import COLOR, GREY, MARKER, NAME, error_axis, plt, references, save


def draw_errors(ax, groups, method):
    """groups: list of (x, errors). Median and whiskers from the 5th to the 95th percentile; single points for fewer than 5 pools."""
    many = [(x, np.percentile(e, [5, 50, 95])) for x, e in groups if len(e) >= 5]
    if many:
        x = np.array([m[0] for m in many])
        lo, mid, hi = np.array([m[1] for m in many]).T
        ax.errorbar(x, mid, yerr=[mid - lo, hi - mid], color=COLOR[method], ls="", elinewidth=.9, capsize=2, capthick=.9, zorder=2)
        ax.plot(x, mid, color=COLOR[method], marker=MARKER[method], ms=3.5, lw=1.3, label=NAME[method], zorder=3)
    for x, e in groups:
        if 0 < len(e) < 5:
            ax.plot([x] * len(e), e, color=COLOR[method], marker=MARKER[method], ms=2.5, ls="", zorder=3)


R = references()
loads = sorted(R.rho.unique())
panels = [(0, 0, True, ["JSQ", "SED"], "JSQ = SED"), (0, 2, True, ["PO2C"], "PO2C = SED-PO2C"), (0, 4, True, ["JIQ"], "JIQ")] + [
    (1, j, False, [p], p) for j, p in enumerate(["JSQ", "SED", "PO2C", "SED-PO2C", "JIQ"])]
fig = plt.figure(figsize=(7.1, 4.3))
grid = fig.add_gridspec(2, 5)
for i, j, equal, policies, title in panels:
    ax = fig.add_subplot(grid[i, j])
    X = R[R.policy.isin(policies) & (R.equal_rates == equal)]
    for m in ("fp", "pcc"):
        draw_errors(ax, [(k, X[X.rho == r]["e_" + m].values) for k, r in enumerate(loads)], m)
    error_axis(ax)
    ax.set_xlim(-.5, len(loads) - .5)
    ax.set_xticks(range(len(loads)), [("%g" % r).lstrip("0") for r in loads], rotation=90)
    ax.set_title(title, pad=17)
    if j == 0:
        ax.set_ylabel("%s service rates\nsigned error (%%)" % ("equal" if equal else "unequal"))
    else:
        ax.set_yticklabels([])
    if i:
        ax.set_xlabel(r"utilization $\rho$")
    above = mtr.blended_transform_factory(ax.transData, ax.transAxes)
    for k, r in enumerate(loads):
        ax.text(k, 1.03, "%d" % (X.rho == r).sum(), transform=above, ha="center", va="bottom", fontsize=5, color=GREY, rotation=90)
    if (i, j) == (0, 0):
        handles, labels = ax.get_legend_handles_labels()
ax = fig.add_subplot(grid[0, 1])
ax.axis("off")
ax.legend(handles[::-1], labels[::-1], loc="center", bbox_to_anchor=(.5, .5))
ax = fig.add_subplot(grid[0, 3])
ax.axis("off")
ax.text(.5, .5, "line: median\nwhiskers: 5th\u201395th percentile\nnumbers above panels:\npools per utilization", transform=ax.transAxes, ha="center",
        va="center", fontsize=6, color=GREY)
fig.tight_layout()
save(fig, "accuracy_family")
