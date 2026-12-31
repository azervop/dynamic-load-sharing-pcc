"""Fig. percentiles: signed error in the percentiles of the pool delay at rho >= 0.95, PCC and FP. Measured and estimated percentiles are read
from histograms with the same bins."""
import matplotlib
import numpy as np

from style import COLOR, COLUMN, DATA, NAME, POOL, plt, read, references, save  # noqa: F401

R = references()
R = R[R.rho >= .95]
fig, ax = plt.subplots(figsize=(COLUMN, 2.6))
for m, shift in (("pcc", -.19), ("fp", .19)):
    errors = [100 * (R["%s_%s" % (m, p)] / R[p] - 1).values for p in ("p50", "p90", "p95", "p99", "p99.9")]
    c = COLOR[m]
    ax.boxplot(errors, positions=np.arange(5) + shift, widths=.32, whis=(5, 95), showfliers=False, patch_artist=True, manage_ticks=False,
               boxprops=dict(facecolor=matplotlib.colors.to_rgba(c, .35), edgecolor=c, lw=.9), medianprops=dict(color=c, lw=1.6),
               whiskerprops=dict(color=c, lw=.9), capprops=dict(color=c, lw=.9))
ax.set_xticks(range(5), ["50th", "90th", "95th", "99th", "99.9th"])
ax.set_xlim(-.6, 4.6)
ax.grid(axis="x", visible=False)
ax.axhline(0, color="#9a9a96", lw=.8, zorder=1)
ax.set_xlabel("percentile of the pool delay")
ax.set_ylabel("signed error (%)")
ax.legend(handles=[matplotlib.patches.Patch(facecolor=matplotlib.colors.to_rgba(COLOR[m], .35), edgecolor=COLOR[m], label=NAME[m]) for m in ("pcc", "fp")],
          loc="lower center", bbox_to_anchor=(.5, 1.0), ncol=2)
fig.tight_layout()
save(fig, "percentiles")
