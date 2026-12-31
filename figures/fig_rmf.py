"""Fig. rmf: accuracy and coverage of the refined mean field against PCC and FP, on the pools with at most 20 VNFs (JSQ and PO2C)."""
import numpy as np

from style import COLOR, COLUMN, error_axis, plt, references, save

REJECTED = "#c2379a"
R = references()
R = R[(R.n <= 20) & R.policy.isin(["JSQ", "PO2C"])]
loads = sorted(R.rho.unique())
x = np.arange(len(loads))
G = [R[R.rho == r] for r in loads]
fig, (a, b) = plt.subplots(2, 1, figsize=(COLUMN, 3.9), sharex=True, gridspec_kw=dict(height_ratios=[2.3, 1]))
for column, label, color, marker in (("e_fp", "FP", COLOR["fp"], "s"), ("e_rmf_rejected", "RMF, rejected", REJECTED, "v"),
                                     ("e_rmf", "RMF, valid", COLOR["rmf"], "^"), ("e_pcc", "PCC", COLOR["pcc"], "o")):
    E = [g[column].dropna().values for g in G]
    many = [i for i, e in enumerate(E) if len(e) >= 5]
    lo, mid, hi = np.array([np.percentile(E[i], [5, 50, 95]) for i in many]).T
    a.errorbar(x[many], mid, yerr=[mid - lo, hi - mid], color=color, ls="", elinewidth=.9, capsize=2.5, capthick=.9, zorder=2)
    a.plot(x[many], mid, color=color, marker=marker, ms=3.8, lw=1.3, label=label, zorder=3)
error_axis(a)
a.set_ylabel("signed error (%)")
handles, labels = a.get_legend_handles_labels()
order = [3, 0, 2, 1]
fig.legend([handles[i] for i in order], [labels[i] for i in order], loc="upper center", ncol=2, bbox_to_anchor=(.54, 1.05), fontsize=6.5, columnspacing=1.2)
valid = np.array([g.e_rmf.notna().mean() for g in G]) * 100
rejected = np.array([g.e_rmf_rejected.notna().mean() for g in G]) * 100
bars = dict(width=.72, edgecolor="white", linewidth=.8)
b.bar(x, valid, color=COLOR["rmf"], label="valid", **bars)
b.bar(x, rejected, bottom=valid, color=REJECTED, label="rejected", **bars)
b.bar(x, 100 - valid - rejected, bottom=valid + rejected, color="#c9c9c5", label="none", **bars)
b.set_ylim(0, 100)
b.set_yticks([0, 50, 100])
b.set_ylabel("pools (%)")
b.grid(axis="x", visible=False)
b.set_axisbelow(True)
b.set_xticks(x, ["%g\n%d" % (r, len(g)) for r, g in zip(loads, G)])
b.set_xlabel(r"utilization $\rho$ (second row: pools)")
b.legend(loc="lower left", bbox_to_anchor=(0, 1.0), ncol=3, fontsize=6.5, borderaxespad=.1, handlelength=1.2, columnspacing=1)
a.set_xlim(-.5, len(loads) - .5)
fig.align_ylabels()
fig.tight_layout(h_pad=1.4)
save(fig, "rmf")
