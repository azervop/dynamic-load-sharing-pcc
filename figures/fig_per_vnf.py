"""Fig. per_vnf: signed error in the mean delay of every VNF against the share of delegated packets among its arrivals, rho >= 0.9."""
import numpy as np

from style import COLOR, COLUMN, GREY, MARKER, NAME, is_dispatching, plt, quartile, save
from vnfs import vnf_table

V = vnf_table()
V = V[~is_dispatching(V.sfc) & (V.n >= 10) & (V.occupancy > 1e-3) & (V.arrivals > 0) & (V.rho >= .9)].copy()
V["share"] = (V.delegated_in / V.arrivals).clip(0, 1)
V["bin"] = np.minimum((V.share * 10).astype(int), 9)
client, receivers = V[V.load > 0], V[V.load == 0]
fig, ax = plt.subplots(figsize=(COLUMN, 2.6))
for m, shift in (("pcc", -0.012), ("fp", 0.012)):
    e = "e_" + m
    g = client.groupby("bin").agg(x=("share", "median"), mid=(e, "median"), lo=(e, quartile(.25)), hi=(e, quartile(.75)), vnfs=("share", "size"))
    g = g[g.vnfs >= 30]
    ax.fill_between(g.x, g.lo, g.hi, color=COLOR[m], alpha=.2, lw=0)
    ax.plot(g.x, g.mid, color=COLOR[m], marker=MARKER[m], ms=3, label=NAME[m])
    lo, mid, hi = receivers[e].quantile([.25, .5, .75])
    ax.errorbar([1.06 + shift], [mid], yerr=[[mid - lo], [hi - mid]], color=COLOR[m], marker=MARKER[m], ms=4, mfc="white", elinewidth=.9, capsize=0)
ax.axvline(1.015, color=GREY, lw=.5, ls=":")
ax.text(1.06, 0.03, "no client\ntraffic", transform=ax.get_xaxis_transform(), ha="center", va="bottom", fontsize=5.5, color=GREY)
ax.axhline(0, color=GREY, lw=.8)
ax.set_xlim(-0.02, 1.11)
ax.set_ylim(-45, 6)
ax.set_xticks([0, .2, .4, .6, .8, 1], ["0", "0.2", "0.4", "0.6", "0.8", "1"])
ax.set_xlabel("delegated share of the arrivals at the VNF")
ax.set_ylabel("signed error in $E[T_i]$ (%)")
ax.set_title(r"$\rho\geq0.9$, %d VNFs; median, IQR" % len(V), fontsize=7)
ax.legend(loc="lower left", fontsize=6.5)
fig.tight_layout()
save(fig, "per_vnf")
