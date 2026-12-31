"""Fig. runtime: run time per pool against its size (stored measurements on one thread of the server, see data/README.md)."""
from style import COLOR, MARKER, plt, read, save

T = read("timings", "pools.csv")
fig, axes = plt.subplots(1, 3, figsize=(7.1, 2.6), sharey=True)
for ax, r in zip(axes, (0.5, 0.9, 0.99)):
    G = T[T.rho.round(4) == r].groupby("n")
    omnet, one = G.omnet_seconds.median(), G.idealsim_seconds.median()     # idealsim: time for a half-width of 1%
    five = one / 25
    ax.plot(omnet.index, omnet.values, color="#9a9a96", marker="v", ms=3, lw=1.2, label="OMNeT++")
    ax.fill_between(one.index, five.values, one.values, color="#4d4d4b", alpha=.13, lw=0)
    ax.plot(one.index, one.values, color="#4d4d4b", marker="D", ms=3, lw=1.2, label=r"idealsim, $\pm$1%")
    ax.plot(five.index, five.values, color="#4d4d4b", marker="D", ms=3, lw=1.0, ls="--", mfc="white", label=r"idealsim, $\pm$5%")
    rmf = G.rmf_seconds.median().dropna()
    ax.plot(rmf.index, rmf.values, color=COLOR["rmf"], marker=MARKER["rmf"], ms=3, lw=1.2, label="RMF")
    for name, m in (("FP", "fp"), ("PCC", "pcc")):
        mid = G[m + "_seconds"].median()
        ax.plot(mid.index, mid.values, color=COLOR[m], marker=MARKER[m], ms=3, lw=1.4, label=name)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_title(r"$\rho$ = %g" % r)
    ax.set_xlabel(r"VNFs per pool $|F|$")
axes[0].set_ylabel("seconds per pool, median")
handles, labels = axes[0].get_legend_handles_labels()
order = [5, 4, 3, 1, 2, 0]
fig.legend([handles[i] for i in order], [labels[i] for i in order], loc="upper center", ncol=6, bbox_to_anchor=(0.5, 1.07), fontsize=6)
fig.tight_layout()
save(fig, "runtime")
