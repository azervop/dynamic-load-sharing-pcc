"""Fig. assumptions: tests of (A1) and (A3) on quantities other than the delay, with exact and simulated solutions of the CTMC (a)-(c) and with
the occupancy recorders of OMNeT++ (d)-(h)."""
import pandas as pd

from style import COLOR, GREY, MARKER, POOL, plt, read, references, save

exact, variance, covariance, omnet = (read("assumptions", f + ".csv") for f in ("received_rate_exact", "variance_ctmc", "covariance_ctmc", "omnet"))
fig = plt.figure(figsize=(7.1, 4.6), layout="constrained")
rows = fig.add_gridspec(2, 1)
top, bottom = rows[0].subgridspec(1, 3), rows[1].subgridspec(1, 5)
ax = [fig.add_subplot(top[i]) for i in range(3)]
bx = [fig.add_subplot(bottom[i]) for i in range(5)]
for n, line in ((3, "-"), (4, "--")):
    X = exact[exact.n == n]
    misplaced = X.misplaced_packets.iloc[0]
    ax[0].plot(X.x, X.received_rate, line, color="#4d4d4b", marker="D", ms=3, label="exact, $|F|$ = %d" % n)
    ax[0].plot(X.x, X.received_rate_pcc, line, color=COLOR["pcc"], marker=MARKER["pcc"], ms=3, label="PCC, $|F|$ = %d ($\\Omega$ = %.1f%%)" % (n, misplaced))
ax[0].set_xlabel("occupancy $x$ of the VNF")
ax[0].set_ylabel("received rate $\\bar{r}_i(x)$")
ax[0].set_title("(a) (A1): JSQ, $\\rho$ = 0.7")
ax[0].legend(fontsize=5.5, loc="upper right")


def groups(X, column, axis):
    """Pools sorted by the error for chi_i = 0; those under JIQ to the right of a dotted line."""
    X = X.assign(jiq=X.policy == "JIQ").sort_values(["jiq", column]).reset_index(drop=True)
    split = (~X.jiq).sum() + 1
    axis.axvline(split, color="#4d4d4b", lw=.8, ls=":")
    axis.text(split + 2, .95, "JIQ", fontsize=6, transform=axis.get_xaxis_transform())
    return X.set_index(X.index + 3 * X.jiq)


V = groups(variance, "var_error_chi0", ax[1])
solved = V.reference == "exact"
ax[1].axhline(0, color=GREY, lw=.8)
ax[1].scatter(V.index, V.var_error_chi0, marker="v", s=7, color="#9a9a96", label="$\\chi_i$ = 0", zorder=3)
ax[1].scatter(V.index[solved], V.var_error[solved], marker="D", s=7, color=COLOR["pcc"], label="$\\chi_i$ by (A3), exact CTMC", zorder=3)
ax[1].scatter(V.index[~solved], V.var_error[~solved], marker="o", s=7, color=COLOR["pcc"], facecolors="none", label="$\\chi_i$ by (A3), simulated CTMC",
              zorder=3)
ax[1].set_ylim(-30, 112)
ax[1].set_xticks([])
ax[1].set_xlabel("pool (sorted by the error for $\\chi_i$ = 0)")
ax[1].set_ylabel("error of Var$(S)$ (%)")
ax[1].set_title("(b) (A3): variance")
ax[1].legend(fontsize=5.5, loc="upper left")
C = groups(covariance, "error_chi0", ax[2])
for column, marker, color, label in (("error_chi0", "v", "#9a9a96", "$\\chi_i$ = 0"), ("error_chi1", "^", "#4d4d4b", "$\\chi_i$ = 1"),
                                     ("error", "o", COLOR["pcc"], "$\\chi_i$ by (A3)")):
    ax[2].scatter(C.index, C[column], marker=marker, s=7, color=color, label="%s (median %.1f%%)" % (label, C[column].median()), zorder=3)
ax[2].set_ylim(-4, 138)
ax[2].set_xticks([])
ax[2].set_xlabel("pool (sorted by the error for $\\chi_i$ = 0)")
ax[2].set_ylabel("absolute error (%)")
ax[2].set_title("(c) (A3): covariance")
ax[2].legend(fontsize=5.5, loc="upper left")

G = omnet.merge(references(dispatching=True)[POOL], on=POOL)
equal = G[G.sfc.str.startswith("equal")]                    # with equal service rates, SED = JSQ and SED-PO2C = JSQ-PO2C: same runs
W = pd.concat([G] + [equal[equal.policy == p].assign(policy=q) for p, q in (("JSQ", "SED"), ("PO2C", "SED-PO2C"))])
size = {10: 0, 40: 1, 160: 2}


def spread(ax, X, column, color, line, label):
    g = X.groupby("n")[column]
    m = g.median()
    ax.errorbar([size[n] for n in m.index], m, [m - g.min(), g.max() - m], color=color, ls=line, marker="o", ms=3, lw=1, elinewidth=.7, label=label,
                markerfacecolor=color if line == "-" else "none")


for b, title, policies, colors in ((bx[0], "(d) JSQ, JSQ-PO2C", ("JSQ", "PO2C"), ("#9ec5f4", "#257de0", "#0f3d73")),
                                   (bx[1], "(e) SED, SED-PO2C", ("SED", "SED-PO2C"), ("#e8bdd3", "#CC79A7", "#8a3b66")),
                                   (bx[2], "(f) JIQ", ("JIQ",), ("#d1b7a5", "#ae8061", "#8C4A1D"))):
    for policy, line in zip(policies, ("-", "--")):
        for rho, color in zip((.9, .95, .99), colors):
            spread(b, W[(W.policy == policy) & (W.rho == rho)], "misplaced_packets", color, line,
                   "%s, $\\rho$ = %g" % ("JSQ-PO2C" if policy == "PO2C" else policy, rho))
    b.set_ylim(-0.5, 21)
    b.set_title(title)
bx[0].set_ylabel("misplaced packets $\\Omega$ (%)")
for b, title, X in ((bx[3], "(g) variance, JIQ", G[G.policy == "JIQ"]), (bx[4], "(h) variance, others", G[G.policy != "JIQ"])):
    b.axhline(0, color=GREY, lw=.8)
    spread(b, X, "var_error_chi0", "#9a9a96", "-", "$\\chi_i$ = 0 (%.1f%%)" % X.var_error_chi0.abs().median())
    spread(b, X, "var_error", COLOR["pcc"], "-", "$\\chi_i$ by (A3) (%.1f%%)" % X.var_error.abs().median())
    b.set_ylim(-32, 92)
    b.set_title(title)
bx[3].set_ylabel("error of Var$(S)$ (%)")
for b in bx:
    b.set_xticks([0, 1, 2], ["10", "40", "160"])
    b.set_xlabel("pool size $|F|$")
    b.legend(fontsize=4.5, loc="upper right")
save(fig, "assumptions")
