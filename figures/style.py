"""Common style of the figures, and the table of pools on which most figures and tables are based."""
import os
import sys

import matplotlib
import numpy as np
import pandas as pd
from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA, OUT = os.path.join(ROOT, "data"), os.path.join(ROOT, "figures", "out")
sys.path[:0] = [ROOT, os.path.join(ROOT, "pipeline")]

COLOR = {"pcc": "#257de0", "fp": "#f47230", "rmf": "#00b894"}
MARKER = {"pcc": "o", "fp": "s", "rmf": "^"}
NAME = {"pcc": "PCC", "fp": "FP", "rmf": "RMF"}
POLICIES = ["JSQ", "PO2C", "SED", "SED-PO2C", "JIQ"]                    # the policies of the Results section
INK, GREY, GRID = "#191919", "#666666", "#e6e6e3"
COLUMN = 3.5                                                             # width of a column (in)
CELL, POOL = ["sfc", "policy", "rho"], ["sfc", "policy", "rho", "stage"]

plt.rcParams.update({
    "font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8, "legend.fontsize": 7, "xtick.labelsize": 7, "ytick.labelsize": 7,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID, "grid.linewidth": .6, "axes.edgecolor": "#9a9a96",
    "axes.labelcolor": INK, "text.color": INK, "xtick.color": GREY, "ytick.color": GREY, "legend.frameon": False, "lines.linewidth": 1.5,
    "lines.markersize": 4, "pdf.fonttype": 42, "font.family": "sans-serif"})


def read(*path):
    """A table of data/; empty fields are missing values, "n/a" is not."""
    return pd.read_csv(os.path.join(DATA, *path), keep_default_na=False, na_values=[""], low_memory=False)


def is_dispatching(sfc):
    """Designs in which every packet is delegated (k = 0, theta = 0)."""
    return sfc.str.startswith(("dispatch_equal", "dispatch_mixed"))


def pool_table(dispatching=False):
    """Measured and estimated delay of every simulated pool without polling, push or other service times, with the signed errors e_* in percent.
    dispatching: False leaves out the dispatching designs, True keeps them."""
    P = read("references", "pools.csv.gz")
    P = P[P.mechanism.isna() & P.policy.isin(POLICIES)].drop(columns="mechanism")
    if not dispatching:
        P = P[~is_dispatching(P.sfc)]
    # the percentiles of the estimates are named as the measured ones
    E = read("estimates", "pools.csv.gz").rename(columns={"status": "fp_status"}).drop(columns="n")
    P = P.merge(E, on=POOL, how="left")
    V = read("networks", "vnfs.csv.gz").groupby(["sfc", "stage"]).mu.nunique().eq(1).rename("equal_rates").reset_index()
    P = P.merge(V, on=["sfc", "stage"])
    P["rmf_delay"], P["rmf_rejected_delay"] = P.rmf_delay.where(P.rmf_valid == True), P.rmf_delay.where(P.rmf_valid == False)  # noqa: E712
    for m in ("pcc", "fp", "rmf", "rmf_rejected"):
        P["e_" + m] = 100 * (P[m + "_delay"] / P.delay - 1)
    return P


def references(**kw):
    P = pool_table(**kw)
    return P[P.status == "reference"].copy()


def save(fig, name):
    os.makedirs(OUT, exist_ok=True)
    fig.savefig(os.path.join(OUT, name + ".pdf"), bbox_inches="tight")
    plt.close(fig)


def error_axis(ax, lo=-90, hi=15):
    """Signed error (%) on a symmetric logarithmic axis, linear within +-2%."""
    ax.set_yscale("symlog", linthresh=2, linscale=.7)
    ax.yaxis.set_major_locator(FixedLocator([-50, -20, -10, -5, -2, 0, 2, 5, 10]))
    ax.yaxis.set_minor_locator(NullLocator())
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: "0" if v == 0 else ("%+d" % v).replace("-", "\u2212")))
    ax.set_ylim(lo, hi)
    ax.axhline(0, color="#9a9a96", lw=.8, zorder=1)


def quartile(q):
    return lambda s: s.quantile(q)
