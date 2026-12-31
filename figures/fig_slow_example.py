"""Fig. slow_example: distribution of the level and service rate of the scaled fixed points of the worked example, as TikZ code."""
import os

import numpy as np

from style import OUT, save  # noqa: F401
from estimators import pcc

EXACT = 13.102                                          # mean total occupancy of the CTMC with every VNF truncated at 35 packets (tests/exact.py)
WIDTH, HEIGHT, L_MAX, P_MAX, B_MIN, B_MAX = 6.0, 3.6, 50.0, 0.09, 2.5, 4.1

r = pcc(np.full(4, .9), np.ones(4), np.full(4, .3), np.full(4, 2), "JSQ")
shown = r["levels"] <= L_MAX
x = lambda l: WIDTH * l / L_MAX
y_p = lambda p: HEIGHT * p / P_MAX
y_b = lambda b: HEIGHT * (b - B_MIN) / (B_MAX - B_MIN)
T = [r"\begin{tikzpicture}[font=\footnotesize]"]
half = 0.4 * WIDTH / L_MAX
for l, p in zip(r["levels"][shown], r["psi"][shown]):
    T.append(r"  \fill[black!45] (%.3f,0) rectangle (%.3f,%.3f);" % (x(l) - half, x(l) + half, y_p(p)))
T.append(r"  \draw[thick, black!80] " + " -- ".join("(%.3f,%.3f)" % (x(l), y_b(b)) for l, b in zip(r["levels"][shown], r["B"][shown])) + ";")
T.append(r"  \draw[densely dotted, black!80] (0,%.3f) -- (%.3f,%.3f);" % (y_b(3.6), WIDTH, y_b(3.6)))
T.append(r"  \node[anchor=south east, inner sep=1pt] at (%.3f,%.3f) {$\Lambda$};" % (WIDTH, y_b(3.6)))
T.append(r"  \node[anchor=north east, inner sep=1pt] at (%.3f,%.3f) {$\tilde{B}(\ell)$};" % (WIDTH, y_b(3.98) - 0.05))
for l, style, label, height in ((r["fp_level"], "dashed", r"$\ell^*$", 0.05), (EXACT, "densely dotted", "exact", 0.05),
                                (r["mean_occupancy"], "solid", r"$E_\psi[\ell]$", 0.35)):
    T.append(r"  \draw[%s] (%.3f,0) -- (%.3f,%.3f);" % (style, x(l), x(l), HEIGHT))
    T.append(r"  \node[anchor=south, inner sep=1pt] at (%.3f,%.3f) {%s};" % (x(l), HEIGHT + height, label))
T.append(r"  \draw (0,0) rectangle (%.3f,%.3f);" % (WIDTH, HEIGHT))
for l in range(0, 51, 10):
    T.append(r"  \draw (%.3f,0) -- (%.3f,-0.08) node[below] {%d};" % (x(l), x(l), l))
for p in (0, 0.02, 0.04, 0.06, 0.08):
    T.append(r"  \draw (0,%.3f) -- (-0.08,%.3f) node[left] {%.2f};" % (y_p(p), y_p(p), p))
for b in (2.5, 3.0, 3.5, 4.0):
    T.append(r"  \draw (%.3f,%.3f) -- (%.3f,%.3f) node[right] {%.1f};" % (WIDTH, y_b(b), WIDTH + 0.08, y_b(b), b))
T += [r"  \node[below] at (%.3f,-0.45) {level $\ell$};" % (WIDTH / 2), r"  \node[rotate=90, above] at (-0.75,%.3f) {$\psi(\ell)$};" % (HEIGHT / 2),
      r"  \node[rotate=90, below] at (%.3f,%.3f) {service rate};" % (WIDTH + 0.75, HEIGHT / 2), r"\end{tikzpicture}"]
os.makedirs(OUT, exist_ok=True)
with open(os.path.join(OUT, "slow_example.tex"), "w") as f:
    f.write("\n".join(T) + "\n")
