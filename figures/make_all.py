"""Builds every figure and table of the paper's results from data/ into figures/out/.

    python figures/make_all.py
"""
import glob
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
failed = []
for script in sorted(glob.glob(os.path.join(HERE, "fig_*.py"))) + [os.path.join(HERE, "tables.py")]:
    name = os.path.basename(script)
    print(name, flush=True)
    if subprocess.run([sys.executable, script]).returncode:
        failed.append(name)
sys.exit("failed: " + ", ".join(failed) if failed else 0)
