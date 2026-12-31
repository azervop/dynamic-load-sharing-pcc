"""Measured and estimated mean delay of every VNF of the reference pools."""
from build_references import vnf_references
from style import POLICIES, POOL, read


def vnf_table():
    V = vnf_references()
    V = V[V.policy.isin(POLICIES)].merge(read("estimates", "vnfs.csv.gz"), on=POOL + ["vnf"], how="left")
    V = V.merge(read("networks", "vnfs.csv.gz")[["sfc", "stage", "vnf", "load"]], on=["sfc", "stage", "vnf"])
    for m in ("pcc", "fp"):
        V["e_" + m] = 100 * (V[m + "_E_T"] / V.delay - 1)
    return V
