"""Estimators of the mean delay, the mean occupancies and the delay distribution of a pool of VNFs with dynamic delegation.

    from estimators import fixed_point, pcc, refined_mean_field
    r = pcc(gamma, mu, k, theta, policy="PO2C")
    r["mean_delay"], r["E_n"], r["E_T"], r["status"]

A pool is given by one value per VNF: client traffic gamma, service rate mu, keep probability k (a packet that finds the VNF at or above
its threshold is kept with probability k and delegated otherwise) and threshold theta. Policies: see estimators.policies.
"""
from .delay import DelayDistribution, delegated_share
from .existence import existence_test, has_saturated_cluster
from .fixed_point import fixed_point
from .pcc import pcc
from .policies import location_policy
from .refined_mean_field import refined_mean_field

__all__ = ["DelayDistribution", "delegated_share", "existence_test", "fixed_point", "has_saturated_cluster", "location_policy", "pcc", "refined_mean_field"]
