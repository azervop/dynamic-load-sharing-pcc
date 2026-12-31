"""Location policies as pairs (d, f): d candidates are drawn uniformly from the other VNFs of the pool, and the packet goes to the candidate
with the smallest score f_c(n_c), with ties broken uniformly at random.

Names: "Random", "JSQ", "SED", "JIQ" (all other VNFs are candidates), and "PO2C", "PO3C", ..., "SED-PO2C", "JIQ-PO3C", ... (d candidates).
"""
import re
from typing import Callable, NamedTuple, Optional

import numpy as np


class LocationPolicy(NamedTuple):
    name: str
    d: int                       # number of candidates
    all_candidates: bool         # every other VNF is a candidate (d = |F| - 1 by definition of the policy)
    score: Optional[Callable]    # score(mu, N) -> table f_c(x), shape (|F|, N + 1); None: f_c(x) = x


def sed_score(mu, N):
    """Shortest expected delay: f_c(x) = (x + 1) / mu_c."""
    return (np.arange(N + 1)[None, :] + 1.0) / np.asarray(mu, float)[:, None]


def jiq_score(mu, N):
    """Join an idle VNF: f_c(x) = 1 if x >= 1, else 0."""
    return np.tile((np.arange(N + 1) >= 1).astype(float), (len(mu), 1))


_SCORES = {"JSQ": None, "SED": sed_score, "JIQ": jiq_score}


def location_policy(name, n):
    """The policy called `name` in a pool of n VNFs."""
    if name == "Random":
        return LocationPolicy(name, 1, n == 1, None)
    if name in _SCORES:
        return LocationPolicy(name, n - 1, True, _SCORES[name])
    m = re.fullmatch(r"(?:(JSQ|SED|JIQ)-)?PO([1-9]\d*)C", name)
    if m is None:
        raise ValueError("unknown location policy %r" % (name,))
    return LocationPolicy(name, min(int(m.group(2)), n - 1), n == 1, _SCORES[m.group(1) or "JSQ"])
