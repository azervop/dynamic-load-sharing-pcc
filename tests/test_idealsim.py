import unittest

import numpy as np

from idealsim import simulate, summary
from tests.exact import exact_pool

POOL = (np.array([1.2, .6, 0.]), np.array([1., 1., 1.2]), np.full(3, .3), np.full(3, 2))


class IdealsimTests(unittest.TestCase):
    def test_against_the_exact_ctmc(self):
        for policy in ("Random", "JSQ", "SED", "JIQ", "SED-PO2C"):
            with self.subTest(policy=policy):
                E_n, idle, X, p = exact_pool(*POOL, policy, 24)
                r = summary(simulate(*POOL, policy, steps=2 * 10 ** 7, replications=8, max_total=80, seed=11))
                tolerance = max(4 * r["ci"] / 1.96, 2e-3)
                self.assertAlmostEqual(r["mean_occupancy"], E_n.sum(), delta=tolerance)
                np.testing.assert_allclose(r["E_n"], E_n, atol=3 * tolerance)
                np.testing.assert_allclose(r["P_idle"], idle, atol=5e-3)
                S, B = X.sum(0), POOL[1] @ (X > 0)
                for s in (1, 2, 4):
                    self.assertAlmostEqual(r["service_rate"][s], (p * B)[S == s].sum() / p[S == s].sum(), delta=.01)


if __name__ == "__main__":
    unittest.main()
