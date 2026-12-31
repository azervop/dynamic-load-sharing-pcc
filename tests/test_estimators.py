import os
import unittest

import numpy as np
import pandas as pd

from estimators import DelayDistribution, delegated_share, existence_test, fixed_point, pcc, refined_mean_field
from estimators.fixed_point import iterate_from_empty
from estimators.pcc import _distributions
from estimators.policies import location_policy
from estimators.received import ReceivedRates
from tests.exact import exact_pool

DATA = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data")

EXAMPLE = (np.full(4, .9), np.ones(4), np.full(4, .3), np.full(4, 2))              # worked example of the paper
MIXED = (np.array([.9, .5, 1.4, .3, .8]), np.array([1., 1., 2., .5, 1.]), np.full(5, .5), np.full(5, 2))
POLICIES = ("Random", "JSQ", "SED", "JIQ", "PO2C", "PO3C", "SED-PO2C", "JIQ-PO2C")
# PO2C, rho = 0.975: no fixed point for the cap N = 200, but one for N = 400
NEEDS_CAP = dict(gamma=np.array([.9749999998259609, .9749999996362552, .9750000001113088, .9749999999721677, .9750000001744465, .9750000000574433,
                                 .9750000002477092, .9750000000822414]),
                 mu=np.array([.5045523067, 1.009104613, .713544715, 1.42708943, .600017193, 1.200034386, .848552452, 1.697104904]),
                 k=np.array([.4841663549, .5, .5, .5, .5, .5, .5, .5]), theta=np.array([3, 10, 2, 3, 5, 5, 2, 5]))


class ReceivedRateTests(unittest.TestCase):
    def test_against_enumeration(self):
        """r_i(x) from the definition: all candidate sets and all states of the candidates."""
        from itertools import combinations, product
        rng = np.random.default_rng(3)
        n, N = 4, 3
        mu = np.array([1., 1.5, .7, 1.5])
        p = rng.uniform(.1, 1, (n, N + 1))
        p /= p.sum(1, keepdims=True)
        delta = rng.uniform(0, 1, n)
        for name in POLICIES:
            policy = location_policy(name, n)
            f = np.tile(np.arange(N + 1.), (n, 1)) if policy.score is None else policy.score(mu, N)
            r = np.zeros((n, N + 1))
            for j in range(n):
                sets = list(combinations([c for c in range(n) if c != j], policy.d))
                for A in sets:
                    for state in product(range(N + 1), repeat=len(A)):
                        s = np.array([f[c, x] for c, x in zip(A, state)])
                        best = np.flatnonzero(s == s.min())
                        for b in best:
                            others = np.prod([p[c, x] for a, (c, x) in enumerate(zip(A, state)) if a != b])
                            r[A[b], state[b]] += delta[j] * others / len(best) / len(sets)
            np.testing.assert_allclose(ReceivedRates(n, policy, mu, N)(p, delta), r, atol=1e-13, err_msg=name)


class FixedPointTests(unittest.TestCase):
    def test_no_delegation_is_mm1(self):
        r = fixed_point([.999, .5], np.ones(2), np.ones(2), [3, 3])
        np.testing.assert_allclose(r["E_n"], [999, 1], rtol=1e-6)
        self.assertEqual((r["N"], r["cap_ok"]), (200, True))

    def test_flow_is_conserved(self):
        for policy in POLICIES:
            r = fixed_point(*MIXED, policy)
            self.assertEqual(r["status"], "ok")
            self.assertAlmostEqual((MIXED[1] * (1 - r["P_idle"])).sum(), MIXED[0].sum(), places=5)

    def test_start_from_the_empty_pool(self):
        self.assertEqual(iterate_from_empty(*EXAMPLE, location_policy("JSQ", 4), 200), "ok")

    def test_cap_is_doubled(self):
        r = fixed_point(**NEEDS_CAP, policy="PO2C")
        self.assertEqual(r["status"], "ok")
        self.assertGreaterEqual(r["N"], 400)
        self.assertTrue(r["cap_ok"])

    def test_threshold_beyond_the_initial_cap(self):
        self.assertGreaterEqual(pcc(np.full(3, .97), np.ones(3), np.zeros(3), [300, 2, 2])["N"], 300)

    def test_overload(self):
        gamma, mu, k, theta = EXAMPLE
        for pool in ((gamma * 1.2, mu, k, theta), ([1.2, .1, .1, .1], mu, np.full(4, .95), theta)):
            for estimator in (fixed_point, pcc):
                r = estimator(*pool)
                self.assertEqual(r["status"], "no fixed point")
                self.assertTrue(np.isnan(r["mean_delay"]))


    def test_edge_of_existence(self):
        """One candidate, VNF 1 exactly at its capacity: no fixed point, but no iterate has a tail ratio of one."""
        for estimator in (fixed_point, pcc):
            r = estimator([1, 1], [.5, 3], [0, 0], [1, 1], "Random")
            self.assertEqual(r["status"], "undecided")
            self.assertTrue(np.isnan(r["mean_delay"]))


class ExistenceTests(unittest.TestCase):
    def test_saturated_cluster(self):
        for k, spare, received in ((1., 1., (3., 1.385, .730, .408)), (.9, 1.1, (3., 1.408, .753, .427))):
            for theta, rate in enumerate(received):
                r = existence_test([6, .5, .5], [10., 1, 1], [.5, k, k], [theta, 2, 2], "JSQ")
                self.assertEqual(r["verdict"], "none" if rate >= spare else "exists")

    def test_agrees_with_the_iteration(self):
        self.assertEqual(existence_test(**NEEDS_CAP, policy="PO2C")["verdict"], "exists")
        more = dict(NEEDS_CAP, gamma=NEEDS_CAP["gamma"] * 1.02)
        self.assertEqual(existence_test(**more, policy="PO2C")["verdict"], "none")
        self.assertEqual(iterate_from_empty(*more.values(), location_policy("PO2C", 8), 800), "no fixed point")

    def test_scope(self):
        for policy in ("JIQ", "Random"):
            self.assertEqual(existence_test(*EXAMPLE, policy)["verdict"], "n/a")
        self.assertEqual(existence_test(*EXAMPLE, "SED")["verdict"], "exists")


class PccTests(unittest.TestCase):
    def test_worked_example(self):
        """The numbers of the worked example (Section 6 of the paper)."""
        r = pcc(*EXAMPLE, "JSQ")
        l, psi, fp = r["levels"], r["psi"], r["fp_level"]
        at_fp = r["grid"][fp]
        self.assertEqual("%.2f %.2f %.2f" % (fp, l[0], r["mean_occupancy"]), "8.27 4.69 13.42")
        self.assertEqual("%.1f" % ((psi * l ** 2).sum() - r["mean_occupancy"] ** 2), "87.3")
        self.assertAlmostEqual((psi * r["B"]).sum(), 3.6, places=4)
        self.assertEqual("%.3f" % at_fp["same"], "0.827")
        self.assertEqual("%.3f" % -(r["scaled"].mult * at_fp["sigma"]).sum(), "1.081")
        self.assertEqual("%.2f" % at_fp["nu"][0], "1.61")
        self.assertEqual("%.3f" % np.interp(fp, l, r["V"]), "1.013")
        self.assertEqual((len(r["grid"]), len(l)), (13, 196))

    def test_two_vnfs_near_saturation(self):
        """Exact mean occupancies of two identical VNFs, from the CTMC with a cutoff of 150 to 900 packets (Section 7 of the paper)."""
        for rho, exact, error in ((.9, 12.214, 2.2), (.95, 25.552, 1.1), (.98, 65.554, .9), (.99, 132.211, .8)):
            r = pcc([rho, rho], [1, 1], [0, 0], [1, 1], "JSQ")
            self.assertEqual("%.1f" % (100 * (r["mean_occupancy"] / exact - 1)), str(error))

    def test_against_the_exact_ctmc(self):
        pools = ((.7 * np.ones(3), np.ones(3), np.full(3, .5), np.full(3, 2), .02),
                 (.7 * np.array([.5, 1., 1.5]), np.array([.5, 1., 1.5]), np.array([.5, .3, .5]), np.array([2, 3, 2]), .01))
        for gamma, mu, k, theta, bound in pools:
            exact = exact_pool(gamma, mu, k, theta, "JSQ", 24)[0].sum()
            self.assertLess(abs(pcc(gamma, mu, k, theta)["mean_occupancy"] / exact - 1), bound)

    def test_exact_cases(self):
        gamma, mu = np.array([.4, .5, 1.2, 1.6]), np.array([1., 1., 2., 2.])           # no delegation
        self.assertAlmostEqual(pcc(gamma, mu, np.ones(4), np.full(4, 3))["mean_occupancy"], (gamma / (mu - gamma)).sum(), places=6)
        gamma, mu = np.array([.5, .4, .3, .6, .2, .5]), np.array([1., 1.2, .9, 1.1, 1., .8])  # Random, all packets delegated: product form
        rate = (gamma.sum() - gamma) / 5
        r = pcc(gamma, mu, np.zeros(6), np.zeros(6, int), "Random")
        self.assertAlmostEqual(r["mean_occupancy"], (rate / (mu - rate)).sum(), places=3)

    def test_mean_service_rate(self):
        for policy in POLICIES:
            r = pcc(*MIXED, policy)
            self.assertAlmostEqual((r["psi"] * r["B"]).sum() / MIXED[0].sum(), 1, places=4)
            self.assertLess(abs((MIXED[1] * (1 - r["P_idle"])).sum() / MIXED[0].sum() - 1), 5e-3)

    def test_kept_traffic_is_never_scaled(self):
        """The arrival rates are kept + a * received at every scale a, however small."""
        kept, received, mu = np.array([[.6, .5, .3, .2]]), np.array([[.4, .3, .2, .1]]), np.array([1.])
        for a in (1., 1e-2, 1e-4, 1e-8):
            p, t, mean, _, ok = _distributions(kept, received, np.log(a), mu)
            self.assertTrue(ok)
            np.testing.assert_allclose(p[0, 1:] / p[0, :-1], (kept + a * received)[0, :-1], rtol=1e-12)
            self.assertAlmostEqual(t[0], .2 + a * .1, places=14)

    def test_stored_estimates_at_small_scales(self):
        """Pools whose grid reaches scales below 1e-3. With the kept traffic scaled there, the delay would differ by more than 0.12%."""
        E, V = (pd.read_csv(os.path.join(DATA, *f)) for f in (("estimates", "pools.csv.gz"), ("networks", "vnfs.csv.gz")))
        for sfc, policy, rho, stage in (("mixed_Elone_n8_K5", "PO2C", .975, 4), ("mixed_Clone_n5_K3", "SED", .95, 2), ("mixed_Clone_n8_K3", "SED-PO2C", .975, 2)):
            with self.subTest(sfc=sfc, policy=policy):
                stored = E[(E.sfc == sfc) & (E.policy == policy) & np.isclose(E.rho, rho) & (E.stage == stage)]
                self.assertEqual(len(stored), 1)
                v = V[(V.sfc == sfc) & (V.stage == stage)].sort_values("vnf")
                r = pcc((rho * v.load * v.mu).values, v.mu.values, v.k.values, v.theta.values, policy)
                self.assertLess(abs(r["mean_delay"] / stored.pcc_delay.iloc[0] - 1), 5e-4)

    def test_cap_at_its_maximum_is_flagged(self):
        r = pcc(np.full(3, .99), np.ones(3), np.full(3, .3), np.full(3, 2), N=10, N_max=20)
        self.assertEqual((r["status"], r["N"], r["cap_ok"]), ("ok", 20, False))


class DelayTests(unittest.TestCase):
    q = np.array([.5, .9, .99, .999])

    def test_mean(self):
        r = pcc(*EXAMPLE)
        self.assertAlmostEqual(DelayDistribution(r).mean / r["mean_delay"], 1, delta=5e-3)
        self.assertAlmostEqual(DelayDistribution(r, "FP").mean / r["fp"]["mean_delay"], 1, delta=1e-3)

    def test_grid_is_fine_enough(self):
        a, b = (DelayDistribution(pcc(*EXAMPLE), eta=eta).quantile(self.q) for eta in (.1, 0.))
        np.testing.assert_allclose(a, b, rtol=5e-3)

    def test_mm1(self):
        r = pcc(np.full(4, .8), np.ones(4), np.full(4, .3), np.zeros(4, int), "Random")
        np.testing.assert_allclose(DelayDistribution(r, "FP").quantile(self.q), -np.log(1 - self.q) / .2, rtol=1e-3)

    def test_delegated_share(self):
        r = pcc(np.full(4, .8), np.ones(4), np.full(4, .3), np.zeros(4, int), "JSQ")          # theta = 0: every VNF always delegates
        self.assertAlmostEqual(delegated_share(r), .7, places=9)
        # equal VNFs under Random: every VNF receives what it delegates, r = .56 P(n >= 2); arrival rate .8 + r while n < 2, .24 + r after
        r = pcc(np.full(4, .8), np.ones(4), np.full(4, .3), np.full(4, 2), "Random")
        x = .8 * delegated_share(r, "FP")
        tail = (.8 + x) ** 2 / (1 - .24 - x)
        self.assertAlmostEqual(x, .56 * tail / (1 + .8 + x + tail), places=5)

    def test_any_unit_of_time(self):
        for rate in (1e-7, 1., 1e5, 1e9):
            D = DelayDistribution(pcc([.5 * rate] * 2, [rate] * 2, [1, 1], [1, 1]))
            np.testing.assert_allclose(D.quantile(self.q), -np.log(1 - self.q) / (.5 * rate), rtol=1e-3)

    def test_no_delegation(self):
        D = DelayDistribution(pcc([.9, .5], np.ones(2), np.ones(2), [3, 3]))
        t = np.array([.5, 2., 20.])
        np.testing.assert_allclose(D.survival(t), (.9 * np.exp(-.1 * t) + .5 * np.exp(-.5 * t)) / 1.4, rtol=1e-6)


class RefinedMeanFieldTests(unittest.TestCase):
    def test_closer_than_the_fixed_point(self):
        gamma, mu, k, theta = .7 * np.ones(3), np.ones(3), np.full(3, .5), np.full(3, 2)
        exact = exact_pool(gamma, mu, k, theta, "JSQ", 24)[0].sum() / gamma.sum()
        r = refined_mean_field(gamma, mu, k, theta, "JSQ")
        self.assertTrue(r["valid"])
        self.assertAlmostEqual(r["fp_mean_delay"] / fixed_point(gamma, mu, k, theta)["mean_delay"], 1, places=4)
        self.assertLess(abs(r["mean_delay"] - exact), abs(r["fp_mean_delay"] - exact))

    def test_independent_vnfs_need_no_correction(self):
        r = refined_mean_field([.4, .5], np.ones(2), np.ones(2), [1, 1])
        self.assertAlmostEqual(r["mean_delay"], r["fp_mean_delay"], places=9)

    def test_scores_are_refused(self):
        with self.assertRaises(ValueError):
            refined_mean_field(*MIXED, "SED")


if __name__ == "__main__":
    unittest.main()
