import unittest
from pathlib import Path

import numpy as np

from src.investment import Investment, load_policy
from src.prices import (
    BASE,
    COMMON,
    FLAT,
    PATHS,
    SEEDS,
    account,
    incremental,
    interval,
    paths,
    report,
    simulate,
    validate,
)


class PriceStudy(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.known, cls.cost, cls.uniform, cls.demand = paths()

    def test_common_price_budget(self):
        self.assertAlmostEqual(1 / COMMON, np.mean(1 / np.array(BASE["unit_price"])))
        np.testing.assert_allclose(self.uniform / COMMON, self.cost / BASE["unit_price"])
        self.assertEqual(len(PATHS), 256)
        for a, b in [BASE["test_seeds"], (31000, 31064), (11, 16)]:
            self.assertFalse(set(range(a, b)).intersection(PATHS))

    def test_equivalent_step_by_step(self):
        for c, prices in [(BASE, self.cost), (FLAT, self.uniform)]:
            for i in (0, 17, 255):
                env = Investment(c)
                obs, _ = env.reset(seed=int(PATHS[i]))

                def actor(x):
                    return np.sin(x[:, :4] / 10)

                stock, orders = simulate(self.known[i : i + 1], prices[i : i + 1], actor)
                for t in range(BASE["horizon"]):
                    obs, _, _, _, info = env.step(actor(obs[None])[0])
                    np.testing.assert_allclose(info["capacity"], stock[0, t])
                    np.testing.assert_allclose(info["spend"], orders[0, t])
                    np.testing.assert_allclose(info["demand"], self.demand[i, t])

    def test_zero_and_positive_extra(self):
        natural = (
            np.array(BASE["capacity"]) * (1 - BASE["depreciation"]) ** np.arange(1, 21)[:, None]
        )
        self.assertTrue(np.all(incremental(natural[None], self.demand) == 0))
        action = lambda obs: np.zeros((len(obs), 4))
        cap, orders = simulate(self.known, self.cost, action)
        visits = incremental(cap, self.demand)
        self.assertTrue((visits >= 0).all())
        _, v = report(cap, orders, self.demand)
        self.assertAlmostEqual(v[4], 60 / visits.sum(1).mean())
        self.assertTrue(v[4] < v[5] < v[6])

    def test_shares_invariant_under_repricing(self):
        a = lambda obs: obs[:, 4:8] / 30 - 3
        cap, o = simulate(self.known, self.cost, a)
        alt, p = simulate(self.known, self.uniform, schedule=o)
        validate(alt, p, self.uniform)
        np.testing.assert_array_equal(o, p)
        self.assertFalse(np.allclose(cap, alt))

    @unittest.skipUnless(
        Path("results/study/raw/w0-11.npz").is_file(),
        "Frozen weights are available in a full Git clone",
    )
    def test_actor_on_batch(self):
        policy = load_policy(Path("results/study/raw/w0-11.npz"))
        x = np.random.default_rng(0).uniform(size=(7, 13))
        np.testing.assert_allclose(policy(x), np.stack([policy(y) for y in x]), atol=2e-6)

    def test_interval_is_between_seed(self):
        self.assertEqual(interval(np.zeros(len(SEEDS))), (0, 0, 0))
        lo = interval(np.arange(5))[1]
        self.assertAlmostEqual(lo, 2 - 2.776445105 * np.sqrt(0.5))

    def test_idle_stock_and_coverage(self):
        # Each quarter has 10 slots, of which 2 sit idle in A. Eight visits are served.
        d = np.array([[[3.0, 5.0, 1.0, 1.0], [3.0, 5.0, 1.0, 1.0]]])
        c = np.array([[[5.0, 3.0, 1.0, 1.0], [5.0, 3.0, 1.0, 1.0]]])
        np.testing.assert_allclose(account(c, d), [100, 20, 80, 20, 4, 16])

    def test_paired_capacity_identity(self):
        plans = [
            simulate(self.known, self.cost, actor=lambda x, j=j: x[:, j : j + 4] / 100)
            for j in (0, 4)
        ]
        a, b = [account(cap, self.demand) for cap, sp in plans]
        x, y = [report(cap, sp, self.demand)[1] for cap, sp in plans]
        self.assertAlmostEqual(a[0] - b[0] - (a[1] - b[1]), x[0] - y[0])
        self.assertAlmostEqual(a[3] - b[3] - (a[4] - b[4]), x[3] - y[3])
