"""Tests for independent paths, exact transition timing and paired summaries."""
import csv
from pathlib import Path
import tempfile
import unittest

import numpy as np

from src.investment import rule
from src.stress import (
    BASE, PATHS, SCENARIOS, POLICIES, METRICS, SEEDS, simulate, scalar_reference,
    shock_bank, paths, tables, validate_cube,
)


class StressTest(unittest.TestCase):
    def test_independent_paths_and_common_shocks(self):
        for a, b in (BASE["test_seeds"], (31000, 31064), (41000, 41256), (11, 16)):
            self.assertFalse(set(PATHS).intersection(range(a, b)))
        self.assertEqual(len(PATHS), 512)
        seed = PATHS[:4]
        bank = shock_bank(seed, BASE)
        np.testing.assert_array_equal(bank, shock_bank(seed, BASE))
        _, base_price = paths(BASE, bank)
        for sc in SCENARIOS:
            cfg = dict(BASE, **sc["overrides"])
            _, price = paths(cfg, bank)
            np.testing.assert_array_equal(price, base_price)

    def test_batched_equivalence_under_all_scenarios(self):
        seeds = PATHS[:3]
        bank = shock_bank(seeds, BASE)
        for sc in SCENARIOS:
            cfg = dict(BASE, **sc["overrides"])
            for method in ("equal", "worst"):
                single = lambda x: rule(method, x)
                batched = lambda x: np.stack([single(row) for row in x])
                expected = np.stack([scalar_reference(cfg, s, single) for s in seeds])
                np.testing.assert_allclose(simulate(cfg, bank, batched), expected, atol=2e-7)

    def test_outcome_validation_and_seed_pairing(self):
        cube = np.empty((len(SCENARIOS), len(POLICIES), len(PATHS), len(METRICS)))
        cube[:] = [80, 30, 60, 1000, 20]
        for j, (method, seed) in enumerate(POLICIES):
            if method == "w0.25":
                cube[:, j, :, 0] += seed - SEEDS[0]
        validate_cube(cube)
        with tempfile.TemporaryDirectory() as temp:
            tables(cube, Path(temp))
            with (Path(temp) / "contrasts.csv").open() as f:
                rows = list(csv.DictReader(f))
            self.assertEqual(len(rows), len(SCENARIOS) * 3 * len(METRICS))
            row = next(r for r in rows if r["scenario"] == "holdout" and
                       r["first"] == "w0.25" and r["second"] == "w0" and r["metric"] == "coverage_pp")
            self.assertEqual(float(row["mean"]), 2)
            self.assertEqual([float(row[f"s{s}"]) for s in SEEDS], [0, 1, 2, 3, 4])
        cube[0, 0, 0, 2] = 95
        with self.assertRaisesRegex(ValueError, "Minimum regional"):
            validate_cube(cube)


if __name__ == "__main__":
    unittest.main()
