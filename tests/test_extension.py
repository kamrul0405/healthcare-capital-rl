"""Regression checks for independent planning and held-out paths."""
import unittest
import numpy as np
from src.planning import BASE, ACTIONS, SHARES, planner
from src.budget_eval import PATHS
from src.stress import PATHS as STRESS_PATHS


class Extension(unittest.TestCase):
    def test_planner_grid_and_feasibility(self):
        self.assertEqual(len(ACTIONS),65)
        np.testing.assert_allclose(SHARES.sum(1),1)
        self.assertTrue(np.all(SHARES>0))
        self.assertLessEqual(float(np.max(SHARES.max(1)/SHARES.min(1))),np.exp(4)+1e-7)

    def test_last_quarter_exact_candidate_selection(self):
        cfg=BASE
        h=cfg["horizon"]
        obs=np.r_[cfg["capacity"],cfg["demand"],cfg["unit_price"],(h-1)/h][None].astype("f")
        for w in (0,.25,2):
            a=planner(cfg,w)(obs)
            spend=cfg["budget"]*SHARES
            cap=np.array(obs[0,:4])*(1-cfg["depreciation"])+spend/obs[0,8:12]
            demand=np.array(cfg["demand"])*(1+cfg["growth"])**h
            fulfilled=np.minimum(cap,demand)
            score=fulfilled.sum(1)/demand.sum()-w*np.ptp(fulfilled/demand,axis=1)
            np.testing.assert_array_equal(a[0],ACTIONS[np.argmax(score)])

    def test_budget_holdout_disjoint(self):
        self.assertEqual(len(PATHS),128)
        self.assertFalse(set(PATHS).intersection(STRESS_PATHS))
        self.assertFalse(set(PATHS).intersection(range(*BASE["test_seeds"])))
        self.assertFalse(set(PATHS).intersection(range(41000,41256)))
        self.assertFalse(set(PATHS).intersection(range(31000,31064)))


if __name__=="__main__":
    unittest.main()
