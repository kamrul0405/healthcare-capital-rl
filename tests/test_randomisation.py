"""Unit checks for randomisation, paired paths, and objective calculations."""
import unittest
import numpy as np
from src.randomised_fit import RandomisedInvestment, CFG, SPEC
from src.randomisation_eval import PATHS, metrics
from src.stress import PATHS as STRESS_PATHS
from src.budget_eval import PATHS as BUDGET_PATHS

class Randomisation(unittest.TestCase):
    def test_reset_reproducibility_and_bounds(self):
        one=RandomisedInvestment(CFG,.25,SPEC["training"])
        two=RandomisedInvestment(CFG,.25,SPEC["training"])
        for i in range(32):
            a,_=one.reset(seed=11 if i==0 else None)
            b,_=two.reset(seed=11 if i==0 else None)
            np.testing.assert_array_equal(a,b)
            self.assertEqual(one.c,two.c)
            for key in ("growth","demand_sd"):
                self.assertGreaterEqual(one.c[key],SPEC["training"][key][0])
                self.assertLessEqual(one.c[key],SPEC["training"][key][1])
            scale=np.array(one.c["capacity"])/CFG["capacity"]
            self.assertTrue(np.all(scale>=.75) and np.all(scale<=1.15))
            self.assertEqual(one.c["budget"],CFG["budget"])
            self.assertEqual(a.shape,(13,))
        self.assertEqual(CFG["capacity"],[104,62,46,113])

    def test_decision_budget_unchanged(self):
        env=RandomisedInvestment(CFG,.25,SPEC["training"])
        env.reset(seed=12)
        for i in range(CFG["horizon"]):
            obs,reward,term,trunc,info=env.step(np.ones(4))
            self.assertAlmostEqual(sum(info["spend"]),CFG["budget"])
            self.assertAlmostEqual(reward,info["coverage"]-.25*info["gap"])
            self.assertEqual(term, i==CFG["horizon"]-1)
            self.assertFalse(trunc)

    def test_new_bank(self):
        used=set(STRESS_PATHS)|set(BUDGET_PATHS)|set(range(*CFG["test_seeds"]))|set(range(41000,41256))|set(range(31000,31064))
        self.assertEqual(len(PATHS),256)
        self.assertFalse(set(PATHS)&used)
        self.assertFalse(set(PATHS)&set(CFG["seeds"]))

    def test_reward(self):
        v=np.array([80.,20.,70.,6000.,5.])
        self.assertEqual(metrics(v,.25)[-1],75.)
        self.assertEqual(metrics(v,0)[-1],80.)

if __name__=="__main__":
    unittest.main()
