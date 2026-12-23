from pathlib import Path
import json
import unittest
import numpy as np
from src.investment import Investment, rule

C = json.loads(Path("configs/study.json").read_text())


class Tests(unittest.TestCase):
    def test_timing_and_last_quarter(self):
        a, b = Investment(C), Investment(C)
        a.reset(seed=1)
        b.reset(seed=1)
        for t in range(1,21):
            x, r, done, _, info = a.step(np.zeros(4))
            y, s, _, _, other = b.step([1,-1,-1,-1] if t == 20 else np.zeros(4))
            self.assertEqual(done,t==20)
            np.testing.assert_allclose(x[:4],info["before"]*.998+info["spend"]/info["price"])
            self.assertAlmostEqual(r,np.minimum(x[:4],x[4:8]).sum()/x[4:8].sum(),places=6)
        self.assertNotEqual(r,s)
        self.assertFalse(np.array_equal(x[:4],y[:4]))

    def test_same_shocks_different_actions(self):
        a,b=Investment(C),Investment(C,weight=2,price=1.25)
        a.reset(seed=765)
        b.reset(seed=765)
        for t in range(20):
            *_,i=a.step(np.zeros(4))
            _,r,_,_,j=b.step([1,-1,0,0])
            np.testing.assert_array_equal(i["demand"],j["demand"])
            np.testing.assert_allclose(i["price"]*1.25,j["price"])
            self.assertAlmostEqual(r,j["coverage"]-2*np.ptp(j["access"]))
            self.assertAlmostEqual(j["spend"].sum(),C["budget"])

    def test_rules(self):
        obs=np.array([9,10,7,5, 10,10,10,10, 1,1,1,1, 0],float)
        for name in ["equal","demand","shortfall","worst"]:
            act=rule(name,obs)
            self.assertTrue(np.all(np.abs(act)<=1))
            if name in ["shortfall","worst"]:
                self.assertEqual(act.argmax(),3)
        np.testing.assert_allclose(rule("shortfall",np.ones(13)),0)

    def test_invalid_action(self):
        e=Investment(C)
        e.reset(seed=9)
        for a in ([1,2],[0,0,0,np.nan]):
            with self.assertRaises(ValueError):
                e.step(a)
