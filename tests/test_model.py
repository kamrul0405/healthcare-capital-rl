import unittest
import json
from pathlib import Path
import numpy as np
from gymnasium.utils.env_checker import check_env
from src.regions import Regions

C = json.loads(Path("configs/pilot.json").read_text())


class Model(unittest.TestCase):
    def test_gym(self):
        check_env(Regions(C), skip_render_check=True)

    def test_lag_and_budget(self):
        e=Regions(C)
        e.reset(seed=9)
        initial=e.capacity.copy()
        prices=e.cost.copy()
        obs,_,_,_,info=e.step([1,-1,0,0])
        self.assertAlmostEqual(sum(info["spend"]),C["budget"])
        np.testing.assert_allclose(obs[:4],initial*(1-C["depreciation"])+info["spend"]/prices)
        np.testing.assert_allclose(info["access"],np.minimum(initial/info["demand"],1))

    def test_paired_shocks_and_reward(self):
        a,b=Regions(C),Regions(C,2)
        for e in (a,b):
            e.reset(seed=8)
        for i in range(C["horizon"]):
            x,r,done,_,info=a.step(np.zeros(4))
            y,s,_,_,other=b.step(np.zeros(4))
            np.testing.assert_array_equal(x,y)
            self.assertAlmostEqual(r-s,2*info["gap"])
            self.assertEqual(done,i==C["horizon"]-1)
            self.assertTrue(0<=info["minimum"]<=info["coverage"]<=1)

    def test_price_shock(self):
        a,b=Regions(C),Regions(C,price=1.25)
        for e in (a,b):
            e.reset(seed=7)
        np.testing.assert_allclose(b.cost,1.25*a.cost)
        np.testing.assert_array_equal(a.demand,b.demand)
        self.assertTrue((a.step(np.zeros(4))[0][:4]>b.step(np.zeros(4))[0][:4]).all())
