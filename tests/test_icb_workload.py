"""Tests for ICB panel coverage, period alignment and workload transformation."""
import unittest
import numpy as np
from src.icb_workload import profiles, shifted_bank, PATHS, BASE
from src.stress import shock_bank, paths
from src.randomisation_eval import PATHS as RANDOM_PATHS

class ICBWorkload(unittest.TestCase):
    def test_panel_coverage(self):
        codes,totals,factors,panels=profiles()
        self.assertEqual(len(codes),42)
        self.assertEqual(len(set(codes)),42)
        self.assertEqual(totals.shape,(42,4))
        np.testing.assert_allclose(factors.mean(1),1)
        for j in range(4):
            np.testing.assert_array_equal(np.sort(panels[:,j]),np.arange(len(codes)))
        self.assertTrue(all(len(set(x))==4 for x in panels))

    def test_time_alignment(self):
        f=np.array([[.8,.9,1.1,1.2]]*4)
        bank=shock_bank(PATHS[:2],BASE)
        new=shifted_bank(bank,f)
        old_d,old_p=paths(BASE,bank)
        new_d,new_p=paths(BASE,new)
        expected=np.broadcast_to(f[:,(np.arange(21)-1)%4].T,old_d.shape)
        np.testing.assert_allclose(new_d/old_d,expected)
        np.testing.assert_array_equal(old_p,new_p)
        self.assertFalse(set(PATHS)&set(RANDOM_PATHS))

if __name__=="__main__":unittest.main()
