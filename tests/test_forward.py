"""Chronological data and alternative objective regression checks."""
import unittest
import numpy as np
from src.minimum_fit import MinimumInvestment,CFG,SPEC
from src.forward_eval import BASE,PATHS,SYN_PATHS,profiles,initial_capacity,chronological
from src.stress import shock_bank
from src.investment import Investment

class Forward(unittest.TestCase):
    def test_minimum_reward(self):
        e=MinimumInvestment(CFG,weight=.25);e.reset(seed=11)
        obs,r,term,trunc,i=e.step(np.zeros(4))
        self.assertAlmostEqual(r,i["coverage"]+.25*i["access"].min())
        self.assertAlmostEqual(sum(i["spend"]),BASE["budget"])
        self.assertFalse(term)

    def test_pressure_rank_preserves_ratios(self):
        p=np.array([.4,.1,.9,.2]);ratio=initial_capacity(p)/BASE["demand"]
        np.testing.assert_allclose(np.sort(ratio),np.sort(np.array(BASE["capacity"])/BASE["demand"]))
        self.assertTrue(np.all(np.diff(ratio[np.argsort(p)])<=0))

    def test_chronological_matches_scalar(self):
        seed=76000;bank=shock_bank([seed],BASE);a=lambda x:np.ones_like(x[..., :4])
        actual=chronological(bank,np.ones((4,9)),BASE["capacity"],a)[0]
        e=Investment(dict(BASE,growth=0));obs,_=e.reset(seed=seed);vals=[]
        for i in range(8):
            obs,r,term,trunc,info=e.step(a(obs))
            access=info["access"];h=100*info["coverage"];g=100*info["gap"];mi=100*access.min()
            vals.append([h,g,mi,info["treated"],100*(access.min()<.5),h-.25*g,h+.25*mi])
        expected=np.array(vals).reshape(2,4,7).mean(1);expected[:,3]*=4
        np.testing.assert_allclose(actual,expected,rtol=2e-6,atol=2e-5)

    def test_data_panels_no_future_normalisation(self):
        codes,a,w,q,f,p,ix=profiles()
        self.assertEqual(a.shape,(2,len(codes),36))
        self.assertEqual(w.shape,a.shape)
        np.testing.assert_allclose(f[:,:,:4].mean(-1),1)
        np.testing.assert_allclose(f,q/q[:,:,:4].mean(-1,keepdims=True))
        np.testing.assert_allclose(p,w[:,:,11]/q[:,:,3])
        for j in range(4):np.testing.assert_array_equal(np.sort(ix[:,j]),np.arange(len(codes)))
        self.assertFalse(set(PATHS)&set(SYN_PATHS))
        self.assertFalse(set(PATHS)&set(range(74000,74128)))

if __name__=="__main__":unittest.main()
