"""Scientific checks for the restored selected short-training recipe."""
import importlib.util
from pathlib import Path
import unittest
import numpy as np


PATH = Path(__file__).resolve().parents[1] / 'src/training/short_numpy.py'
SPEC = importlib.util.spec_from_file_location('selected_short_recipe', PATH)
SHORT = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(SHORT)


class ShortRecipeTests(unittest.TestCase):
    def test_analytic_gradients_match_finite_differences(self):
        net = SHORT.initialize(71, features=2)
        rng = np.random.default_rng(9)
        x = rng.normal(size=(4,13,2))
        y = np.array([0.,1.,1.,0.])
        _, grad = SHORT.gradients(net,x,y)
        for key, index in [('W1',(3,2)),('b1',(2,)),('W2',(2,3)),
                           ('b2',(3,)),('W3',(3,0)),('b3',(0,))]:
            value = net[key][index]
            net[key][index] = value+1e-5
            high = SHORT.gradients(net,x,y)[0]
            net[key][index] = value-1e-5
            low = SHORT.gradients(net,x,y)[0]
            net[key][index] = value
            self.assertAlmostEqual((high-low)/2e-5,grad[key][index],delta=1e-7)

    def test_initial_weights_use_the_declared_numpy_generator(self):
        net = SHORT.initialize(17)
        rng = np.random.default_rng(17)
        expected = rng.normal(0.,1./np.sqrt(169),size=(169,16))
        np.testing.assert_array_equal(net['W1'],expected)
        self.assertTrue(all(v.dtype==np.float64 for v in net.values()))
        self.assertEqual(sum(v.size for v in net.values()),3009)

    def test_single_update_matches_declared_decoupled_adam(self):
        x=np.zeros((2,13,13));y=np.array([0.,1.]);p=np.array([.5,.5])
        initial=SHORT.initialize(29)
        rng=np.random.default_rng(29);ix=rng.choice(2,size=2,replace=True,p=p)
        _,gradient=SHORT.gradients(initial,x[ix],y[ix])
        norm=np.sqrt(sum(np.sum(v*v) for v in gradient.values()))
        scale=min(1.,1./max(norm,1e-12))
        expected={k:v*(1.-.001*.001)-.001*(gradient[k]*scale)/(
                  np.sqrt((gradient[k]*scale)**2)+1e-8) for k,v in initial.items()}
        trained,before,history=SHORT.train(29,(x,y,p),epochs=1,batch_size=2,minimum_updates=1)
        for key in initial:
            np.testing.assert_array_equal(before[key],initial[key])
            np.testing.assert_allclose(trained[key],expected[key],atol=1e-15,rtol=1e-13)
        self.assertEqual(history[0]['updates'],1)

    def test_fit_is_repeatable_for_fixed_examples_and_seed(self):
        rng=np.random.default_rng(8);x=rng.normal(size=(10,13,13)).astype(np.float32)
        y=np.r_[np.zeros(5),np.ones(5)].astype(np.float32);p=np.full(10,.1)
        first=SHORT.train(43,(x,y,p),epochs=2,batch_size=8,minimum_updates=1)[0]
        second=SHORT.train(43,(x,y,p),epochs=2,batch_size=8,minimum_updates=1)[0]
        for key in first:np.testing.assert_array_equal(first[key],second[key])


if __name__=='__main__':
    unittest.main(verbosity=2)
