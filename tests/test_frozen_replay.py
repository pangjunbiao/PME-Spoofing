import unittest
import numpy as np
from src.evidence import short_physics,pme
from src.models.readouts import predict

class FrozenMathTests(unittest.TestCase):
    def test_kernel_and_alignment(self):self.assertTrue(all(short_physics.checks().values()))
    def test_declared_span_projection(self):
        rng=np.random.default_rng(12);N=rng.normal(size=(20,2));G=rng.normal(size=(20,4));B=rng.normal(size=(20,2))
        Q=pme.orthogonal_basis(np.c_[N,G]);R=B-Q@(Q.T@B);new=B+G@rng.normal(size=(4,2));Rp=new-Q@(Q.T@new)
        np.testing.assert_allclose(R,Rp,atol=2e-14)
    def test_readout_batch_and_stream_isolation(self):
        rng=np.random.default_rng(2);net={}
        for j,(a,b) in enumerate(((6,3),(3,3),(3,1)),1):net['W'+str(j)]=rng.normal(size=(a,b));net['b'+str(j)]=rng.normal(size=b)
        x=rng.normal(size=(2,7,2,3));old=predict([net],x,batch=3)
        altered=x.copy();altered[1]*=100;altered[:,5:]*=20;new=predict([net],altered,batch=11)
        np.testing.assert_allclose(old[0,:5],new[0,:5],atol=1e-13)
