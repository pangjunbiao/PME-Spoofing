"""Check the NumPy trainer -> Torch checkpoint -> inference boundary."""
import copy
from pathlib import Path
import tempfile
import unittest
import numpy as np
import torch
from src.config import read_config
from src.training.fit import fit_one
from src.training.short_numpy import forward,train


ROOT=Path(__file__).resolve().parents[1]


class CheckpointTests(unittest.TestCase):
    def test_checkpoint_preserves_original_float64_arrays_and_logits(self):
        config=read_config(ROOT/'configs/training.yaml')
        config=copy.deepcopy(config)
        config['epochs']['MLP_SHORT']=2
        config['batch_sizes']['SHORT']=8
        config['minimum_updates_per_epoch']=1
        rng=np.random.default_rng(91)
        x=rng.normal(size=(16,13,13)).astype(np.float32)
        y=np.r_[np.zeros(8),np.ones(8)].astype(np.float32)
        p=np.full(16,1/16)
        expected,_,_=train(17,(x,y,p),epochs=2,batch_size=8,minimum_updates=1)
        with tempfile.TemporaryDirectory() as folder:
            checkpoint=Path(folder)/'seed_17.pt'
            net,meta,history=fit_one('MLP_SHORT',17,(x,y,p),config,'cpu',checkpoint,lambda *args:None)
            state=torch.load(checkpoint,map_location='cpu',weights_only=True)
            self.assertEqual(meta['training_dtype'],'float64')
            self.assertEqual(meta['training_backend'],'NUMPY_ORIGINAL_FLOAT64')
            self.assertEqual(meta['training_device'],'cpu')
            self.assertEqual(meta['parameters'],3009)
            self.assertEqual(len(history),2)
            for j,layer in enumerate((1,3,5),1):
                self.assertEqual(state['network.%d.weight'%layer].dtype,torch.float64)
                np.testing.assert_array_equal(state['network.%d.weight'%layer].numpy(),expected['W%d'%j].T)
                np.testing.assert_array_equal(state['network.%d.bias'%layer].numpy(),expected['b%d'%j])
            with torch.no_grad():
                prediction=net(torch.as_tensor(x,dtype=torch.float64)).numpy()
            np.testing.assert_allclose(prediction,forward(expected,x)[0],atol=1e-12,rtol=1e-12)

    def test_missing_explicit_recipe_is_rejected(self):
        config=read_config(ROOT/'configs/training.yaml')
        config.pop('short_training_backend')
        with tempfile.TemporaryDirectory() as folder:
            with self.assertRaisesRegex(ValueError,'explicitly retain'):
                fit_one('MLP_SHORT',17,None,config,'cpu',Path(folder)/'unused.pt',lambda *args:None)


if __name__=='__main__':unittest.main(verbosity=2)
