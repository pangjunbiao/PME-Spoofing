"""Check that supplied diagnostics preserve actual PME/GSD calculations."""
import json
import unittest
from pathlib import Path
import numpy as np
from src.evidence import pme
from src.detection import gsd
from src.experiments.supplementary_r2.common import sha


def same(original, logged):
    for key,value in original.items():
        np.testing.assert_array_equal(value,logged[key],err_msg=key)


def physical():
    t=np.arange(91,dtype=np.int64)*10**9;n=len(t)
    context=dict(time_ns=t,R=np.broadcast_to(np.eye(3),(n,3,3)).copy(),
                 segment=np.zeros(n,dtype=int),ready=np.ones(n,bool),
                 low_motion_score=np.zeros(n),up=np.broadcast_to([0.,0.,1.],(n,3)).copy(),
                 gravity_context_time_ns=t.copy())
    geometry=pme.add_noise_geometry(pme.make_geometry(t,np.ones(n,bool),np.full(n,.2),context))
    age=np.arange(n,dtype=float)
    pos=np.stack([np.c_[np.sin(age/5.),5.*age],np.c_[np.sin(age/5.)+.003*age**2,5.*age]])
    return t,pos,geometry,dict(by_motion_bin=[.35,.25,.03])


def decision():
    st=np.arange(181,dtype=np.int64)*10**9;lt=st[::5]
    rng=np.random.default_rng(901);shape=(3,len(lt))
    inp=dict(time_ns=lt,z=rng.normal(1.5,1.,shape),available=np.ones(shape,bool),quality=rng.uniform(.2,.9,shape))
    inp['available'][0,10:14]=False;inp['z'][0,10:14]=np.nan
    ln=np.full(shape,1.4);sn=np.full((3,len(st)),.7);sn[1,30:40]=2.;sn[2,60:70]=3.
    bins=np.zeros(shape);bins[1]=1
    model=dict(accumulation=dict(tau_s=30.,kappa=.25,eta=.5),long_guard=1.,short_guard=1.,
               global_guard=.65,moving_guard=.55,support_cutoff=.4,anchors=dict(long=.01,short=.1))
    return st,lt,inp,ln,sn,bins,model


class DiagnosticInvariance(unittest.TestCase):
    def test_pme_logging_does_not_change_existing_outputs(self):
        t,p,g,m=physical()
        same(pme.score_positions(p,t,g,m),pme.score_positions(p,t,g,m,diagnostics=True))

    def test_gsd_logging_does_not_change_r2_or_legacy_r3(self):
        for r in (2,3):
            same(gsd.run(*decision(),persistence_count=r),gsd.run(*decision(),persistence_count=r,diagnostics=True))

    def test_common_numerator_and_floor_identities(self):
        t,p,g,m=physical();a=pme.score_positions(p,t,g,m,diagnostics=True)
        numerator=np.sqrt(np.maximum(a['diag_J0']-a['diag_J1_heading'],0.))
        np.testing.assert_allclose(numerator,a['heading_first_raw_v2'],atol=1e-12,rtol=1e-12)
        np.testing.assert_allclose(a['bank_error_scale']**2,a['diag_J_perp']/a['diag_projection_divisor'],atol=1e-12,rtol=1e-12)
        active=a['diag_protected_floor_active']
        np.testing.assert_array_equal(a['protected_scale'][active],a['diag_floor'][active])

    def test_known_instrumented_sources_are_exactly_bound(self):
        root=Path(__file__).resolve().parents[1]
        binding=json.loads((root/'configs/experiments/supplementary_r2_module_binding.json').read_text())
        backbone=json.loads((root/'configs/experiments/supplementary_r2_dependencies.json').read_text())
        for row in binding:
            self.assertEqual(sha(root/row['path']),row['instrumented_sha256'])
            if row['path'] in backbone['math_sources']:
                self.assertEqual(backbone['math_sources'][row['path']],row['instrumented_sha256'])
            self.assertIn(row,backbone['known_diagnostic_source_bindings'])


if __name__=='__main__':
    unittest.main()
