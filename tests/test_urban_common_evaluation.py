"""Frozen transfer boundaries, shared populations and normal-only calibration."""
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

from src.config import load_configuration
from src.independent.external_transfer import prefix, normal_guard
from src.independent import statistics as stats
from src.experiments.urban_common_evaluation import case_positions, METHODS

ROOT = Path(__file__).resolve().parents[1]


class ExternalComparisonTests(unittest.TestCase):
    def test_named_stages_remain_dispatchable(self):
        for stage in ('independent_detector_comparisons','urbannav_preprocessing_and_transfer_readiness',
                      'urbannav_method_and_independent_baseline_evaluation'):
            c=load_configuration(ROOT,ROOT/'configs/project.yaml',stage_override=stage)
            self.assertEqual(c['project']['stage'],stage)

    def fixture(self):
        t=np.arange(12,dtype=np.int64)*int(1e9)
        return dict(time_ns=t,features=np.zeros((1,12,2)),available=np.ones((1,12),bool),
            history_supported=np.ones((1,12),bool),groups={'5':dict(raw=np.zeros((1,12,4)))})

    def test_calibration_cut_is_strict_and_applies_to_groups(self):
        result=prefix(self.fixture(),int(6e9))
        self.assertEqual(len(result['time_ns']),6)
        self.assertEqual(result['groups']['5']['raw'].shape,(1,6,4))

    def test_later_normal_scores_cannot_change_guard(self):
        a=self.fixture();a['features'][0,:,0]=np.arange(12)
        b=prefix(a,int(6e9));before=normal_guard(b['features'][0,:,0])
        a['features'][:,6:]=1e9
        self.assertEqual(before,normal_guard(prefix(a,int(6e9))['features'][0,:,0]))

    def test_empty_normal_calibration_rejected(self):
        with self.assertRaises(ValueError):normal_guard([np.nan])

    def test_normal_guard_is_above_all_supported_calibration_values(self):
        g=normal_guard([0.,2.,np.nan,3.]);self.assertGreater(g,3.)
        self.assertGreater(normal_guard([0.,0.]),0.)

    def test_baseline_worker_has_no_proposed_module_imports(self):
        source='from src.independent.external_transfer import independence_audit; from pathlib import Path; assert independence_audit(Path.cwd())["passed"]'
        r=subprocess.run([sys.executable,'-c',source],cwd=str(ROOT),capture_output=True,text=True)
        self.assertEqual(r.returncode,0,r.stderr)

    def test_worker_request_interface_excludes_attack_onsets(self):
        from src.experiments.urban_common_evaluation import baseline_request
        import inspect
        text=inspect.getsource(baseline_request)
        self.assertNotIn('protocol_onset_ns',text)
        self.assertNotIn('labels_file',text)

    def test_all_seven_declared_methods_present(self):
        self.assertEqual(METHODS,('CUSUM','EWMA','SR','DIRECT','MLP','CFC','PME_GSD_SELECTED'))

    def test_operational_loader_cannot_accept_label_fields(self):
        g=dict(time_ns=np.arange(4,dtype=np.int64),position_EN_m=np.zeros((4,2)),
            usable=np.ones(4,bool),position_scale_m=np.ones(4),receiver_mode=np.full(4,2))
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'case.npz';np.savez(p,**dict(g,protocol_onset_ns=np.array(2)))
            from src.utils.provenance import sha256_file
            with self.assertRaises(ValueError):case_positions(Path(d),g,[dict(runtime_file='case.npz',runtime_sha256=sha256_file(p))])

    def test_saved_case_inputs_are_loaded_without_regeneration(self):
        g=dict(time_ns=np.arange(4,dtype=np.int64),position_EN_m=np.zeros((4,2)),
            usable=np.ones(4,bool),position_scale_m=np.ones(4),receiver_mode=np.full(4,2))
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'case.npz';v=dict(g,position_EN_m=np.ones((4,2)));np.savez(p,**v)
            from src.utils.provenance import sha256_file
            actual=case_positions(Path(d),g,[dict(runtime_file='case.npz',runtime_sha256=sha256_file(p))])
            np.testing.assert_array_equal(actual[0],g['position_EN_m'])
            np.testing.assert_array_equal(actual[1],v['position_EN_m'])

    def test_changed_case_file_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'case.npz';np.savez(p,x=np.ones(2))
            with self.assertRaises(ValueError):case_positions(Path(d),{'position_EN_m':np.zeros((2,2))},[dict(runtime_file='case.npz',runtime_sha256='0'*64)])

    def test_empty_score_does_not_create_an_alarm(self):
        t=np.arange(5,dtype=np.int64)*int(1e9)
        tr=stats.trace(t,np.full((1,5),np.nan),1.)
        self.assertFalse(tr['alarm'].any());self.assertFalse(tr['available'].any())

    def test_statistical_reports_respect_sixty_second_shared_wait(self):
        t=np.arange(181,dtype=np.int64)*int(1e9)
        tr=stats.trace(t,np.full((1,181),2.),1.)
        self.assertEqual(np.flatnonzero(tr['alarm'][0]).tolist(),[0,60,120,180])

    def test_configuration_forbids_new_training_and_search(self):
        cfg=json.loads((ROOT/'configs/experiments/urban_common_evaluation.yaml').read_text())
        self.assertFalse(cfg['neural_training']);self.assertFalse(cfg['parameter_or_checkpoint_search'])
        self.assertFalse(cfg['held_reference_read']);self.assertEqual(cfg['normal_decision_calibration_fraction'],.85)


if __name__=='__main__':unittest.main()
