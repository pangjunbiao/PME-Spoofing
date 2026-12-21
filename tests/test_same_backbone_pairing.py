"""Meaningful training, leakage, pairing, and state equivalence checks."""
import unittest,tempfile,copy,json
from pathlib import Path
import numpy as np
import torch
from src.experiments.specifications import specifications
from src.experiments.runner import pairing
from src.experiments import policies
from src.models.backbones import make_model
from src.training.fit import examples,fit_one,predict
from src.detection import gsd
from src.evaluation.metrics import classification

class LearningTests(unittest.TestCase):
    def test_policy_pairs_reuse_both_readout_jobs(self):
        for backbone in ('MLP','CFC'):
            for rep in ('PROTECTED_PHYSICAL','ORDINARY_MAGNITUDE'):
                rows=[s for s in specifications() if s.get('backbone')==backbone and s.get('representation')==rep]
                self.assertEqual(len(rows),2);self.assertEqual({s['policy'] for s in rows},{'STANDARD','GSD'})
                self.assertEqual(len({(s['long'],s['short']) for s in rows}),1)
    def test_checkpoint_pairing_checks_actual_ids(self):
        meta={j:dict(replicas=[dict(checkpoint_sha256=j+str(k)) for k in range(3)]) for j in ('PROTECTED_MLP','ORDINARY_MLP','PROTECTED_CFC','ORDINARY_CFC','PHYSICAL_MLP','MAGNITUDE_MLP')}
        self.assertEqual(len(pairing('R',meta)),4)
    def test_targets_have_strict_deadlines_and_equal_mass(self):
        t=np.arange(40,dtype=np.int64)*1000000000;x=np.ones((3,40,7),np.float32);ok=np.ones((3,40),bool)
        cc=[dict(case_id='a',role='DEVELOPMENT_FIT',protocol_onset_ns='10000000000'),dict(case_id='b',role='DEVELOPMENT_FIT',protocol_onset_ns='15000000000')]
        train,audit=examples(x,t,ok,np.array(['normal','a','b']),cc,{('a',5):20000000000,('b',5):25000000000},'LONG')
        xx,y,p=train;self.assertAlmostEqual(float(p[y==0].sum()),.5);self.assertAlmostEqual(float(p[y==1].sum()),.5)
        self.assertEqual([a['positive_rows'] for a in audit],[9,9]);self.assertEqual(int((y==0).sum()),40)
        bad=copy.deepcopy(cc);bad[0]['role']='INSPECTED_CROSS_DAY_CHECK'
        with self.assertRaises(ValueError):examples(x,t,ok,np.array(['n','a','b']),bad,{},'LONG')
    def test_all_backbones_support_gradient_and_float64_inference(self):
        torch.set_num_threads(1)
        for kind,width in [('MLP_LONG',4),('MLP_SHORT',16),('CFC_LONG',16),('GRU_LONG',18)]:
            torch.manual_seed(9);m=make_model(kind,width);x=torch.ones(4,13,13 if kind=='MLP_SHORT' else 7);x[:,:,2]=1.;x[:,:,3]=1.
            loss=m(x).square().mean();loss.backward();self.assertTrue(all(torch.isfinite(p.grad).all() for p in m.parameters() if p.grad is not None));self.assertTrue(torch.isfinite(m.double()(x.double())).all())
    def test_gsd_control_preserves_selected_frozen_alarm_rule(self):
        rng=np.random.default_rng(99);st=np.arange(250,dtype=np.int64)*1000000000;lt=st[::5];n=3
        inp=dict(time_ns=lt,z=rng.normal(.5,1.5,(n,len(lt))),available=np.ones((n,len(lt)),bool),quality=rng.uniform(0,1,(n,len(lt))))
        ln=np.exp(rng.normal(0,.4,(n,len(lt))));sn=np.exp(rng.normal(-.6,.5,(n,len(st))));bins=np.zeros(ln.shape)
        cal=dict(default=dict(global_guard=.7,moving_guard=.55),no_quality=dict(global_guard=.9,moving_guard=.7),persistence_3=dict(support_cutoff=.4),persistence_1=dict(support_cutoff=.6))
        new=policies.run(inp,bins,st,ln,sn,cal)
        model=dict(short_guard=1.,long_guard=1.,global_guard=.7,moving_guard=.55,support_cutoff=.4,accumulation=policies.PARAMS,anchors=dict(long=0.,short=0.))
        old=gsd.run(st,lt,inp,ln,sn,bins,model);np.testing.assert_array_equal(old['alarm'],new['alarm'])
    def test_missing_ranking_is_not_silently_dropped(self):
        t=np.array([0,10,20],np.int64)*1000000000;s=np.full((2,3),np.nan);a=np.zeros((2,3),bool)
        cc=[dict(case_id='a',family='SMOOTH_RAMP',nominal_plateau_rate_mps='.05',protocol_onset_ns='0')]
        r=classification(t,s,a,cc,np.array(['normal','a']),0,20000000000,'role','score')[0]
        self.assertEqual(r['normal_episodes'],1);self.assertEqual(r['missing_normal_scores'],1);self.assertIsNone(r['episode_AUROC']);self.assertEqual(r['positive_episodes'],1)

    def test_changed_representation_budget_mismatch_is_rejected(self):
        from src.experiments.runner import matched_budget_report
        row=dict(seed=101,kind='MLP',parameters=393,epochs=20,learning_rate=.003,normal_rows=50,positive_rows=60,initial_sha256='same')
        meta={j:dict(replicas=[dict(row)]) for j in ('PROTECTED_MLP','ORDINARY_MLP','CONTEXT_FIXED_MLP','PROTECTED_CFC','ORDINARY_CFC','PHYSICAL_MLP','MAGNITUDE_MLP')}
        self.assertEqual(len(matched_budget_report('r',meta)),4)
        meta['ORDINARY_MLP']['replicas'][0]['epochs']=1
        with self.assertRaises(ValueError):matched_budget_report('r',meta)

    def test_parent_full_array_tampering_is_rejected(self):
        from src.experiments.runner import parent_reproduction
        from src.utils.provenance import write_json,sha256_file
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);out=root/'outputs/R';(out/'review').mkdir(parents=True);(out/'audit').mkdir()
            write_json(out/'run_manifest.json',dict(exit_code=0,status='PME_GSD_AND_FROZEN_REFERENCE_REPRODUCTION_COMPLETED_REQUIRES_REVIEW',run_id='R'))
            write_json(out/'audit/REPRODUCTION_SUMMARY.json',dict(passed=True,F5_passed=True,stream_regression_failures=0))
            np.savez(out/'full.npz',x=np.arange(3))
            write_json(out/'review/archive_scope.json',dict(omitted_inference_array_files=[dict(path='full.npz',size_bytes=(out/'full.npz').stat().st_size,sha256=sha256_file(out/'full.npz'))]))
            write_json(out/'review/package_manifest.json',dict(files=[dict(path=n,size_bytes=(out/n).stat().st_size,sha256=sha256_file(out/n)) for n in ('run_manifest.json','audit/REPRODUCTION_SUMMARY.json','review/archive_scope.json')]))
            pin=dict(run_id='R',manifest_sha256=sha256_file(out/'run_manifest.json'),package_manifest_sha256=sha256_file(out/'review/package_manifest.json'))
            self.assertEqual(parent_reproduction(root,pin)[1]['run_id'],'R')
            np.savez(out/'full.npz',x=np.arange(4))
            with self.assertRaises(ValueError):parent_reproduction(root,pin)

    def test_onset_proxy_uses_only_past_samples(self):
        from src.evaluation.conditions import motion_proxy
        t=np.arange(30,dtype=np.int64)*1000000000;p=np.c_[np.arange(30)*2.,np.zeros(30)];ok=np.ones(30,bool)
        a=motion_proxy(t,p,ok,15000000000);changed=p.copy();changed[16:]+=10000
        self.assertEqual(a,motion_proxy(t,changed,ok,15000000000));self.assertEqual(a['onset_motion_proxy'],'MOVING_PROXY')
        self.assertEqual(motion_proxy(t,p,np.zeros(30,bool),15000000000)['onset_motion_proxy'],'UNKNOWN')
        self.assertEqual(motion_proxy(t,np.zeros_like(p),ok,15000000000)['onset_motion_proxy'],'LOW_SPEED_PROXY')

    def test_condition_counts_retain_all_cases(self):
        from src.evaluation.conditions import condition_rows
        rows=[dict(family='SMOOTH_RAMP',nominal_plateau_rate_mps=.05,direction='EAST',onset_motion_proxy='UNKNOWN',onset_group_id='g',before5m=True,before10m=True,detected_180s=True,capped_delay_180s=10.),dict(family='SMOOTH_RAMP',nominal_plateau_rate_mps=.05,direction='WEST',onset_motion_proxy='MOVING_PROXY',onset_group_id='g',before5m=False,before10m=True,detected_180s=True,capped_delay_180s=20.)]
        cc=condition_rows(rows)
        for factor in ('family_rate','direction','onset_motion_proxy'):self.assertEqual(sum(x['cases'] for x in cc if x['factor']==factor),2)
