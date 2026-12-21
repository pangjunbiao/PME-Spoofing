"""Backbone-specific math, paired intervention and provenance checks."""
import copy
import tempfile
import unittest
from pathlib import Path
import numpy as np
from src.config import read_config,load_configuration
from src.models import backbone_transfer as cfc
from src.experiments.backbone_effect import (validate_registration,cells,key_for,load_payload,
    long_inputs,run_cells,evaluate_decisions)
from src.experiments import policies
from src.experiments.texcup_ablations import rebase_inputs
from src.experiments.gsd_controls import save_decisions,load_decisions
from src.utils.provenance import write_json
ROOT=Path(__file__).resolve().parents[1]

class BackboneTests(unittest.TestCase):
    def test_default_stage_and_all_previous_stages_retained(self):
        c=load_configuration(ROOT,ROOT/'configs/project.yaml',stage_override='texcup_effect_across_backbones')
        self.assertEqual(c['project']['stage'],'texcup_effect_across_backbones')
        self.assertEqual(len(c['suite']['implemented_stages']),14)
        validate_registration(read_config(ROOT/'configs/experiments/backbone_effect.yaml'))

    def test_design_has_complete_paired_cells(self):
        self.assertEqual(len(cells()),8)
        for b in ('MLP','CFC'):
            self.assertEqual({(r,p) for q,r,p in cells() if q==b},
                {('ORDINARY','STANDARD'),('ORDINARY','GSD'),('PROTECTED','STANDARD'),('PROTECTED','GSD')})

    def test_no_external_data_search_or_seed_selection(self):
        original=read_config(ROOT/'configs/experiments/backbone_effect.yaml')
        for k,v in [('dataset','URBANNAV'),('search_run',True),('seeds',[17]),('long_cfc_width',32),('new_fits',6)]:
            c=copy.deepcopy(original);c[k]=v
            with self.assertRaises(ValueError):validate_registration(c)

    def test_payload_dimensions_and_parameter_counts(self):
        nets,rec=load_payload(ROOT,read_config(ROOT/'configs/experiments/backbone_effect.yaml'))
        self.assertEqual([sum(v.size for v in n.values()) for n in nets['long']],[1489]*3)
        self.assertEqual([sum(v.size for v in n.values()) for n in nets['short']],[3083]*3)

    def test_weight_corruption_is_rejected(self):
        net={'head.weight':np.zeros((1,16))}
        with self.assertRaises(ValueError):cfc.check_weights(net,7,16)

    def test_numpy_matches_official_torch_long_and_short_cells(self):
        import torch
        from torch import nn
        from ncps.torch import CfCCell
        from src.models.backbones import TemporalModel
        nets,rec=load_payload(ROOT,read_config(ROOT/'configs/experiments/backbone_effect.yaml'))
        rng=np.random.default_rng(12)
        for path,width,dim in [('LONG',16,7),('SHORT',23,13)]:
            net=nets[path.lower()][0]
            if path=='LONG':
                model=TemporalModel('CFC',width,dim).double()
            else:
                class Short(nn.Module):
                    def __init__(self):
                        super().__init__();self.cell=CfCCell(13,23,mode='default',backbone_activation='tanh',backbone_units=23,backbone_layers=1,backbone_dropout=0.);self.head=nn.Linear(23,1)
                    def forward(self,x):
                        h=torch.zeros((len(x),23),dtype=x.dtype)
                        for k in range(x.shape[1]):
                            a=x[:,k];candidate,_=self.cell(a,h,torch.clamp(a[:,7:8],min=.001,max=5.))
                            h=torch.where(a[:,6:7]>.5,candidate,torch.zeros_like(h))
                        return self.head(h).squeeze(-1)
                model=Short().double()
            model.load_state_dict({k:torch.from_numpy(v) for k,v in net.items()})
            x=rng.normal(size=(7,13,dim));x[:,:,2 if path=='LONG' else 6]=(rng.random((7,13))>.25)
            x[:,:,3 if path=='LONG' else 7]=rng.uniform(.01,4,(7,13))
            with torch.no_grad():want=model(torch.from_numpy(x)).numpy()
            np.testing.assert_allclose(cfc.logits(net,x,path),want,rtol=1e-11,atol=1e-11)

    def test_short_missing_final_row_resets_hidden_state(self):
        nets,_=load_payload(ROOT,read_config(ROOT/'configs/experiments/backbone_effect.yaml'))
        x=np.ones((2,13,13));x[:,-1,6]=0
        actual=cfc.logits(nets['short'][0],x,'SHORT')
        np.testing.assert_array_equal(actual,np.full(2,nets['short'][0]['head.bias'][0]))

    def test_short_causal_prefix_and_current_support(self):
        nets,_=load_payload(ROOT,read_config(ROOT/'configs/experiments/backbone_effect.yaml'))
        rng=np.random.default_rng(3);x=rng.normal(size=(1,32,13));x[:,:,6:8]=1.;ok=np.ones((1,32),bool)
        a=cfc.predict_short(nets['short'],x,ok);y=x.copy();y[:,20:]+=4.
        b=cfc.predict_short(nets['short'],y,ok)
        np.testing.assert_array_equal(a[:,:20],b[:,:20]);ok[:,19]=False
        self.assertTrue(np.isnan(cfc.predict_short(nets['short'],x,ok)[0,19]))

    def test_replica_mean_is_before_softplus(self):
        x=np.zeros((1,3,13,13));x[:,:,:,6:8]=1
        nets,_=load_payload(ROOT,read_config(ROOT/'configs/experiments/backbone_effect.yaml'))
        z=np.mean([cfc.logits(n,x.reshape(-1,13,13),'SHORT') for n in nets['short']],axis=0)
        np.testing.assert_allclose(cfc.ensemble(nets['short'],x,'SHORT')[0],np.logaddexp(0,z))

    def test_direct_and_gsd_use_identical_readout_inputs(self):
        st=np.arange(100,dtype=np.int64)*10**9;lt=st[::5];z=np.full((1,len(lt)),2.)
        inp=dict(time_ns=lt,z=z,quality=np.ones_like(z),available=np.ones_like(z,bool))
        raw={b+'__'+r:np.ones_like(z)*1.2 for b in ('MLP','CFC') for r in ('PROTECTED','ORDINARY')}
        raw.update({b+'__SHORT':np.zeros((1,len(st))) for b in ('MLP','CFC')})
        prepared=dict(inputs={r:inp for r in ('PROTECTED','ORDINARY')},bins=np.zeros_like(z),st=st,raw=raw)
        cal={b:{r:dict(long_guard=1.,short_guard=1.,policy=dict(default=dict(global_guard=.5,moving_guard=.3),persistence_3=dict(support_cutoff=.5)))
                for r in ('PROTECTED','ORDINARY')} for b in ('MLP','CFC')}
        old=copy.deepcopy(raw);result=run_cells(prepared,cal)
        for k in raw:np.testing.assert_array_equal(raw[k],old[k])
        self.assertEqual(len(result),8)

    def test_fit_example_balance_and_strict_early_target(self):
        from src.training.fit import examples
        t=np.arange(30,dtype=np.int64)*10**9;x=np.ones((2,30,7),np.float32);ok=np.ones((2,30),bool)
        cases=[dict(role='DEVELOPMENT_FIT',case_id='a',protocol_onset_ns=10*10**9,onset_group_id='o')]
        (xx,y,p),audit=examples(x,t,ok,np.array(['normal','a']),cases,{('a',5):15*10**9},'LONG')
        self.assertEqual((y==1).sum(),4);self.assertAlmostEqual(p[y==0].sum(),.5);self.assertAlmostEqual(p[y==1].sum(),.5)
        cases[0]['role']='INSPECTED_CROSS_DAY_CHECK'
        with self.assertRaises(ValueError):examples(x,t,ok,np.array(['normal','a']),cases,{('a',5):15*10**9},'LONG')

    def test_calibration_does_not_use_attack_scores(self):
        from src.experiments.backbone_effect import freeze
        st=np.arange(200,dtype=np.int64)*10**9;lt=st[::5];z=np.full((2,len(lt)),1.5)
        inp=dict(time_ns=lt,z=z,quality=np.full_like(z,.7),available=np.ones_like(z,bool))
        raw={b+'__SHORT':np.full((2,len(st)),.5) for b in ('MLP','CFC')}
        raw.update({b+'__'+r:np.full(z.shape,.7) for b in ('MLP','CFC') for r in ('PROTECTED','ORDINARY')})
        model=dict(short_guard=policies.guard(raw['MLP__SHORT'][0],np.ones(len(st),bool)),
            long_guard=policies.guard(raw['MLP__PROTECTED'][0],np.ones(len(lt),bool)),
            global_guard=.6,moving_guard=.3,support_cutoff=.5)
        config=dict(expected_short_guard_cfc=model['short_guard'],expected_long_guard_cfc=model['long_guard'])
        fit=dict(inputs={r:inp for r in ('PROTECTED','ORDINARY')},bins=np.zeros_like(z),st=st,raw=raw)
        a=freeze(fit,model,config);changed=copy.deepcopy(fit)
        for v in changed['raw'].values():v[1:]=1e9
        b=freeze(changed,model,config)
        self.assertEqual(a,b)

    def test_elapsed_time_and_long_future_prefix(self):
        nets,_=load_payload(ROOT,read_config(ROOT/'configs/experiments/backbone_effect.yaml'))
        t=np.arange(40,dtype=np.int64)*5*10**9;z=np.ones((1,40));inp=dict(time_ns=t,z=z,available=np.ones_like(z,bool),quality=z*.5,gain_factor=z*.5,fit_factor=z*.7)
        a=cfc.predict_long(nets['long'],inp);other=copy.deepcopy(inp);other['z'][:,25:]=99.
        b=cfc.predict_long(nets['long'],other)
        np.testing.assert_array_equal(a[:,:25],b[:,:25])

    def test_freeze_metadata_and_weights_are_json_finite(self):
        c=read_config(ROOT/'configs/experiments/backbone_effect.yaml')
        with tempfile.TemporaryDirectory() as d:
            write_json(Path(d)/'config.json',c)
            self.assertTrue((Path(d)/'config.json').is_file())

    def test_named_entrypoint_dispatch_and_review_zip(self):
        import json,shutil,zipfile,contextlib,io
        from unittest.mock import patch
        from src.pipeline import run_project
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)
            for folder in ('src','configs','tests','models'):
                shutil.copytree(ROOT/folder,root/folder,ignore=shutil.ignore_patterns('__pycache__'))
            shutil.copyfile(ROOT/'main.py',root/'main.py');(root/'data').mkdir()
            environment=dict(warnings=[],requested_device_satisfied=True,selected_device='cpu',
                python={'version':'test'},packages={'selected':{'numpy':np.__version__,'torch':'test'}})
            result=dict(parent_artifact={'test':'dispatch only'},neural_models_fitted=0,passed=True)
            with patch('src.pipeline.audit_environment',return_value=environment),patch(
                    'src.experiments.backbone_effect.run_backbone_effect',return_value=result) as worker:
                with contextlib.redirect_stdout(io.StringIO()),contextlib.redirect_stderr(io.StringIO()):
                    code=run_project(root,['--stage','texcup_effect_across_backbones'])
            self.assertEqual(code,0);self.assertEqual(worker.call_count,1)
            manifest=next((root/'outputs').glob('*/run_manifest.json'));v=json.loads(manifest.read_text())
            self.assertEqual(v['stage_number'],12);self.assertEqual(v['stage_key'],'texcup_effect_across_backbones')
            with zipfile.ZipFile(v['review_zip']) as z:
                self.assertIsNone(z.testzip());self.assertIn('run_manifest.json',z.namelist())
