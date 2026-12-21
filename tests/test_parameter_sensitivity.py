"""Parameter meaning, causal replay, original parity and normal-only fitting."""
import copy,contextlib,io,json,shutil,tempfile,unittest,zipfile
from pathlib import Path
from unittest.mock import patch
import numpy as np
from src.config import load_configuration,read_config
from src.experiments import parameter_sensitivity as sensitivity,policies
from src.experiments.gsd_controls import run_gsd,load_decisions
ROOT=Path(__file__).resolve().parents[1]

def fixture(n=120,b=3):
 rng=np.random.RandomState(39);st=np.arange(n,dtype=np.int64)*10**9;lt=st[::5];m=len(lt)
 return dict(inputs=dict(time_ns=lt,z=rng.normal(.3,1.,(b,m)),quality=rng.uniform(0.,1.,(b,m)),available=np.ones((b,m),bool)),bins=np.ones((b,m)),short_time=st,ids=np.array(['stream%d'%i for i in range(b)]),long_normalized=rng.uniform(.1,1.8,(b,m)),short_normalized=rng.uniform(.1,1.5,(b,n)))
def model():return dict(accumulation=dict(tau_s=30.,kappa=.25,eta=.5),global_guard=.30,moving_guard=.22,support_cutoff=.4,long_guard=2.6,short_guard=2.5,anchors=dict(long=.1,short=.1))
def normal_fixture():
 p=fixture(520,1);p['bins'][:]=0.;p['long_normalized'][:]=.5;p['short_normalized']=np.minimum(p['short_normalized'],.97);return p

class SensitivityTests(unittest.TestCase):
 def test_registration_and_all_named_stages(self):
  c=load_configuration(ROOT,ROOT/'configs/project.yaml');self.assertEqual(c['project']['stage'],'texcup_parameter_sensitivity');self.assertEqual(len(c['suite']['implemented_stages']),14)
  for stage in c['suite']['implemented_stages']:self.assertEqual(load_configuration(ROOT,ROOT/'configs/project.yaml',stage_override=stage)['project']['stage'],stage)
  sensitivity.validate(read_config(ROOT/'configs/experiments/parameter_sensitivity.yaml'))
 def test_one_parameter_at_a_time(self):
  specs=sensitivity.settings();self.assertEqual(len(specs),17);self.assertEqual(len(set(s['id'] for s in specs)),17)
  for s in specs[1:]:self.assertEqual([k for k in sensitivity.DEFAULTS if s['values'][k]!=sensitivity.DEFAULTS[k]],[s['parameter']])
 def test_unregistered_search_is_rejected(self):
  c=read_config(ROOT/'configs/experiments/parameter_sensitivity.yaml')
  for k,v in [('dataset','URBANNAV'),('model_selection',True),('neural_training',True),('support_quantile',.5)]:
   x=copy.deepcopy(c);x[k]=v
   with self.assertRaises(ValueError):sensitivity.validate(x)
 def test_invalid_parameter_values(self):
  for key,value in [('tau_s',0.),('tau_s',np.nan),('kappa',-.1),('eta',0.),('eta',1.1),('persistence_rows',1.5)]:
   v=dict(sensitivity.DEFAULTS);v[key]=value
   with self.assertRaises(ValueError):sensitivity.model_for(model(),v)
 def test_default_matches_existing_engine(self):
  p=fixture(220);m=model();p['bins'][:,::3]=0;p['inputs']['available'][:,10:14]=False;p['inputs']['z'][:,10:14]=np.nan;p['short_normalized'][:,70:74]=np.nan
  a=sensitivity.replay(p,m,3);b=run_gsd(p['inputs'],p['bins'],p['short_time'],p['long_normalized'],p['short_normalized'],m)
  for k in ('time_ns','alarm','available'):np.testing.assert_array_equal(a[k],b[k])
 def test_default_matches_original_policy(self):
  p=fixture(220);m=model();p['bins'][:,::3]=0
  cal=dict(default=dict(global_guard=m['global_guard'],moving_guard=m['moving_guard']),persistence_3=dict(support_cutoff=m['support_cutoff']))
  a=sensitivity.replay(p,m,3);b=policies.run(p['inputs'],p['bins'],p['short_time'],p['long_normalized'],p['short_normalized'],cal)
  for k in ('time_ns','alarm','available'):np.testing.assert_array_equal(a[k],b[k])
 def test_future_values_cannot_change_past(self):
  p=fixture(220);a=sensitivity.replay(p,model(),3);q=copy.deepcopy(p);q['inputs']['z'][:,25:]+=100.;q['long_normalized'][:,25:]*=10.;q['short_normalized'][:,125:]*=10.;b=sensitivity.replay(q,model(),3);before=a['time_ns']<125*10**9
  for k in ('alarm','available'):np.testing.assert_array_equal(a[k][:,before],b[k][:,before])
 def test_persistence_changes_actual_decisions(self):
  p=fixture(100,1);p['inputs']['z'][:]=-2.;p['short_normalized'][:]=.2;p['short_normalized'][0,20]=1.2
  self.assertTrue(sensitivity.replay(p,model(),1)['alarm'][0,20]);self.assertFalse(sensitivity.replay(p,model(),3)['alarm'].any());p['short_normalized'][0,20:23]=1.2;a=sensitivity.replay(p,model(),3);self.assertFalse(a['alarm'][0,20:22].any());self.assertTrue(a['alarm'][0,22])
 def test_missing_short_output_breaks_confirmation(self):
  p=fixture(100,1);p['inputs']['z'][:]=-2.;p['short_normalized'][:]=.2;p['short_normalized'][0,20:23]=[1.2,np.nan,1.2];self.assertFalse(sensitivity.replay(p,model(),3)['alarm'].any())
 def test_quality_floor_changes_decision(self):
  p=fixture(5,1);p['inputs']['z'][:]=3.25;p['inputs']['quality'][:]=0.;p['long_normalized'][:]=1.;p['short_normalized'][:]=.2;m=model();m.update(global_guard=.15,moving_guard=.15)
  self.assertFalse(sensitivity.replay(p,sensitivity.model_for(m,dict(sensitivity.DEFAULTS,eta=.25)),3)['alarm'].any());self.assertTrue(sensitivity.replay(p,sensitivity.model_for(m,dict(sensitivity.DEFAULTS,eta=.75)),3)['alarm'].any())
 def test_margin_changes_accumulation(self):
  p=fixture(220,1);p['inputs']['z'][:]=.3;p['inputs']['quality'][:]=1.;p['long_normalized'][:]=1.;p['short_normalized'][:]=.2;m=model();m.update(global_guard=.1,moving_guard=.1)
  self.assertTrue(sensitivity.replay(p,sensitivity.model_for(m,dict(sensitivity.DEFAULTS,kappa=0.)),3)['alarm'].any());self.assertFalse(sensitivity.replay(p,sensitivity.model_for(m,dict(sensitivity.DEFAULTS,kappa=.5)),3)['alarm'].any())
 def test_memory_changes_retained_evidence(self):
  from src.detection.gsd import QBAState
  result=[]
  for tau in (10.,60.):
   state=QBAState(1,dict(tau_s=tau,kappa=.25,eta=.5),np.inf)
   for t,z in [(0.,3.),(5.,.25),(10.,.25)]:s,_,_=state.update(t,[z],[True],[1.])
   result.append(float(s[0]))
  self.assertGreater(result[1],result[0])
 def test_fit_rejects_attack_population(self):
  with self.assertRaises(ValueError):sensitivity.calibrate(fixture(520,2),model(),dict(sensitivity.DEFAULTS,eta=.625))
 def test_default_calibration_matches_original(self):
  p=normal_fixture();m=model();np.testing.assert_allclose(sensitivity.normal_envelope(p['inputs'],m['accumulation']),policies.envelope(p['inputs'],m['accumulation']),atol=0,equal_nan=True)
  c=policies.calibration(p['inputs'],p['bins'],p['short_time'],p['short_normalized']);m.update(global_guard=c['default']['global_guard'],moving_guard=c['default']['moving_guard'],support_cutoff=c['persistence_3']['support_cutoff']);before=copy.deepcopy(m);a,r=sensitivity.calibrate(p,m,dict(sensitivity.DEFAULTS));self.assertEqual(m,before)
  for k in ('global_guard','moving_guard','support_cutoff'):self.assertEqual(a[k],m[k])
  self.assertTrue(r['default_anchored_to_verified_original_constants'])
 def test_all_normal_fits_preserve_guard_rule(self):
  p=normal_fixture();m=model()
  for spec in sensitivity.settings()[1:]:
   a,r=sensitivity.calibrate(p,m,spec['values']);self.assertEqual(a['long_guard'],m['long_guard']);self.assertEqual(a['short_guard'],m['short_guard']);self.assertTrue(r['FIT_only']);self.assertFalse(r['attack_or_evaluation_outcomes_used']);self.assertFalse(sensitivity.replay(p,a,spec['values']['persistence_rows'])['alarm'].any())
 def test_unmatched_short_clock_rejected(self):
  p=fixture(100);p['inputs']['time_ns']=p['inputs']['time_ns']+100
  with self.assertRaises(ValueError):sensitivity.replay(p,model(),3)
 def test_short_clock_gap_breaks_confirmation(self):
  p=fixture(100,1);p['inputs']['z'][:]=-2.;p['short_normalized'][:]=.2;p['short_normalized'][0,20:23]=1.2;p['short_time'][21:]+=3*10**9;p['inputs']['time_ns']=p['short_time'][::5];self.assertFalse(sensitivity.replay(p,model(),3)['alarm'].any())
 def test_shared_report_wait_for_every_setting(self):
  p=fixture(220);p['inputs']['z'][:]=4.;p['short_normalized'][:]=2.
  for spec in sensitivity.settings():
   tr=sensitivity.replay(p,sensitivity.model_for(model(),spec['values']),spec['values']['persistence_rows'])
   for alarm in tr['alarm']:self.assertTrue(np.all(np.diff(tr['time_ns'][alarm])>=60*10**9))
 def test_lossless_saved_decisions(self):
  p=fixture();p['short_normalized'][:,10:15]=np.nan;tr=sensitivity.replay(p,model(),3)
  with tempfile.TemporaryDirectory() as d:
   path=Path(d)/'a.npz';sensitivity.write_decision(path,tr,p['ids']);ids,x=load_decisions(path);np.testing.assert_array_equal(ids,p['ids'])
   for k in ('time_ns','alarm','available'):np.testing.assert_array_equal(x[k],tr[k])
 def test_main_entry_and_review_zip(self):
  from src.pipeline import run_project
  with tempfile.TemporaryDirectory() as d:
   r=Path(d)
   for folder in ('src','configs','tests'):shutil.copytree(ROOT/folder,r/folder,ignore=shutil.ignore_patterns('__pycache__'))
   shutil.copyfile(ROOT/'main.py',r/'main.py');(r/'data').mkdir();env=dict(warnings=[],requested_device_satisfied=True,selected_device='cpu',python={'version':'test'},packages={'selected':{'numpy':np.__version__,'torch':'not required'}})
   with patch('src.pipeline.audit_environment',return_value=env),patch('src.experiments.parameter_sensitivity.run_sensitivity',return_value=dict(parent_artifact={'scope':'dispatch test'},passed=True)) as worker:
    with contextlib.redirect_stdout(io.StringIO()),contextlib.redirect_stderr(io.StringIO()):code=run_project(r,[])
   self.assertEqual(code,0);self.assertEqual(worker.call_count,1);m=json.loads(next((r/'outputs').glob('*/run_manifest.json')).read_text());self.assertEqual(m['stage_number'],14);self.assertFalse(m['neural_training_run'])
   with zipfile.ZipFile(m['review_zip']) as z:self.assertIsNone(z.testzip());self.assertIn('run_manifest.json',z.namelist())

if __name__=='__main__':unittest.main()
