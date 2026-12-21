"""Physical identities, causality, positive controls and selection boundaries."""
import copy,json,tempfile,unittest
from pathlib import Path
from unittest.mock import patch
import numpy as np
from src.config import read_config,load_configuration
from src.independent import navigation as nav,statistics as stats,networks
from src.independent.io import validate_imu,validate_gnss,Reviewed,displacement,positions
from src.independent.runner import independence_check,model_job,normal_only
ROOT=Path(__file__).resolve().parents[1];CONFIG=read_config(ROOT/'configs/experiments/independent_detectors.yaml');RECIPE=read_config(ROOT/'configs/attacks/existing_v1.yaml')['protocol']


def fixture(n=301,acc=.02):
    t=np.arange(n,dtype=float);q=np.rint(t*1e9).astype(np.int64);p=np.c_[3*t+.5*acc*t*t,np.zeros(n)];g=dict(time_ns=q,position_EN_m=p,usable=np.ones(n,bool),position_scale_m=np.full(n,.02));a=np.tile([acc,0.],(n,1));A=a*t[:,None];M=a*(t*t/2)[:,None];phys=dict(time_ns=q,t=t,body=np.tile([acc,0.,0.,9.80665,0.,1.],(n,1)),acceleration_local=a,velocity_integral=A,moment_integral=M,direction_integral=np.c_[t,np.zeros(n)],segment=np.zeros(n,int),available=np.r_[False,np.ones(n-1,bool)])
    return g,phys,copy.deepcopy(CONFIG['physical'])


def rep_fixture():
    g,ph,s=fixture();p=np.stack([g['position_EN_m'].copy() for _ in range(3)]);t=ph['t'];p[1,:,0]+=.15*np.maximum(t-120,0);p[2,:,1]+=.1*np.maximum(t-120,0);r=nav.residuals(g,ph,p,s);cases=[dict(case_id='a'+str(i),protocol_onset_ns=120_000_000_000,deadline5m_ns=170_000_000_000) for i in range(2)];return r,cases


def monitor(z):
    z=np.asarray(z,float).reshape(1,-1,2);return dict(time_ns=np.arange(z.shape[1],dtype=np.int64)*1_000_000_000,innovation=z,available=np.ones(z.shape[:2],bool))


class PhysicalAndCausalityTests(unittest.TestCase):
    def test_imu_ordering_rejected(self):
        with self.assertRaises(ValueError):validate_imu([1,1],np.zeros((2,3)),np.zeros((2,3)),[1,1])
    def test_nonfinite_sensor_is_missing(self):
        f=np.zeros((2,3));f[1,0]=np.nan;self.assertEqual(validate_imu([1,2],f,np.zeros((2,3)),[1,1])['valid'].tolist(),[True,False])
    def test_bad_receiver_scale_rejected(self):
        g,_,_=fixture();g['position_scale_m'][0]=0
        with self.assertRaises(ValueError):validate_gnss(g)
    def test_basis_is_horizontal_orthonormal(self):
        up=nav.unit([.1,.2,9.8]);b=nav.sensor_basis(up);np.testing.assert_allclose(up@b,0,atol=1e-14);np.testing.assert_allclose(b.T@b,np.eye(2),atol=1e-14)
    def test_constant_acceleration_secant_correction(self):
        g,ph,s=fixture();r=nav.residuals(g,ph,g['position_EN_m'][None],s)
        for v in r['groups'].values():np.testing.assert_allclose(v['raw'][v['available']],0,atol=1e-10)
    def test_constant_velocity_identity(self):
        g,ph,s=fixture(acc=0);r=nav.residuals(g,ph,g['position_EN_m'][None],s)
        for v in r['groups'].values():np.testing.assert_allclose(v['raw'][v['available']],0,atol=1e-10)
    def test_constant_turn_course_consistency(self):
        g,ph,s=fixture();t=ph['t'];rate=.04;speed=3.;v=speed*np.c_[np.cos(rate*t),np.sin(rate*t)];p=np.c_[speed*np.sin(rate*t)/rate,speed*(1-np.cos(rate*t))/rate];g['position_EN_m']=p;ph['velocity_integral']=v-v[0];ph['moment_integral']=t[:,None]*v-p;ph['direction_integral']=p/speed;r=nav.residuals(g,ph,p[None],s)
        for obj in r['groups'].values():np.testing.assert_allclose(obj['course'][obj['course_available']],0,atol=1e-10)
    def test_gnss_future_cannot_change_prefix(self):
        g,ph,s=fixture();p=g['position_EN_m'][None].copy();a=nav.residuals(g,ph,p,s);p[:,200:,1]+=90;b=nav.residuals(g,ph,p,s);np.testing.assert_array_equal(a['features'][:,:200],b['features'][:,:200])
    def test_physical_future_cannot_change_prefix(self):
        g,ph,s=fixture();p=g['position_EN_m'][None].copy();a=nav.residuals(g,ph,p,s);ph['velocity_integral'][200:]+=100;ph['moment_integral'][200:]+=999;b=nav.residuals(g,ph,p,s);np.testing.assert_array_equal(a['features'][:,:200],b['features'][:,:200])
    def test_stream_states_are_separate(self):
        r,_=rep_fixture();g,ph,s=fixture();one=nav.residuals(g,ph,g['position_EN_m'][None],s);np.testing.assert_array_equal(r['features'][0],one['features'][0])
    def test_missing_gnss_breaks_secant(self):
        g,ph,s=fixture();g['usable'][100]=False;r=nav.residuals(g,ph,g['position_EN_m'][None],s);self.assertFalse(r['history_supported'][0,100]);self.assertFalse(r['history_supported'][0,101])
    def test_segment_gap_breaks_long_residual(self):
        g,ph,s=fixture();ph['segment'][100:]=1;r=nav.residuals(g,ph,g['position_EN_m'][None],s);self.assertFalse(r['groups']['60']['available'][0,140]);self.assertTrue(r['groups']['60']['available'][0,164])
    def native(self):
        g,_,s=fixture(3);q=np.arange(0,2.01,.01);f=np.tile([0.,0.,9.80665],(len(q),1));imu=validate_imu(np.rint(q*1e9).astype(np.int64),f,np.zeros_like(f),np.ones(len(q),bool));cal=dict(up_sensor=[0,0,1],gyro_bias_radps=[0,0,0]);return g,imu,cal,s
    def test_native_integral_is_causal(self):
        g,a,c,s=self.native();x=nav.intervals(g,a,c,s);a['force_mps2'][a['time_ns']>1_000_000_000,0]=100;y=nav.intervals(g,a,c,s);np.testing.assert_array_equal(x['values'][:2],y['values'][:2]);self.assertEqual(x['available'].tolist(),[False,True,True])
    def test_old_native_hold_is_not_extended(self):
        g,a,c,s=self.native();keep=(a['time_ns']<400_000_000)|(a['time_ns']>600_000_000);a={k:v[keep] for k,v in a.items()};x=nav.intervals(g,a,c,s);self.assertFalse(x['available'][1]);self.assertTrue(x['available'][2])
    def test_feature_channels_have_no_labels(self):
        self.assertEqual(len(nav.FEATURE_NAMES),56);self.assertFalse(any('reference' in n or 'onset' in n for n in nav.FEATURE_NAMES))
    def test_whitener_ignores_attacked_streams(self):
        r,_=rep_fixture();w=nav.fit_whitener(r,'15','joint',False);r['groups']['15']['raw'][1:]+=999;self.assertEqual(w,nav.fit_whitener(r,'15','joint',False))


class ClassicalTests(unittest.TestCase):
    def test_direct_mean_energy(self):
        s,_=stats.statistic(monitor([[3,4]]),'DIRECT',1);self.assertEqual(s[0,0],12.5)
    def test_cusum_signed_chart(self):
        s,_=stats.statistic(monitor([[2,0],[2,0],[0,0]]),'CUSUM',1);np.testing.assert_allclose(s[0],[1.5,3,2.5])
    def test_ewma_recursion(self):
        s,_=stats.statistic(monitor([[2,0],[0,0]]),'EWMA',.5);np.testing.assert_allclose(s[0],[1,.5])
    def test_sr_variance_likelihood(self):
        s,_=stats.statistic(monitor([[2,0],[2,0]]),'SR',2);r=np.exp(1-np.log(2));np.testing.assert_allclose(s[0],[np.log1p(r),np.log1p((1+r)*r)])
    def test_cusum_own_reset(self):
        s,c=stats.statistic(monitor([[2,0],[2,0]]),'CUSUM',1,threshold=1);np.testing.assert_allclose(s[0],[1.5,1.5]);self.assertTrue(c.all())
    def test_support_gap_clears_chart(self):
        r=monitor([[2,0],[2,0]]);r['time_ns'][1]=10_000_000_000;s,_=stats.statistic(r,'CUSUM',1);np.testing.assert_allclose(s[0],[1.5,1.5])
    def test_confirmation_rejects_isolated_crossing(self):
        t=np.arange(5,dtype=np.int64)*1_000_000_000;x=np.array([[0.,2,0,2,2]]);p=stats.confirmed(x,np.ones_like(x,bool),t,3);self.assertFalse(np.any(p>1))
    def test_confirmation_missing_is_unavailable(self):
        t=np.arange(3,dtype=np.int64)*1_000_000_000;x=np.ones((1,3))*2;p=stats.confirmed(x,np.array([[True,False,True]]),t,3);self.assertTrue(np.isnan(p).all())
    def test_shared_reports_deduplicate(self):
        t=np.arange(121,dtype=np.int64)*1_000_000_000;x=np.ones((1,121),bool);np.testing.assert_array_equal(np.where(stats.reports(t,x)[0])[0],[0,60,120])
    def test_guard_val_normal_maximum(self):
        t=np.arange(3601,dtype=np.int64)*1_000_000_000;x=np.sin(np.arange(len(t)))**2;v=x+2;h,r=stats.normal_guard(t,x,t,v,2);self.assertGreater(h,v.max());self.assertEqual(r['FIT_event_budget'],2)
    def test_guard_block_budget_and_reset_envelope(self):
        t=np.arange(3601,dtype=np.int64)*1_000_000_000;r=monitor(np.c_[np.sin(np.arange(len(t))*.02)*2,np.zeros(len(t))]);s,_=stats.statistic(r,'CUSUM',.5);h,record=stats.normal_guard(t,s[0],t,np.zeros(len(t)),2);actual=stats.run(r,'CUSUM',.5,1,h);self.assertLessEqual(actual['alarm'].sum(),record['FIT_event_budget'])
    def test_working_parameter_validation(self):
        for kind,p in [('EWMA',1.1),('SR',1),('CUSUM',0)]:
            with self.assertRaises(ValueError):stats.statistic(monitor([[0,0]]),kind,p)
    def test_gradual_positive_control_all_families(self):
        r,_=rep_fixture();w=nav.fit_whitener(r,'15','joint',False);z=nav.statistical_input(r,w)
        for kind,p in [('DIRECT',1),('CUSUM',.5),('EWMA',.15),('SR',1.5)]:
            s,_=stats.statistic(z,kind,p,3);h,_=stats.normal_guard(r['time_ns'],s[0],r['time_ns'],s[0],2);tr=stats.run(z,kind,p,3,h);self.assertFalse(tr['alarm'][0].any());i=np.flatnonzero(tr['alarm'][1]);self.assertTrue(len(i));self.assertLess(tr['time_ns'][i[0]],153_000_000_000)


class NeuralAndProtocolTests(unittest.TestCase):
    def test_early_only_balanced_unique_normal(self):
        r,c=rep_fixture();ix,y,w,_,p=networks.training_examples(r,c,16,8);v=r['time_ns'][ix[y==1,1]];self.assertTrue(np.all((v>120e9)&(v<170e9)));self.assertTrue(np.all(ix[y==0,0]==0));self.assertAlmostEqual(float(w[y==0].sum()/w.sum()),.5,places=5)
    def test_case_positive_mass_is_equal(self):
        r,c=rep_fixture();c[1]['deadline5m_ns']=145_000_000_000;ix,y,w,_,_=networks.training_examples(r,c,16,8);self.assertAlmostEqual(float(w[ix[:,0]==1].sum()),float(w[ix[:,0]==2].sum()),places=4)
    def test_scaler_excludes_late_attack_rows(self):
        r,c=rep_fixture();a=networks.fit_scaler(r,c);r['features'][1:,200:]+=9999;self.assertEqual(a,networks.fit_scaler(r,c))
    def test_history_gap_and_padding(self):
        r,_=rep_fixture();r['time_ns'][150:]+=10_000_000_000;s,ok=networks.history_bounds(r,16,8);self.assertEqual(s[150],150);self.assertFalse(ok[0,150]);h=networks.batch_histories(r['features'],np.array([[0,3]]),s,16);np.testing.assert_array_equal(h[0,:12],0)
    def test_checkpoint_roundtrip_both_families(self):
        import torch
        torch.set_num_threads(1);profile=dict(history_rows=8,hidden_width=4)
        for kind in ('MLP','CFC'):
            model=networks.make_model(kind,48,4,history=8).eval();x=torch.randn(3,8,48)
            with tempfile.TemporaryDirectory() as tmp:
                p=Path(tmp)/'m.npz';networks.save_model(p,model);m=networks.load_model(p,kind,48,profile,'cpu')
                with torch.no_grad():self.assertTrue(torch.equal(model(x),m(x)))
    def test_actual_fit_validation_checkpoint_and_prediction(self):
        r,c=rep_fixture();scaler=networks.fit_scaler(r,c);cfg=dict(CONFIG['neural'],max_epochs=1,validation_every=1,prediction_batch_size=64);profile=dict(history_rows=8,hidden_width=4)
        for kind in ('MLP','CFC'):
            with tempfile.TemporaryDirectory() as tmp:
                m,rec=networks.fit(kind,r,c,r,c,scaler,profile,cfg,17,Path(tmp)/'m.npz','cpu',lambda *a:None);a,seed=networks.predict(r,scaler,[m],profile,cfg,'cpu',True);self.assertEqual(rec['best_epoch'],1);self.assertEqual(seed.shape[0],1);self.assertTrue(np.isfinite(a).any());self.assertTrue(np.all(a[np.isfinite(a)]>=0))
    def test_fixed_epoch_members_need_no_validation(self):
        r,c=rep_fixture();scaler=networks.fit_scaler(r,c);cfg=dict(CONFIG['neural'],max_epochs=1);profile=dict(history_rows=8,hidden_width=4)
        with tempfile.TemporaryDirectory() as tmp:
            _,rec=networks.fit('MLP',r,c,None,None,scaler,profile,cfg,29,Path(tmp)/'m.npz','cpu',lambda *a:None,1);self.assertIsNone(rec['validation_population']);self.assertIsNone(rec['best_validation_loss'])
    def test_v1_checkpoint_not_reused(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);folder=root/'outputs/INDEPENDENT_DETECTOR_COMPARISONS_OLD/baselines/search/MLP';folder.mkdir(parents=True);(folder/'H8_W4_seed17_COMPLETE.json').write_text(json.dumps(dict(signature='same',version='INDEPENDENT_V1')))
            with patch('src.independent.runner.networks.fit',side_effect=RuntimeError('fresh fitting')):
                with self.assertRaisesRegex(RuntimeError,'fresh fitting'):model_job(root,root/'outputs/NEW','MLP',dict(history_rows=8,hidden_width=4),17,None,None,None,None,None,CONFIG,'same','cpu',lambda *a:None)
    def test_parent_identity_rejected_if_unpinned(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/'outputs/r';p.mkdir(parents=True);(p/'run_manifest.json').write_text('{}')
            with self.assertRaises(ValueError):Reviewed(Path(tmp),dict(run_id='r',manifest_sha256='0'*64,package_manifest_sha256='0'*64),lambda *a:None)
    def test_no_proposed_dependencies(self):self.assertTrue(independence_check(ROOT)['passed'])
    def test_named_stage_and_role_contract(self):
        c=load_configuration(ROOT,ROOT/'configs/project.yaml',stage_override='independent_detector_comparisons');self.assertEqual(c['project']['stage'],'independent_detector_comparisons');self.assertEqual(CONFIG['selection_role'],'DEVELOPMENT_VALIDATION');self.assertEqual(CONFIG['check_role'],'INSPECTED_CROSS_DAY_CHECK');self.assertEqual(CONFIG['methods'],list(stats.METHODS)+['MLP','CFC'])
    def test_attack_generator_matches_protocol(self):
        from src.data.attack_profiles import distance
        age=np.arange(-2,240,.25)
        for family in ('SMOOTH_RAMP','SMOOTH_RATE_CHANGE','LINEAR_RAMP_CONTROL'):np.testing.assert_allclose(displacement(age,family,.05,RECIPE),distance(age,family,.05,RECIPE),atol=1e-12)
    def test_injection_preserves_preonset(self):
        g,_,_=fixture();c=[dict(protocol_onset_ns=120_000_000_000,family='SMOOTH_RAMP',nominal_plateau_rate_mps=.05,direction='EAST')];p=positions(g,c,RECIPE);np.testing.assert_array_equal(p[0,:121],p[1,:121]);self.assertGreater(p[1,-1,0]-p[0,-1,0],0)
    def test_unavailable_attack_is_retained(self):
        from src.evaluation.release_metrics import evaluate,deadlines_for
        t=np.arange(301,dtype=np.int64)*1_000_000_000;c=dict(case_id='c',role='HELD_EVALUATION',role_id='held',onset_group_id='g',protocol_onset_ns=10_000_000_000,family='SMOOTH_RAMP',nominal_plateau_rate_mps=.05,direction='EAST');v=np.full((2,len(t)),np.nan);tr=dict(time_ns=t,score=v,ranking_score_pre_shared_holdoff=v,alarm=np.zeros_like(v,bool),available=np.zeros_like(v,bool))
        with tempfile.TemporaryDirectory() as tmp:rr,mm,_=evaluate(Path(tmp),'TEST','m','g','r',tr,np.array(['NORMAL','c']),[c],deadlines_for([c],RECIPE),RECIPE,save=False)
        self.assertEqual(mm[0]['cases'],1);self.assertEqual(rr[0]['capped_delay_180s'],180)

if __name__=='__main__':unittest.main()

class StandardV3Tests(unittest.TestCase):
    def test_training_180_includes_late_positive_rows(self):
        r,c=rep_fixture();ix,y,w,_,pop=networks.training_examples(r,c,16,8,'180s');t=r['time_ns'][ix[y==1,1]];self.assertTrue(np.any(t>170e9));self.assertTrue(np.all(t<300e9));self.assertEqual(pop['positive_window'],'180s')
    def test_cfc_elapsed_seconds_and_padding(self):
        r,_=rep_fixture();s,_=networks.history_bounds(r,8,4);dt=networks.batch_elapsed(r['time_ns'],np.array([[0,3]]),s,8);np.testing.assert_array_equal(dt[0,:4],0);np.testing.assert_array_equal(dt[0,4:],1)
    def test_neural_guard_has_safe_normal_envelope(self):
        from src.independent.runner import guard_candidates
        t=np.arange(301,dtype=np.int64)*1_000_000_000;f=np.linspace(0,1,301);v=f*2;cc=guard_candidates(t,f,t,v,CONFIG['neural']);c=next(r for r in cc if r['rule']=='NORMAL_ENVELOPE');self.assertTrue(c['eligible']);self.assertEqual(c['validation_normal_alarms'],0);self.assertEqual(c['FIT_normal_alarms'],0)
    def test_guard_budget_rejects_busy_normal_history(self):
        from src.independent.runner import guard_candidates
        t=np.arange(3601,dtype=np.int64)*1_000_000_000;x=np.abs(np.sin(np.arange(len(t))*.05));cc=guard_candidates(t,x,t,x,CONFIG['neural']);self.assertTrue(any(not c['eligible'] for c in cc));self.assertTrue(all(c['FIT_normal_alarms']<=5 and c['validation_normal_alarms']<=5 for c in cc if c['eligible']))
    def test_checkpoint_bank_keeps_all_declared_epochs(self):
        r,c=rep_fixture();cfg=dict(CONFIG['neural'],max_epochs=2,checkpoint_epochs=[1,2],prediction_batch_size=64);sc=networks.fit_scaler(r,c,8,'180s');profile=dict(history_rows=8,hidden_width=4)
        for kind in ('MLP','CFC'):
            with tempfile.TemporaryDirectory() as tmp:
                _,rec=networks.fit(kind,r,c,r,c,sc,profile,cfg,17,Path(tmp)/'m.npz','cpu',lambda *a:None);self.assertEqual([x['epoch'] for x in rec['checkpoint_bank']],[1,2]);self.assertTrue(all((Path(tmp)/x['checkpoint']).is_file() for x in rec['checkpoint_bank']))
    def test_180_count_and_delay_are_distinct_table_fields(self):
        from src.independent.report import count_row
        x=count_row(dict(method='MLP',role='DEVELOPMENT_VALIDATION',cases=384,before5m=20,before10m=40,detected_180s=100,normal_alarms=1,normal_hours=.4,FA_per_hour=2.5,capped_mean_delay_180s=140),'TEST');self.assertEqual(x['detected180_detected_total'],'100/384');self.assertEqual(x['capped_mean_delay_180s'],140)
    def test_legacy_delay_was_already_limited(self):
        from src.evaluation.metrics import case_metrics
        t=np.arange(401,dtype=np.int64)*1_000_000_000;c=dict(case_id='c',role='DEVELOPMENT_VALIDATION',role_id='r',onset_group_id='o',family='LINEAR_RAMP_CONTROL',direction='EAST',protocol_onset_ns=10_000_000_000,nominal_plateau_rate_mps=.05);alarm=np.zeros(len(t),bool);alarm[200]=True;d={('c',5):110_000_000_000,('c',10):210_000_000_000};r=case_metrics(t,alarm,np.ones(len(t),bool),c,d);self.assertFalse(r['detected_180s']);self.assertTrue(r['before10m']);self.assertEqual(r['capped_delay_180s'],180)
    def test_reused_string_booleans_are_not_truthy_false(self):
        from src.independent.runner import coerce_cases
        x=coerce_cases([dict(before5m='False',before10m='True',detected_180s='False',capped_delay_180s='180.0',full_followup_delay_s='')])[0];self.assertIs(x['before5m'],False);self.assertIs(x['before10m'],True);self.assertIsNone(x['full_followup_delay_s'])
    def test_single_window_table_name(self):
        from src.independent.report import LABELS
        self.assertEqual(LABELS['DIRECT'],'Single-window');self.assertNotIn('GRU',LABELS);self.assertNotIn('LSTM',LABELS)
    def test_only_new_neural_families_requested(self):
        self.assertEqual(CONFIG['methods'][-2:],['MLP','CFC']);self.assertEqual(CONFIG['neural']['positive_window'],'180s');self.assertEqual(CONFIG['neural']['checkpoint_epochs'],[1,5,10,20,40])

class CfCTimingCompatibilityTests(unittest.TestCase):
    def test_unit_times_match_official_cfc(self):
        import torch
        m=networks.make_model('CFC',5,4,history=8).eval();x=torch.randn(7,8,5)
        with torch.no_grad():torch.testing.assert_close(m(x),m(x,torch.ones(7,8)))
    def test_cfc_time_batch_does_not_depend_on_hidden_width(self):
        import torch
        m=networks.make_model('CFC',5,4,history=8).eval()
        for b in (1,3,7):
            with torch.no_grad():self.assertEqual(tuple(m(torch.randn(b,8,5),torch.ones(b,8)).shape),(b,))

class FrozenFeatureCacheTests(unittest.TestCase):
    def test_cache_identity_and_tamper_rejection(self):
        from src.independent.io import load_cached_features,sha
        from types import SimpleNamespace
        with tempfile.TemporaryDirectory() as tmp:
            folder=Path(tmp);p=folder/'inference/full/FEATURES/FIT.npz';p.parent.mkdir(parents=True);t=np.arange(5,dtype=np.int64)*1_000_000_000;np.savez(p,time_ns=t,features=np.zeros((3,5,56),np.float32),available=np.ones((3,5),bool),history_supported=np.ones((3,5),bool));entry=dict(path='inference/full/FEATURES/FIT.npz',size_bytes=p.stat().st_size,sha256=sha(p));source=dict(path='src/independent/navigation.py',sha256=sha(ROOT/'src/independent/navigation.py'));parent=SimpleNamespace(folder=folder,used=[],json=lambda n:{'omitted_inference_array_files':[entry]} if n=='review/archive_scope.json' else [source]);dataset=dict(role='DEVELOPMENT_FIT',cases=[{},{}],g=dict(time_ns=t));r=load_cached_features(ROOT,parent,dataset,lambda *a:None);self.assertEqual(r['features'].shape,(3,5,56));p.write_bytes(p.read_bytes()+b'x')
            with self.assertRaisesRegex(ValueError,'missing/changed'):load_cached_features(ROOT,parent,dataset,lambda *a:None)
    def test_feature_definition_mismatch_rejected(self):
        from src.independent.io import load_cached_features,sha
        from types import SimpleNamespace
        with tempfile.TemporaryDirectory() as tmp:
            folder=Path(tmp);p=folder/'inference/full/FEATURES/FIT.npz';p.parent.mkdir(parents=True);np.savez(p,a=[1]);entry=dict(path='inference/full/FEATURES/FIT.npz',size_bytes=p.stat().st_size,sha256=sha(p));parent=SimpleNamespace(folder=folder,used=[],json=lambda n:{'omitted_inference_array_files':[entry]} if n=='review/archive_scope.json' else [dict(path='src/independent/navigation.py',sha256='0'*64)])
            with self.assertRaisesRegex(ValueError,'definition differs'):load_cached_features(ROOT,parent,dict(role='DEVELOPMENT_FIT'),lambda *a:None)

class SelectionScaleTests(unittest.TestCase):
    def test_model_choice_does_not_rank_by_raw_guard_units(self):
        from src.independent.runner import architecture_key
        ck=dict(validation_loss=.4,parameters=100,epoch=5);a=(-20,-40,-80,90.,0,-1.);b=(-20,-40,-80,90.,0,-1000.);self.assertEqual(architecture_key(a,ck),architecture_key(b,ck))
