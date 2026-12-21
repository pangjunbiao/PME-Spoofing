"""Paired scale-protection / guarded-decision tests across both readout paths.

This is a within-backbone mechanism study, not an independent detector baseline
or a blind generalization claim. Only the missing ordinary-scale long CfC is
fitted; every comparison uses the same fixed seeds and original FIT-only labels.
"""
import io
import csv
import json
import shutil
import time
import unittest
from pathlib import Path
import numpy as np
from src.config import read_config
from src.data.texcup import child, read_csv, write_csv
from src.evaluation.metrics import case_metrics, summarize
from src.experiments import policies
from src.experiments.gsd_controls import save_decisions, load_decisions
from src.experiments.release_support import require, verify_parent, load_npz, save_npz, matrix_hash
from src.experiments.texcup_release import input_for, old_cases
from src.experiments.texcup_ablations import rebase_inputs, predict_long_bounded, load_ordinary_payload, indexed_artifacts
from src.models import readouts, backbone_transfer as cfc
from src.training.calibrate import load_frozen
from src.training.backbone_control import prepare_examples, fit_or_restore
from src.utils.provenance import sha256_file, write_json

NAME='TEX-CUP Effect Across Backbones'

def validate_registration(c):
    require(c['dataset']=='TEX_CUP_ONLY' and c['search_run'] is False and c['new_fits']==3,
            'Backbone study must retain its fixed TEX-CUP design')
    require(c['backbones']==['MLP','CFC'] and c['scales']==['ORDINARY','PROTECTED'] and
            c['decisions']==['STANDARD','GSD'] and c['seeds']==[17,29,43],
            'Registered backbone pairs or seeds changed')
    require(c['long_cfc_width']==16 and c['short_cfc_width']==23 and c['training_device']=='cpu',
            'This is not an architecture or device search')
    require(c['metrics']==['before5m','before10m','detected_180s','normal_alarms',
            'FA_per_hour','capped_mean_delay_180s'], 'Backbone metrics differ from main results')
    require([r['role'] for r in c['roles']]==['DEVELOPMENT_FIT','DEVELOPMENT_VALIDATION',
            'INSPECTED_CROSS_DAY_CHECK'], 'Role coverage changed')


def cells():
    return [(b,r,p) for b in ('MLP','CFC') for r,p in (
        ('ORDINARY','STANDARD'),('PROTECTED','STANDARD'),('ORDINARY','GSD'),('PROTECTED','GSD'))]


def key_for(b,r,p):
    return b+'__'+r+'__'+('DIRECT' if p=='STANDARD' else 'GSD')


def load_payload(root, config):
    folder=Path(root)/'models/frozen_backbone_reference'
    path=folder/'PROVENANCE.json'
    require(sha256_file(path)==config['cfc_payload_sha256'],'CfC payload identity differs')
    record=json.loads(path.read_text()); nets={'long':[],'short':[]}
    require(record['seeds']==[17,29,43] and record['trained_roles']==['DEVELOPMENT_FIT'] and
            record['held_selection'] is False,'CfC training provenance differs')
    for row in record['source_records']:
        require(sha256_file(child(folder,row['file']))==row['sha256'],'CfC fitting source record changed')
    for row in record['files']:
        p=child(folder,row['file']);require(not p.is_symlink() and sha256_file(p)==row['sha256'],
            'CfC model changed: '+row['file'])
        net=load_npz(p); path=row['path'];cfc.check_weights(net,7 if path=='long' else 13,16 if path=='long' else 23)
        require(sum(v.size for v in net.values())==row['parameters'],'CfC parameter count mismatch')
        nets[path].append(net)
    require(len(nets['long'])==len(nets['short'])==3,'Incomplete CfC ensembles')
    return nets,record


def load_short_features(parent,rid,ids,clock,audit,log):
    records=indexed_artifacts(parent)
    rows=sorted([v for k,v in records.items() if k.startswith('representations/full/'+rid+'__batch_')],key=lambda v:v['path'])
    require(len(rows)>0,'Missing indexed operational representations')
    features=[]; supported=[]; found=[]
    for row in rows:
        p=child(parent,row['path'])
        require(p.is_file() and not p.is_symlink(),
            'Restore the complete Learning output folder including representations/full/. '
            'Its compact REVIEW ZIP omits these arrays: '+str(p))
        require(p.stat().st_size==row['size_bytes'] and sha256_file(p)==row['sha256'],
                'Operational representation changed: '+row['path'])
        with np.load(str(p),allow_pickle=False) as z:
            require(np.array_equal(z['short_time_ns'],clock),'Short representation clock mismatch')
            found.extend(z['stream_ids'].tolist()); features.append(z['short_features']);supported.append(z['short_available'])
        audit.append(dict(path=row['path'],sha256=row['sha256'],bytes=row['size_bytes']))
    require(np.array_equal(np.asarray(found),ids),'Short representation stream order mismatch')
    x=np.concatenate(features);ok=np.concatenate(supported)
    require(x.shape==ok.shape+(13,) and ok.dtype==np.bool_ and np.isfinite(x).all(),
            'Malformed short physical representation')
    log('%s: verified short physical inputs for %d complete histories.',rid,len(ids))
    return x,ok


def long_inputs(data,transforms,original,ordinary):
    bins=data['PROTECTED__motion_bin']
    inp={r:rebase_inputs(input_for(data,r),bins,transforms[r],
        original['normal_transform'] if r=='PROTECTED' else ordinary['normal_transform'])
        for r in ('PROTECTED','ORDINARY')}
    require(np.array_equal(inp['PROTECTED']['available'],inp['ORDINARY']['available']),
        'The scale intervention changed physical support')
    return inp,bins


def score_role(root,parent,role,transforms,original,ordinary,nets,cfc_nets,cfc_ordinary,out,log,audit):
    data=load_npz(parent/'policy_inputs'/(role['role_id']+'.npz'));ids=data['stream_ids'];st=data['short_time_ns']
    require(len(ids)==385 and len(set(ids.tolist()))==385 and str(ids[0])==role['role_id'],
        'Expected one unique normal and 384 registered attack histories')
    inp,bins=long_inputs(data,transforms,original,ordinary)
    x,ok=load_short_features(parent,role['role_id'],ids,st,audit,log)
    raw={};timings=[]
    for b in ('MLP','CFC'):
        started=time.perf_counter()
        raw[b+'__SHORT']=(readouts.predict_short(nets['short'],x,ok) if b=='MLP'
            else cfc.predict_short(cfc_nets['short'],x,ok))
        timings.append(dict(role=role['role'],backbone=b,path='SHORT',seconds=time.perf_counter()-started,
            output_endpoints=int(ok.size),supported_endpoints=int(ok.sum()),device='CPU',dtype='float64'))
        log('%s: %s short readout completed; long readouts next.',role['role'],b)
        for r in ('ORDINARY','PROTECTED'):
            started=time.perf_counter()
            raw[b+'__'+r]=(predict_long_bounded(nets['long'] if r=='PROTECTED' else nets['ordinary'],inp[r],12)
                if b=='MLP' else cfc.predict_long(cfc_nets['long'] if r=='PROTECTED' else cfc_ordinary,inp[r],12))
            timings.append(dict(role=role['role'],backbone=b,path='LONG_'+r,seconds=time.perf_counter()-started,
                output_endpoints=int(inp[r]['z'].size),supported_endpoints=int(inp[r]['available'].sum()),device='CPU',dtype='float64'))
        log('%s: %s protected and ordinary readouts completed.',role['role'],b)
    path=out/'readouts'/(role['role']+'.npz')
    save_npz(path,dict(short_time_ns=st,long_time_ns=inp['PROTECTED']['time_ns'],stream_ids=ids,
        short_available=ok,**raw))
    return dict(ids=ids,st=st,inputs=inp,bins=bins,raw=raw,timings=timings)


def freeze(fit,original,config):
    result={}
    for b in ('MLP','CFC'):
        short_raw=fit['raw'][b+'__SHORT'];short_guard=policies.guard(short_raw[0],np.isfinite(short_raw[0]))
        expected=original['short_guard'] if b=='MLP' else config['expected_short_guard_cfc']
        require(np.isclose(short_guard,expected,rtol=2e-5,atol=1e-7),'Historical short readout FIT replay differs')
        if b=='MLP':short_guard=original['short_guard']
        result[b]={}
        for r in ('ORDINARY','PROTECTED'):
            raw=fit['raw'][b+'__'+r];inp=fit['inputs'][r]
            lg=policies.guard(raw[0],inp['available'][0])
            if r=='PROTECTED':
                expected=original['long_guard'] if b=='MLP' else config['expected_long_guard_cfc']
                require(np.isclose(lg,expected,rtol=2e-5,atol=1e-7),'Historical long readout FIT replay differs')
            normal={k:v if k=='time_ns' else v[:1] for k,v in inp.items()}
            cal=policies.calibration(normal,fit['bins'][:1],fit['st'],short_raw[:1]/short_guard)
            if b=='MLP' and r=='PROTECTED':
                lg=original['long_guard']
                cal['default'].update(global_guard=original['global_guard'],moving_guard=original['moving_guard'])
                cal['persistence_3']['support_cutoff']=original['support_cutoff']
            result[b][r]=dict(long_guard=lg,short_guard=short_guard,policy=cal,
                fitted_from='unique normal DEVELOPMENT_FIT only',held_outcomes_used=False)
    return result


def run_cells(prepared,cal):
    output={}
    for b,r,p in cells():
        c=cal[b][r];output[key_for(b,r,p)]=policies.run(prepared['inputs'][r],prepared['bins'],prepared['st'],
            prepared['raw'][b+'__'+r]/c['long_guard'],prepared['raw'][b+'__SHORT']/c['short_guard'],c['policy'],p)
    return output


def read_case_metadata(parent,role):
    allowed=('case_id','role_id','role','onset_group_id','family','nominal_plateau_rate_mps',
        'direction','protocol_onset_ns','onset_motion_proxy','deadline5m_ns','deadline10m_ns',
        'repetition','method')
    with (parent/'results/CASE_METRICS.csv').open(encoding='utf-8-sig',newline='') as stream:
        rows=[{k:r[k] for k in allowed} for r in csv.DictReader(stream)
              if r['role']==role and r['repetition']=='REPETITION_1' and r['method']=='PME_GSD_MLP']
    return old_cases(rows,role)


def evaluate_decisions(trace,ids,cases,deadlines,role,method):
    t=trace['time_ns'];lookup={str(v):i for i,v in enumerate(ids)};rows=[]
    require(len(cases)==384 and set(lookup)==set([str(ids[0])]+[c['case_id'] for c in cases]),'Case coverage changed')
    for case in cases:
        i=lookup[case['case_id']];prefix=t<=int(case['protocol_onset_ns'])
        for f in ('alarm','available'):
            require(np.array_equal(trace[f][i,prefix],trace[f][0,prefix]),'Pre-onset causal prefix differs')
        require(np.all(np.diff(t[trace['alarm'][i]])>=60_000_000_000),'Shared holdoff violated')
        rows.append(dict(method=method,**case_metrics(t,trace['alarm'][i],trace['available'][i],case,deadlines)))
    normal=int(trace['alarm'][0].sum());hours=(int(t[-1])-int(t[0]))/1e9/3600.
    metrics=[dict(method=method,**v) for v in summarize(rows,{role:normal},{role:hours})]
    return rows,metrics


def paired_effects(rows,summaries):
    result=[]
    edges=[('SCALE_WITH_DIRECT',('ORDINARY','STANDARD'),('PROTECTED','STANDARD')),
           ('SCALE_WITH_GSD',('ORDINARY','GSD'),('PROTECTED','GSD')),
           ('GSD_WITH_ORDINARY',('ORDINARY','STANDARD'),('ORDINARY','GSD')),
           ('GSD_WITH_PROTECTED',('PROTECTED','STANDARD'),('PROTECTED','GSD'))]
    for role in ('DEVELOPMENT_VALIDATION','INSPECTED_CROSS_DAY_CHECK'):
        for b in ('MLP','CFC'):
            for effect,left,right in edges:
                lk=key_for(b,*left);rk=key_for(b,*right)
                a={v['case_id']:v for v in rows if v['role']==role and v['method']==lk}
                d={v['case_id']:v for v in rows if v['role']==role and v['method']==rk}
                require(set(a)==set(d) and len(a)==384,'Unpaired backbone case comparison')
                sm={v['method']:v for v in summaries if v['role']==role and v['cohort']=='ALL'}
                for metric in ('before5m','before10m','detected_180s'):
                    gain=sum(d[k][metric] and not a[k][metric] for k in a)
                    loss=sum(a[k][metric] and not d[k][metric] for k in a)
                    result.append(dict(role=role,backbone=b,effect=effect,metric=metric,
                        left=lk,right=rk,cases=384,gained=gain,lost=loss,net=gain-loss,
                        normal_alarm_change=sm[rk]['normal_alarms']-sm[lk]['normal_alarms'],
                        delay_change_s=sm[rk]['capped_mean_delay_180s']-sm[lk]['capped_mean_delay_180s'],
                        independent_physical_trials=False))
    return result


def write_tables(out,summaries,parameters):
    plain=[]
    for role in ('DEVELOPMENT_VALIDATION','INSPECTED_CROSS_DAY_CHECK'):
        lines=['# Effect across backbones: '+role,'',
            '| Backbone | Residual scale | Decision | Before 5 m | Before 10 m | Within 180 s | Normal alarms | FA/h | Delay (s) |',
            '|---|---|---|---:|---:|---:|---:|---:|---:|']
        for b,r,p in cells():
            v=next(x for x in summaries if x['role']==role and x['method']==key_for(b,r,p) and x['cohort']=='ALL')
            row=dict(v,backbone=b,scale=r,decision='Direct' if p=='STANDARD' else 'GSD')
            plain.append(row)
            lines.append('| %s | %s | %s | %d/%d | %d/%d | %d/%d | %d | %.3f | %.2f |'%(
                b,r.title(),row['decision'],v['before5m'],v['cases'],v['before10m'],v['cases'],
                v['detected_180s'],v['cases'],v['normal_alarms'],v['FA_per_hour'],v['capped_mean_delay_180s']))
        lines+=['','Short physical features are retained in every cell; ordinary scaling does not remove all PME. '
            'Both long and short readouts use the named family. Each direct/GSD pair reuses exactly the same weights and neural guards. '
            'Delay averages all cases, assigning 180 s to misses and limiting later delays to 180 s. '
            'The two dates were inspected previously; they are not independent blind tests. No best seed or threshold is chosen from these results.','']
        path=out/'tables'/(role+'.md');path.parent.mkdir(parents=True,exist_ok=True);path.write_text('\n'.join(lines),encoding='utf-8')
    write_csv(out/'tables/BACKBONE_MAIN_TABLES.csv',plain)
    write_csv(out/'tables/MODEL_SIZE_AND_PRECISION.csv',parameters)
    tex=['% Effects of scale protection and GSD within each backbone.','\\begin{tabular}{lllrrrrrr}',
         '\\hline','Backbone & Scale & Decision & $<5$ m & $<10$ m & $\\le180$ s & FA & FA/h & Delay (s) \\\\', '\\hline']
    for role in ('DEVELOPMENT_VALIDATION','INSPECTED_CROSS_DAY_CHECK'):
        tex+=['\\multicolumn{9}{l}{'+role.replace('_',r'\_')+' ($384$ attacks)} \\\\']
        for v in [x for x in plain if x['role']==role]:
            tex.append('%s & %s & %s & %d & %d & %d & %d & %.3f & %.2f \\\\'%(v['backbone'],v['scale'].title(),v['decision'],v['before5m'],v['before10m'],v['detected_180s'],v['normal_alarms'],v['FA_per_hour'],v['capped_mean_delay_180s']))
    tex+=['\\hline','\\end{tabular}'];(out/'tables/BACKBONE_TABLES.tex').write_text('\n'.join(tex)+'\n')
    return plain


def make_figure(out,table):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(2,2,figsize=(10,6.4),sharex=True)
    colors=['#b8c7d1','#5b90af','#9ca47d','#25694e'];labels=['Ordinary / direct','Protected / direct','Ordinary / GSD','Protected / GSD']
    for col,role in enumerate(('DEVELOPMENT_VALIDATION','INSPECTED_CROSS_DAY_CHECK')):
        for bi,b in enumerate(('MLP','CFC')):
            rr=[v for v in table if v['role']==role and v['backbone']==b];xx=np.arange(4)+bi*5
            axes[0,col].bar(xx,[v['before5m'] for v in rr],color=colors)
            axes[1,col].bar(xx,[v['normal_alarms'] for v in rr],color=colors)
            for ax in axes[:,col]:
                ax.set_xticks([1.5,6.5],['MLP','CfC']);ax.spines['top'].set_visible(False);ax.spines['right'].set_visible(False)
            for i,v in enumerate(rr):
                axes[0,col].text(xx[i],v['before5m']+3,str(v['before5m']),ha='center',fontsize=8)
                axes[1,col].text(xx[i],v['normal_alarms']+.15,str(v['normal_alarms']),ha='center',fontsize=8)
        axes[0,col].set_title('9 May validation' if col==0 else '12 May inspected cross-day')
        axes[0,col].set_ylim(0,410);axes[1,col].set_ylim(bottom=0)
    maximum=max(v['normal_alarms'] for v in table)+2
    for ax in axes[1,:]:ax.set_ylim(0,max(2,maximum))
    axes[0,0].set_ylabel('Attacks detected before 5 m / 384');axes[1,0].set_ylabel('Normal alarms')
    from matplotlib.patches import Patch
    fig.legend([Patch(color=c) for c in colors],labels,loc='lower center',ncol=2,frameon=False)
    fig.tight_layout(rect=(0,.09,1,1));d=out/'figures';d.mkdir(exist_ok=True)
    fig.savefig(d/'BACKBONE_EFFECT.pdf',bbox_inches='tight');fig.savefig(d/'BACKBONE_EFFECT.png',dpi=180,bbox_inches='tight');plt.close(fig)


def run_backbone_tests(out):
    suite=unittest.TestSuite()
    for name in ('test_backbone_effect','test_gsd_validation','test_texcup_ablations','test_json_atomic_records',
                 'test_alarm_state_rules','test_budget_and_delay_metrics','test_information_boundary'):
        suite.addTests(unittest.defaultTestLoader.loadTestsFromName('tests.'+name))
    stream=io.StringIO();r=unittest.TextTestRunner(stream=stream,verbosity=2).run(suite)
    (out/'audit/backbone_tests.txt').write_text(stream.getvalue(),encoding='utf-8')
    record=dict(tests_run=r.testsRun,failures=len(r.failures),errors=len(r.errors),passed=r.wasSuccessful())
    write_json(out/'audit/backbone_tests.json',record);require(r.wasSuccessful(),'Backbone verification failed')
    return record


def run_backbone_effect(root,bundle,out,log):
    config=read_config(root/'configs/experiments/backbone_effect.yaml');validate_registration(config)
    write_json(out/'protocol/REGISTERED_BEFORE_FITTING.json',config)
    log('Activity 12: %s. MLP and CfC; eight fixed paired configurations. TEX-CUP only.',NAME)
    log('Reusing original MLP and protected long/physical short CfC weights. Only three ordinary-scale long CfC fits may run; no architecture search.')
    tests=run_backbone_tests(out)
    learning,parent_record=verify_parent(root,config['learning_parent'],log)
    ablations,ablation_record=verify_parent(root,config['ablation_parent'],log)
    require(json.loads((learning/'audit/LEARNING_SUMMARY.json').read_text())['passed'],'Learning parent failed')
    gsd_parent,gsd_record=verify_parent(root,config['gsd_parent'],log)
    fixed=read_config(root/'configs/method/frozen_reference.yaml');original,nets=load_frozen(root,fixed['payload_manifest_sha256'])
    ac=read_config(root/'configs/experiments/texcup_ablations.yaml');nets['ordinary'],ordinary=load_ordinary_payload(root,ac)
    cfc_nets,payload=load_payload(root,config)
    ledger=json.loads((learning/'calibration/FROZEN_BEFORE_ROLE_EVALUATION.json').read_text())
    require(ledger['held_results_used'] is False,'Held fitting in source ledger')
    transforms=ledger['normal_transforms'];audit=[]
    for folder in ('models/frozen_backbone_reference','models/frozen_ablation_reference'):
        for p in (root/folder).iterdir():
            if p.is_file():
                d=out/'code_snapshot'/folder/p.name;d.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(str(p),str(d))
    # FIT labels only: the other role labels are not passed into the fitter.
    fit_cases,deadlines=read_case_metadata(learning,'DEVELOPMENT_FIT')
    require(all(c['role']=='DEVELOPMENT_FIT' for c in fit_cases),'Non-FIT target passed to fitter')
    role=config['roles'][0];data=load_npz(learning/'policy_inputs'/(role['role_id']+'.npz'))
    inp,bins=long_inputs(data,transforms,original,ordinary)
    training,train_audit=prepare_examples(inp['ORDINARY'],data['stream_ids'],fit_cases,deadlines)
    write_csv(out/'fitting/TRAINING_CASE_AUDIT.csv',train_audit)
    cfc_ordinary,fit_meta,fit_identity=fit_or_restore(root,out,training,config,log)
    for net in cfc_ordinary:cfc.check_weights(net,7,16)
    del training,data,inp
    write_json(out/'fitting/CONTROL_TRAINING_PROVENANCE.json',dict(models=fit_meta,identity=fit_identity))
    fit=score_role(root,learning,role,transforms,original,ordinary,nets,cfc_nets,cfc_ordinary,out,log,audit)
    cal=freeze(fit,original,config)
    require(np.isclose(cal['MLP']['ORDINARY']['long_guard'],ordinary['historical_neural_guard'],
        rtol=2e-5,atol=1e-7),'Ordinary MLP normal guard differs from its historical recipe')
    lock=out/'calibration/FROZEN_BEFORE_EVALUATION.json'
    write_json(lock,dict(calibration=cal,labels_used='FIT only',held_outcomes_used=False,
        paired_policies_reuse_identical_weights=True,short_features='PHYSICAL_IN_ALL_CELLS'))
    lock_hash=sha256_file(lock);log('All readout and GSD guards frozen using normal FIT only; held scoring begins.')
    written=[];timings=[];regression=[]
    for role in config['roles']:
        prepared=fit if role['role']=='DEVELOPMENT_FIT' else score_role(root,learning,role,transforms,original,ordinary,nets,cfc_nets,cfc_ordinary,out,log,audit)
        timings+=prepared['timings'];results=run_cells(prepared,cal)
        mapping={'MLP__PROTECTED__GSD':'PME_GSD_FULL','MLP__PROTECTED__DIRECT':'DIRECT_READOUT_DECISIONS',
                 'MLP__ORDINARY__GSD':'PME_ORDINARY_SCALE'}
        for key,result in results.items():
            if key in mapping:
                source=load_npz(ablations/'traces'/role['role']/(mapping[key]+'.npz'))
                for f in ('time_ns','alarm','available'):
                    require(np.array_equal(source[f],result[f]),'Locked MLP ablation regression failed: '+role['role']+' '+key+' '+f)
                regression.append(dict(role=role['role'],method=key,passed=True))
            dest=out/'decisions'/role['role']/(key+'.npz');save_decisions(dest,result,prepared['ids'])
            written.append((role,key,dest))
        log('%s: all eight paired decision streams saved (385 histories each).',role['role'])
        require(sha256_file(lock)==lock_hash,'Calibration changed during held evaluation')
    # Score only after all fixed-policy decision histories have been saved.
    all_cases=[];summaries=[]
    for role,key,path in written:
        ids,trace=load_decisions(path);cases,deadlines=read_case_metadata(learning,role['role'])
        rows,metrics=evaluate_decisions(trace,ids,cases,deadlines,role['role'],key)
        all_cases+=rows;summaries+=metrics;v=next(x for x in metrics if x['cohort']=='ALL')
        log('%s | %s: before5m %d/%d; before10m %d/%d; within180s %d/%d; normal alarms %d; FA/h %.5f; delay %.2f s',
            role['role'],key,v['before5m'],v['cases'],v['before10m'],v['cases'],v['detected_180s'],v['cases'],
            v['normal_alarms'],v['FA_per_hour'],v['capped_mean_delay_180s'])
    require(len(all_cases)==9216 and len(regression)==9,'Backbone role/case coverage incomplete')
    write_csv(out/'results/CASE_METRICS.csv',all_cases);write_csv(out/'results/ROLE_COHORT_METRICS.csv',summaries)
    write_csv(out/'results/PAIRED_EFFECTS.csv',paired_effects(all_cases,summaries))
    write_csv(out/'audit/LOCKED_MLP_REGRESSION.csv',regression);write_csv(out/'results/INFERENCE_TIMING.csv',timings)
    write_json(out/'audit/REUSED_OPERATIONAL_INPUTS.json',audit)
    parameters=[]
    for b,path,ms in [('MLP','LONG',nets['long']),('MLP','SHORT',nets['short']),
                      ('CFC','LONG',cfc_nets['long']),('CFC','SHORT',cfc_nets['short'])]:
        count=sum(v.size for v in ms[0].values());parameters.append(dict(backbone=b,path=path,
            parameters_per_replica=count,replicas=3,ensemble_parameters=count*3,
            stored_numeric_tensor_bytes=sum(v.nbytes for n in ms for v in n.values()),
            float64_storage_equivalent_bytes=count*3*8,training_epochs=20 if path=='LONG' else 8,
            seeds='17;29;43',capacity_matched_across_backbones=False,paired_control_capacity_identical=True))
    table=write_tables(out,summaries,parameters);make_figure(out,table)
    summary=dict(stage_name=NAME,stage_number=12,passed=True,parent_artifact=parent_record,
        ablation_parent=ablation_record,gsd_parent=gsd_record,tests=tests,configurations=8,
        histories_per_configuration=1155,attack_records=9216,evaluation_attack_records=6144,
        neural_models_fitted=sum(not m['reused'] for m in fit_meta),neural_models_reused=15+sum(m['reused'] for m in fit_meta),
        ordinary_cfc_training=fit_identity,calibration_sha256=lock_hash,locked_MLP_regressions=9,
        dataset='TEX_CUP_ONLY',independent_blind_test=False,architecture_search=False,
        held_model_selection=False,backbone_paths_replaced=['LONG','SHORT'],
        scope='Within-backbone effects of protected residual scale and GSD; all cells retain PME geometry and short physics. '
              'Not a comparison to backbone-only detectors, a full removal of PME, or proof of arbitrary-backbone generality.')
    write_json(out/'audit/BACKBONE_EFFECT_SUMMARY.json',summary)
    (out/'REPORT.md').write_text(NAME+'\n\nEight configurations completed. Paper tables are in tables/. '
        'Both readouts were replaced for CfC. The three missing ordinary-scale long CfC models were fitted only on FIT; '
        'all other weights were reused. Direct and GSD share weights and neural guards within each representation. '
        'No held outcome selected an architecture, seed, epoch or guard. All favorable and unfavorable results are retained. '
        'This is retrospective evidence on two previously inspected TEX-CUP recordings; attack variants are correlated. '
        'Compare false alarms together with early counts and delay. No universal improvement or future false-alarm bound follows.\n',encoding='utf-8')
    return summary
