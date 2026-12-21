
import sys, os, json, csv, shutil, tempfile, hashlib, gc
from pathlib import Path
from importlib.metadata import version
import numpy as np
import torch
from src.config import read_config
from src.independent.io import Reviewed, npz, read_csv, load_texcup_native, validate_gnss, positions
from src.independent import navigation as nav, statistics as stats, networks, runner
from tools.texcup_matched_neural.reference import networks as mn, statistics as ms
from tools.texcup_matched_neural import evaluation as me

workspace, original, base = map(Path,sys.argv[1:4])
device = ('cuda:0' if torch.cuda.is_available() else 'cpu') if sys.argv[4]=='auto' else sys.argv[4]
roles = ('DEVELOPMENT_VALIDATION','INSPECTED_CROSS_DAY_CHECK')
labels = ('DEVELOPMENT','CROSS_DAY')
standard = ('CUSUM','EWMA','SR','DIRECT','MLP','CFC')
expected = {
'DEVELOPMENT_VALIDATION': [[53,77,154,0,'0.00','131.44'],[16,35,128,0,'0.00','149.61'],[41,66,171,0,'0.00','134.88'],[19,30,105,0,'0.00','153.11'],[2,15,62,0,'0.00','170.31'],[130,191,323,0,'0.00','79.87'],[56,74,86,1,'2.53','147.93'],[66,84,141,0,'0.00','139.94']],
'INSPECTED_CROSS_DAY_CHECK': [[4,11,62,1,'0.69','160.80'],[6,61,173,7,'4.86','144.65'],[0,0,63,1,'0.69','172.56'],[23,91,188,4,'2.78','134.09'],[23,36,62,5,'3.47','163.38'],[80,157,304,9,'6.25','100.22'],[0,12,62,2,'1.39','168.08'],[34,58,99,1,'0.69','155.48']]}
ledger = {}
checks = []
cases_total = 0
def require(c,m):
    if not c: raise RuntimeError(m)
def sha(p):
    h=hashlib.sha256()
    with open(p,'rb') as f:
        for b in iter(lambda:f.read(1048576),b''): h.update(b)
    return h.hexdigest()
def dump(p,obj):
    p.write_text(json.dumps(obj,indent=2,default=str),encoding='utf-8')
def stage_file(p,digest,size):
    rel=p.relative_to(original)
    dest=workspace/rel
    require(p.is_file() and not p.is_symlink() and p.stat().st_size==size and sha(p)==digest,'Invalid original input: '+str(rel))
    require(workspace.resolve() in dest.resolve().parents and not dest.is_symlink(),'Unsafe private path')
    if not dest.exists():
        dest.parent.mkdir(parents=True,exist_ok=True)
        fd,tmp=tempfile.mkstemp(prefix='g_',dir=str(dest.parent)); os.close(fd); tmp=Path(tmp)
        try:
            shutil.copyfile(p,tmp)
            require(tmp.stat().st_size==size and sha(tmp)==digest,'Input copy failed')
            require(not dest.exists(),'Private destination collision')
            os.rename(tmp,dest)
        finally:
            if tmp.exists():tmp.unlink()
    require(dest.is_file() and dest.stat().st_size==size and sha(dest)==digest,'Private input mismatch: '+str(rel))
    ledger[rel.as_posix()]={'sha256':digest,'bytes':size}
    return dest
def frozen(parent,name):
    p=parent.file(name); entry=parent.entries[name]
    return stage_file(p,entry['sha256'],entry['size_bytes'])
def read_frozen(parent,name):
    return json.loads(frozen(parent,name).read_text(encoding='utf-8-sig'))
def archived(parent,name):
    if name in parent.entries:return parent.file(name,'HISTORICAL_COMPARISON_ONLY')
    entry=next((r for r in parent.json('review/archive_scope.json')['omitted_inference_array_files'] if r['path']==name),None)
    require(entry is not None,'Unbound historical archive: '+name)
    p=parent.folder/name
    require(p.is_file() and not p.is_symlink() and p.stat().st_size==entry['size_bytes'] and sha(p)==entry['sha256'],'Historical archive identity differs: '+name)
    return p
def compare_trace(parent,name,trace,ids):
    p=archived(parent,name)
    with np.load(p,allow_pickle=False) as old:
        details={k:bool(np.array_equal(old[k],v)) for k,v in [('time_ns',trace['time_ns']),('stream_ids',ids),('available',trace['available']),('alarm',trace['alarm'])]}
    return details
def key(m):
    return [int(m[k]) for k in ('before5m','before10m','detected_180s','normal_alarms')]+[format(float(m[k]),'.2f') for k in ('FA_per_hour','capped_mean_delay_180s')]
def log(*a):print(*a,flush=True)
def main():
    global cases_total
    require(version('ncps')=='1.0.1','Use original ncps==1.0.1 environment')
    require(not device.startswith('cuda') or torch.cuda.is_available(),'CUDA unavailable')
    log('Device:',device,'torch',torch.__version__,'numpy',np.__version__)
    env=dict(device=device,torch=torch.__version__,numpy=np.__version__,ncps=version('ncps'),python=sys.version)
    dump(base/'ENVIRONMENT.json',env)
    cfg=read_config(workspace/'configs/experiments/independent_detectors.yaml')
    mc=json.loads((workspace/'tools/texcup_matched_neural/protocol.json').read_text())
    recipe=read_config(workspace/'configs/attacks/existing_v1.yaml')['protocol']
    mr=json.loads((workspace/'tools/texcup_matched_neural/attack_recipe.json').read_text())['protocol']
    foundation=Reviewed(original,cfg['foundation'],log)
    v2=Reviewed(original,cfg['accepted_baseline_parent'],log)
    v3=Reviewed(original,dict(run_id='INDEPENDENT_DETECTOR_COMPARISONS_20261203T024442593778Z_f98843',manifest_sha256='347d0ff4107cd4babfe6676378d9693ec64ef1832f831684d5ac5ea72fca85a9',package_manifest_sha256='3b5ec2ea6754f9d04be0cb156bd410d56e8e08ecf2da93e671c67a7d406dba5b'),log)
    match=Reviewed(original,dict(run_id='TEXCUP_MATCHED_NEURAL_R2_20261209T232319086350Z_53b2a5',manifest_sha256='8de0c8a33fd40215f640bc5fd16de2eb56e34443efeb8149659e75b7b35c8e7d',package_manifest_sha256='68c3b1b34c711252c3309cf18ac150dbc697783633d70624386616628bf51586'),log)
    for p in (foundation,v2,v3,match):
        for n in ('run_manifest.json','review/package_manifest.json'):
            pp=p.folder/n
            stage_file(pp,sha(pp),pp.stat().st_size)
    cal=read_frozen(v2,'calibration/PHYSICAL_CALIBRATION.json')
    classical=read_frozen(v2,'calibration/SELECTED_CLASSICAL_MODELS.json')
    combined=read_frozen(v3,'calibration/BASELINE_CALIBRATION.json')
    require(classical==combined['classical'],'V2 classical calibration differs from V3')
    ncfg=read_frozen(v3,'protocol/FROZEN_BEFORE_CROSS_DAY.json')['config']['neural']
    sc=read_frozen(v3,'calibration/NEURAL_TRAINING_SCALER.json')
    msc=read_frozen(match,'calibration/NEURAL_TRAINING_SCALER.json')
    chosen=read_frozen(match,'protocol/FROZEN_BEFORE_CROSS_DAY.json')['selected']
    # Confirm the representation is identical to the historical independent definition.
    snapshot=read_frozen(v2,'audit/source_snapshot.json')
    rec=next(r for r in snapshot if r['path']=='src/independent/navigation.py')
    require(sha(workspace/'src/independent/navigation.py')==rec['sha256'],'Navigation source changed since V2')
    require(sha(workspace/'tools/texcup_matched_neural/reference/navigation.py')==rec['sha256'],'Matched feature definition differs')
    models={}
    for family, parent, records, mod, nc in [('STANDARD',v3,combined['neural'],networks,ncfg),('MATCHED',match,chosen,mn,mc['neural'])]:
        for method in ('MLP','CFC'):
            record=records[method]
            require([int(m['seed']) for m in record['members']]==list(nc['ensemble_seeds']),'Ensemble seed order differs')
            ms0=[]
            for m in record['members']:
                p=frozen(parent,'baselines/models/'+method+'/'+m['checkpoint'])
                require(sha(p)==m['sha256'],'Checkpoint binding differs')
                ms0.append(mod.load_model(p,method,len(nav.FEATURE_NAMES),record['profile'],device,nc['dropout']))
            models[family,method]=ms0
    binding=read_csv(frozen(foundation,'audit/benchmark_source_files.csv'))
    bench=original/'data/benchmarks/TEXCUP_PVT_ATTACK_DATASET_V1_20261125T224301_463253Z_d60004'
    def asset(name):
        r=next(x for x in binding if x['file']==name)
        return stage_file(bench/name,r['sha256'],int(r['bytes']))
    raw=read_csv(asset('metadata/case_manifest.csv'))
    require(len(raw)==1152 and len({r['case_id'] for r in raw})==1152,'Case manifest changed')
    roles_table=read_csv(frozen(foundation,'foundation/role_support.csv'))
    hist={}
    for fam,p in [('STANDARD',v3),('MATCHED',match)]:
        hist[fam]={(r['role'],r['method']):r for r in p.csv('results/PRIMARY_ROLE_METRICS.csv','HISTORICAL_COMPARISON_ONLY') if r['cohort']=='ALL'}
    for role,label in zip(roles,labels):
        r=next(r for r in roles_table if r['role']==role)
        rid=r['role_id']; day='day_2019_05_09' if role==roles[0] else 'day_2019_05_12'
        allowed=('case_id','role_id','role','onset_group_id','family','nominal_plateau_rate_mps','direction','protocol_onset_ns','onset_motion_proxy')
        cc=[{k:r[k] for k in allowed if k in r} for r in raw if r['role_id']==rid]
        require(len(cc)==384,'Expected 384 cases')
        g=validate_gnss(npz(frozen(foundation,'foundation/operational/RTK/normal/'+rid+'.npz')))
        imu=load_texcup_native(asset('common/IMU/'+day+'/IMU_native.npz'))
        d=dict(dataset='TEX_CUP',role=role,role_id=rid,g=g,cases=cc)
        d['cases'],deadline=runner.as_cases(d,recipe)
        dm=dict(d,cases=cc)
        md=me.attach_deadlines(dm,mr)
        ids=np.asarray(['NORMAL']+[c['case_id'] for c in d['cases']])
        log('Regenerating physical evidence and all 385 histories:',role)
        rep=nav.residuals(g,nav.physical(g,imu,cal),positions(g,d['cases'],recipe),cal['settings'])
        del imu; gc.collect()
        # Compare regenerated features, never use old feature values to create decisions.
        featurepath=archived(v2,'inference/full/FEATURES/'+label+'.npz')
        with np.load(featurepath,allow_pickle=False) as old:
            feature_check={k:bool(np.array_equal(rep[k],old[k],equal_nan=True)) for k in ('time_ns','available','history_supported')}
            oldf=old['features']; newf=rep['features']
            feature_check['features_close']=all(bool(np.allclose(newf[j:j+16],oldf[j:j+16],rtol=1e-5,atol=1e-6,equal_nan=True)) for j in range(0,len(newf),16))
            del oldf,newf
        require(all(feature_check.values()),'Regenerated independent representation differs: '+role+' '+str(feature_check))
        log('Independent features verified:',feature_check)
        for i,(family,method) in enumerate([('STANDARD',m) for m in standard]+[('MATCHED',m) for m in ('MLP','CFC')]):
            log('Running',role,family,method)
            if method in stats.METHODS:
                model=classical[method]
                trace=stats.run(nav.statistical_input(rep,model['whitener']),method,model['parameter'],model['persistence'],model['guard'])
                parent=v2
            elif family=='STANDARD':
                c=combined['neural'][method]
                score=networks.predict(rep,sc,models[family,method],c['profile'],ncfg,device)
                trace=stats.trace(rep['time_ns'],score,c['guard']);parent=v3
            else:
                c=chosen[method]
                score=mn.predict(rep,msc,models[family,method],c['profile'],mc['neural'],device)
                trace=ms.trace(rep['time_ns'],score,c['guard'],wait_s=60.);parent=match
            if family=='STANDARD':
                rr,mm,_=runner.evaluate_trace(base,method,'STANDALONE_NEURAL' if method in ('MLP','CFC') else 'FIXED_STATISTICAL',trace,d,deadline,recipe,False)
                path='inference/full/'+method+'/'+label+'.npz'
            else:
                rr,mm,_=me.evaluate_trace(base,method,'MATCHED_EARLY_POSITIVE',trace,dm,md,mr,save=False)
                path='inference/'+role+'/'+method+'.npz'
            m=next(r for r in mm if r['cohort']=='ALL')
            require(len(rr)==384 and int(m['cases'])==384,'Case denominator differs')
            calculated=key(m); target=expected[role][i]; historical=key(hist[family][role,method])
            flags=compare_trace(parent,path,trace,ids)
            rec=dict(family=family,role=role,method=method,calculated=calculated,paper=target,historical=historical,paper_match=calculated==target,historical_match=calculated==historical,trace_checks=flags,case_records=len(rr),feature_checks=feature_check)
            checks.append(rec);cases_total+=len(rr)
            dump(base/'CHECKS.json',checks)
            name=base/(family+'_'+label+'_'+method+'_CASES.csv')
            with name.open('w',encoding='utf-8',newline='') as f:
                w=csv.DictWriter(f,fieldnames=list(rr[0]));w.writeheader();w.writerows(rr)
            log(calculated,'PAPER MATCH' if rec['paper_match'] else 'PAPER DIFFERENT','TRACE',flags)
            del trace,rr,mm
        del rep;gc.collect()
    require(len(checks)==16 and cases_total==6144,'Incomplete verification')
    require(all(r['paper_match'] and r['historical_match'] and all(r['trace_checks'].values()) for r in checks),'Numerical or exact decision trace mismatch; do not release')
    for rel,info in ledger.items():
        p=workspace/rel;require(p.stat().st_size==info['bytes'] and sha(p)==info['sha256'],'Staged input changed: '+rel)
try:
    main()
finally:
    dump(base/'INPUTS.json',ledger)
    dump(base/'CHECKS.json',checks)
    dump(base/'CHILD_SUMMARY.json',dict(rows=len(checks),paper_matches=sum(r['paper_match'] for r in checks),historical_matches=sum(r['historical_match'] for r in checks),full_trace_matches=sum(all(r['trace_checks'].values()) for r in checks),case_records=cases_total))
