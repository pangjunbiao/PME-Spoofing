"""Pinned read-only sensor/protocol access; no proposed representations/models."""
import csv,hashlib,json
from pathlib import Path,PureWindowsPath
import numpy as np

def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
    return h.hexdigest()

def read_csv(path):
    with Path(path).open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))

def npz(path):
    with np.load(path,allow_pickle=False) as z:return {k:z[k] for k in z.files}

class Reviewed:
    def __init__(self,root,pin,log):
        self.folder=Path(root)/'outputs'/pin['run_id'];self.used=[]
        for name,key in [('run_manifest.json','manifest_sha256'),('review/package_manifest.json','package_manifest_sha256')]:
            p=self.folder/name
            if not p.is_file() or p.is_symlink() or sha(p)!=pin[key]:raise ValueError('Accepted input identity differs: '+str(p))
        self.run=json.loads((self.folder/'run_manifest.json').read_text(encoding='utf-8'))
        if self.run['exit_code'] not in pin.get('accepted_exit_codes',[0]):raise ValueError('Accepted input status differs')
        rows=json.loads((self.folder/'review/package_manifest.json').read_text(encoding='utf-8'))['files'];self.entries={r['path']:r for r in rows}
        if len(self.entries)!=len(rows):raise ValueError('Duplicate reviewed artifact path')
        self.record=dict(pin,used_artifacts=self.used);log('Accepted parent identity verified: %s',pin['run_id'])
    def file(self,name,purpose='SENSOR_OR_PROTOCOL'):
        rel=Path(name)
        if rel.is_absolute() or '..' in rel.parts or '\\' in name:raise ValueError('Unsafe reviewed input path')
        row=self.entries.get(name);p=self.folder/rel
        if row is None or not p.is_file() or p.is_symlink():raise ValueError('Required reviewed artifact missing: '+str(p))
        if p.stat().st_size!=row['size_bytes'] or sha(p)!=row['sha256']:raise ValueError('Reviewed artifact changed: '+str(p))
        if not any(x['path']==name for x in self.used):self.used.append(dict(path=name,sha256=row['sha256'],purpose=purpose))
        return p
    def json(self,name,purpose='SENSOR_OR_PROTOCOL'):return json.loads(self.file(name,purpose).read_text(encoding='utf-8'))
    def csv(self,name,purpose='SENSOR_OR_PROTOCOL'):return read_csv(self.file(name,purpose))
    def arrays(self,name):return npz(self.file(name))

def validate_imu(t,force,gyro,valid):
    t=np.asarray(t,np.int64);force=np.asarray(force,float);gyro=np.asarray(gyro,float);valid=np.asarray(valid,bool).copy()
    if t.ndim!=1 or not len(t) or not np.all(np.diff(t)>0):raise ValueError('Independent IMU clock is not ordered')
    if force.shape!=(len(t),3) or gyro.shape!=force.shape or valid.shape!=t.shape:raise ValueError('Independent IMU shape mismatch')
    valid&=np.isfinite(force).all(1)&np.isfinite(gyro).all(1);return dict(time_ns=t,force_mps2=force,gyro_radps=gyro,valid=valid)

def load_texcup_native(path):
    a=npz(path);raw=a['raw_numeric_fields']
    if raw.shape[1]!=9:raise ValueError('Expected original nine native IMU fields')
    return validate_imu(a['time_utc_ns'],raw[:,3:6],raw[:,6:9],(a['row_flags']&31)==0)

def find_texcup_imu(root,foundation,data_config):
    rows=[r for r in foundation.csv('audit/benchmark_source_files.csv') if r['file'].endswith('/IMU_native.npz')]
    if len(rows)!=2:raise ValueError('Two accepted native IMU bindings required')
    name=PureWindowsPath(foundation.json('audit/source_locations.json')['benchmark']).name;candidates=[Path(root)/'data/benchmarks'/name];configured=data_config['locations'].get('benchmark')
    if configured:candidates.insert(0,Path(configured) if Path(configured).is_absolute() else Path(root)/configured)
    result={};ledger=[]
    for row in rows:
        hits=[p/row['file'] for p in candidates if (p/row['file']).is_file()];hits=[p for p in hits if p.stat().st_size==int(row['bytes']) and sha(p)==row['sha256']]
        if not hits:raise ValueError('Verified raw TEX-CUP IMU missing/changed: '+row['file']+'; accepted identities were not relaxed')
        day=Path(row['file']).parent.name;result[day]=load_texcup_native(hits[0]);ledger.append(dict(day=day,file=str(hits[0]),sha256=row['sha256'],kind='RAW_IMU_NUMERIC_FIELDS'))
    return result,ledger

def validate_gnss(g):
    t=g['time_ns'];n=len(t)
    if t.dtype!=np.int64 or not np.all(np.diff(t)>0):raise ValueError('GNSS ordering differs')
    if g['position_EN_m'].shape!=(n,2) or g['usable'].shape!=(n,):raise ValueError('GNSS shape mismatch')
    if not np.isfinite(g['position_EN_m'][g['usable']]).all():raise ValueError('Supported GNSS values must be finite')
    s=np.asarray(g['position_scale_m'])
    if s.shape!=(n,) or not np.all(np.isfinite(s[g['usable']])&(s[g['usable']]>0)):raise ValueError('Receiver scale must be positive and finite')
    return g

def displacement(age,family,rate,recipe):
    age=np.asarray(age,float)
    def smooth(a,r):
        x=np.clip(a/r,0,1);return np.where(a<=0,0.,np.where(a>=r,a-r/2,r*(x*x*x-.5*x*x*x*x)))
    if family=='LINEAR_RAMP_CONTROL':d=np.maximum(age,0)
    else:
        d=smooth(age,float(recipe['ramp_up_s']))
        if family=='SMOOTH_RATE_CHANGE':d+=(float(recipe['rate_change_multiplier'])-1)*smooth(age-float(recipe['rate_change_start_s']),float(recipe['rate_change_transition_s']))
        elif family!='SMOOTH_RAMP':raise ValueError('Unknown attack family')
    return float(rate)*d

def positions(g,cases,recipe):
    p=np.broadcast_to(g['position_EN_m'],(len(cases)+1,)+g['position_EN_m'].shape).copy()
    for i,c in enumerate(cases,1):
        age=(g['time_ns']-int(c['protocol_onset_ns']))/1e9;amount=displacement(age,c['family'],c['nominal_plateau_rate_mps'],recipe);p[i]+=amount[:,None]*np.asarray(recipe['directions_EN'][c['direction']]);pre=g['time_ns']<=int(c['protocol_onset_ns'])
        if not np.array_equal(p[i,pre],p[0,pre],equal_nan=True):raise ValueError('Injection changed a pre-onset observation')
    return p

def benchmark_file(root,foundation,relative):
    locations=foundation.json('audit/source_locations.json');name=PureWindowsPath(locations['benchmark']).name;candidates=[Path(locations['benchmark']),Path(root)/'data/benchmarks'/name];record=next(r for r in foundation.csv('audit/benchmark_source_files.csv') if r['file']==relative)
    for b in candidates:
        p=b/relative
        if p.is_file() and p.stat().st_size==int(record['bytes']) and sha(p)==record['sha256']:return p,record
    raise ValueError('Accepted benchmark file missing/changed: '+relative)

def load_inputs(root,config,log):
    foundation=Reviewed(root,config['foundation'],log);parent=Reviewed(root,config['accepted_baseline_parent'],log);selected=Reviewed(root,config['selected_method_parent'],log)
    summary=parent.json('audit/COMPETITIVE_BASELINE_SUMMARY.json');independence=parent.json('audit/BASELINE_INDEPENDENCE.json')
    if not independence['passed'] or independence['proposed_modules_or_weights_used']:raise ValueError('Parent feature source is not independent')
    if summary['version']!='COMPETITIVE_BASELINES_V2' or not summary['passed']:raise ValueError('Accepted V2 baseline parent is not complete')
    benchmark,record=benchmark_file(root,foundation,'metadata/case_manifest.csv');raw=read_csv(benchmark);allowed=('case_id','role_id','role','onset_group_id','family','nominal_plateau_rate_mps','direction','protocol_onset_ns','onset_motion_proxy');cases=[{k:r[k] for k in allowed if k in r} for r in raw]
    if len(cases)!=1152 or len({r['case_id'] for r in cases})!=1152:raise ValueError('Pinned TEX-CUP recipes differ')
    datasets=[]
    for row in foundation.csv('foundation/role_support.csv'):
        rid=row['role_id'];g=validate_gnss(foundation.arrays('foundation/operational/RTK/normal/'+rid+'.npz'));cc=[r for r in cases if r['role_id']==rid]
        if len(cc)!=384:raise ValueError('Expected 384 cases in '+rid)
        datasets.append(dict(dataset='TEX_CUP',role=row['role'],role_id=rid,g=g,cases=cc))
    return datasets,dict(foundation=foundation,parent=parent,selected=selected),[dict(file=str(benchmark),sha256=record['sha256'],kind='ORIGINAL_CASE_RECIPES_ONLY')]


def load_cached_features(root,parent,dataset,log):
    role=dataset['role'];label={'DEVELOPMENT_FIT':'FIT','DEVELOPMENT_VALIDATION':'DEVELOPMENT','INSPECTED_CROSS_DAY_CHECK':'CROSS_DAY'}[role];name='inference/full/FEATURES/'+label+'.npz';scope=parent.json('review/archive_scope.json');entry=next((r for r in scope['omitted_inference_array_files'] if r['path']==name),None);p=parent.folder/name
    if entry is None or not p.is_file() or p.is_symlink() or p.stat().st_size!=entry['size_bytes'] or sha(p)!=entry['sha256']:raise ValueError('Accepted independent V2 feature cache missing/changed: '+str(p))
    code=next(r for r in parent.json('audit/source_snapshot.json') if r['path']=='src/independent/navigation.py')
    if sha(Path(root)/'src/independent/navigation.py')!=code['sha256']:raise ValueError('Independent feature definition differs from accepted V2')
    with np.load(p,allow_pickle=False) as z:rep={k:z[k] for k in ('time_ns','features','available','history_supported')}
    expected=(len(dataset['cases'])+1,len(dataset['g']['time_ns']),56)
    if rep['features'].shape!=expected or not np.array_equal(rep['time_ns'],dataset['g']['time_ns']):raise ValueError('Cached independent feature schema differs')
    if not np.isfinite(rep['features'][rep['history_supported']]).all():raise ValueError('Nonfinite supported independent features')
    parent.used.append(dict(path=name,sha256=entry['sha256'],purpose='HASH_VERIFIED_INDEPENDENT_V2_FEATURE_CACHE'))
    log('Reused %s independent feature cache; no physical integration or fitting repeated.',role);return rep
