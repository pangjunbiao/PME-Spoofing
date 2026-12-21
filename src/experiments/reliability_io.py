"""Pinned, read-only evidence access and bounded-memory CSV filtering."""
import csv,json,hashlib,os,time,uuid,zipfile
from pathlib import Path
import numpy as np
from src.independent.io import Reviewed
from src.experiments.reliability_statistics import require

def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
    return h.hexdigest()

def write_json(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    temp=path.with_name(path.name+'.'+uuid.uuid4().hex+'.tmp')
    try:
        temp.write_text(json.dumps(value,indent=2,allow_nan=False)+'\n',encoding='utf-8')
        for attempt in range(7):
            try:os.replace(str(temp),str(path));return
            except PermissionError:
                if attempt==6:raise
                time.sleep(.05*(attempt+1))
    finally:
        if temp.exists():temp.unlink()

def write_csv(path,rows):
    require(bool(rows),'Refusing an empty evidence table: '+str(path))
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    fields=list(dict.fromkeys(k for r in rows for k in r))
    with path.open('w',newline='',encoding='utf-8-sig') as f:
        writer=csv.DictWriter(f,fieldnames=fields);writer.writeheader();writer.writerows(rows)

def read_rows(parent,name,keep=lambda r:True):
    with parent.file(name,'OFFLINE_RELIABILITY_ANALYSIS').open(encoding='utf-8-sig',newline='') as f:
        return [r for r in csv.DictReader(f) if keep(r)]

def copy_evidence(parent,name,out,target=None):
    import shutil
    target=Path(out)/(target or ('appendix/'+name));target.parent.mkdir(parents=True,exist_ok=True)
    shutil.copyfile(parent.file(name,'SUPPORTING_FROZEN_EVIDENCE'),target)

def unpack(a):
    shape=tuple(int(x) for x in a['shape']);t=a['time_ns']
    require(shape==(len(a['stream_ids']),len(t)),'Packed decisions have invalid shape')
    return dict(time_ns=t,stream_ids=a['stream_ids'],
        alarm=np.unpackbits(a['alarm_bits'],axis=1,count=shape[1],bitorder='little').astype(bool),
        available=np.unpackbits(a['available_bits'],axis=1,count=shape[1],bitorder='little').astype(bool))

def label(name):
    if name.startswith('FRESH__REPETITION_'):return 'Fresh ensemble '+name.rsplit('_',1)[-1]
    names={'MLP__PROTECTED__GSD':'MLP / Protected / GSD','DIRECT':'Single-window','CUSUM':'CUSUM',
           'EWMA':'EWMA','SR':'Shiryaev-Roberts','MLP':'Standalone MLP','CFC':'Standalone CfC',
           'GUARD__GSD':'Corroborated guard','GUARD__GSD_ALWAYS_GLOBAL':'Always global guard',
           'GUARD__GSD_CONTEXT_ONLY':'Context-only guard','ABLATION__PME_ORDINARY_SCALE':'Ordinary scale',
           'ABLATION__LONG_ONLY':'Long only','ABLATION__SHORT_ONLY':'Short only',
           'ABLATION__DIRECT_READOUT_DECISIONS':'Direct decisions'}
    return names.get(name,name.replace('__',' / ').replace('CFC','CfC').replace('ORDINARY','Ordinary').replace('PROTECTED','Protected').replace('DIRECT','Direct'))

def metric_table(path,rows):
    write_csv(Path(path).with_suffix('.csv'),rows)
    lines=['| Recording | Configuration | Before 5 m | Before 10 m | Within 180 s | Normal alarms | FA/h | Mean delay (s) |',
           '|---|---|---:|---:|---:|---:|---:|---:|']
    for r in rows:
        lines.append('| %s | %s | %d/%d | %d/%d | %d/%d | %d | %.3f | %.2f |' %(
            '9 May validation' if r['role']=='DEVELOPMENT_VALIDATION' else '12 May inspected cross-day',
            'Selected PME-GSD' if r.get('fit_type')=='Selected existing checkpoint' else label(r['configuration']),
            r['before5m'],r['cases'],r['before10m'],r['cases'],r['within180s'],r['cases'],
            r['normal_alarms'],r['FA_per_hour'],r['mean_delay_s']))
    lines+=['','Misses/late detections receive 180 s in mean delay. Shared recordings across methods/fits do not add independent exposure.','']
    Path(path).with_suffix('.md').write_text('\n'.join(lines),encoding='utf-8')

def package(out):
    out=Path(out);files=sorted(p for p in out.rglob('*') if p.is_file() and 'review' not in p.relative_to(out).parts)
    manifest=out/'review/package_manifest.json'
    write_json(manifest,dict(files=[dict(path=p.relative_to(out).as_posix(),size_bytes=p.stat().st_size,sha256=sha(p)) for p in files]))
    archive=out/'review'/(out.name+'_REVIEW.zip')
    with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED) as z:
        for p in files+[manifest]:z.write(p,p.relative_to(out).as_posix())
    with zipfile.ZipFile(archive) as z:
        require(z.testzip() is None,'Review ZIP CRC failed')
        for r in json.loads(manifest.read_text())['files']:
            require(hashlib.sha256(z.read(r['path'])).hexdigest()==r['sha256'],'Review ZIP hash differs')
    return archive
