"""Source binding, result validation and self-contained review archives."""
import csv,hashlib,json,logging,os,shutil,sys,traceback,uuid,zipfile
import platform
from datetime import datetime,timezone
from pathlib import Path
import numpy as np
from .layout import output_root, candidate_runs

PARAMS=dict(tau_s=30.,kappa=.25,eta=.5,persistence_rows=2)
ROLES=('DEVELOPMENT_VALIDATION','INSPECTED_CROSS_DAY_CHECK')
EXPECTED={ROLES[0]:(158,266,345,0,58.91949183377604),ROLES[1]:(175,236,321,0,69.31684768595834)}
PREFIXES=dict(pme='TEX-CUP_SUPP_PME_VALIDATION_R2_',paired='TEX-CUP_SUPP_PAIRED_SCALES_R2_',
              factorial='TEX-CUP_SUPP_READOUT_FACTORIAL_R2_',intervals='TEX-CUP_SUPP_COMPONENT_INTERVALS_R2_',
              cost='TEX-CUP_SUPP_DECISION_COST_R2_')

def require(ok,msg):
    if not bool(ok):raise ValueError(msg)
def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
    return h.hexdigest()
def js(path):return json.loads(Path(path).read_text(encoding='utf-8-sig'))
def atomic(path,data):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    temp=path.with_name('.'+path.name+'.'+uuid.uuid4().hex+'.tmp')
    try:temp.write_bytes(data);os.replace(str(temp),str(path))
    finally:
        if temp.exists():temp.unlink()
def json_out(path,data):atomic(path,(json.dumps(data,indent=2,allow_nan=False)+'\n').encode('utf-8'))
def read_csv(path):
    with Path(path).open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def write_csv(path,rows,fields=None):
    import io
    require(bool(rows) or fields,'Empty CSV needs an explicit schema')
    fields=list(fields) if fields else list(dict.fromkeys(k for r in rows for k in r))
    s=io.StringIO(newline='');w=csv.DictWriter(s,fieldnames=fields);w.writeheader();w.writerows(rows)
    atomic(path,s.getvalue().encode('utf-8-sig'))
def boolean(v):
    if v is True or v=='True':return True
    if v is False or v=='False':return False
    raise ValueError('Invalid Boolean: '+str(v))

def verify_cases(rows,summary=None):
    require(len(rows)==384 and len({r['case_id'] for r in rows})==384,'Expected all 384 unique attacks')
    groups={r['onset_group_id'] for r in rows}
    require(len(groups)==8 and all(sum(r['onset_group_id']==g for r in rows)==48 for g in groups),'Incomplete onset groups')
    for r in rows:
        first=int(r['first_post_onset_alarm_ns']) if r['first_post_onset_alarm_ns'] not in ('',None) else None
        onset=int(r['protocol_onset_ns']);delay=(first-onset)/1e9 if first is not None else None
        require(first is None or first>onset,'First reported event must be strictly post-onset')
        require(boolean(r['detected_180s'])==(delay is not None and delay<=180.),'180-s decision differs')
        require(abs(float(r['capped_delay_180s'])-(min(delay,180.) if delay is not None else 180.))<1e-8,'Capped delay differs')
        for m in (5,10):require(boolean(r['before%dm'%m])==(first is not None and first<int(r['deadline%dm_ns'%m])),'Displacement deadline differs')
    if summary:
        for k in ('before5m','before10m','detected_180s'):require(sum(boolean(r[k]) for r in rows)==int(summary[k]),'Count differs: '+k)
        require(abs(np.mean([float(r['capped_delay_180s']) for r in rows])-float(summary['capped_mean_delay_180s']))<1e-8,'Mean delay differs')
        require(abs(int(summary['normal_alarms'])/float(summary['normal_hours'])-float(summary['FA_per_hour']))<1e-9,'FA/h exposure differs')

def reference(rows):
    for role in ROLES:
        candidates=[r for r in rows if r['role']==role]
        require(len(candidates)==1,'One selected reference per role is required')
        r=candidates[0];e=EXPECTED[role]
        require(tuple(int(r[k]) for k in ('before5m','before10m','detected_180s','normal_alarms'))==e[:4],'Official r=2 reference counts differ')
        require(abs(float(r['capped_mean_delay_180s'])-e[4])<1e-8,'Official r=2 reference delay differs')

class Source:
    """Only bytes listed in a completed run's content index are accepted."""
    def __init__(self,folder,r2=True):
        self.folder=Path(folder).resolve();self.used={};self.compact=False
        if (self.folder/'run_manifest.json').is_file():
            self.manifest=js(self.folder/'run_manifest.json')
            require(self.manifest.get('exit_code')==0,'Source run did not complete')
            if r2:require(self.manifest.get('parameters')==PARAMS,'Source configuration is not finalized r=2')
            indexes=[self.folder/'audit/REVIEW_CONTENTS.json',self.folder/'review/package_manifest.json']
        elif (self.folder/'audit/SAVED_RESULT_VALIDATION.json').is_file():
            self.compact=True;v=js(self.folder/'audit/SAVED_RESULT_VALIDATION.json');self.manifest=v['source_run']
            require(v['status']=='PASSED' and self.manifest['exit_code']==0,'Compact mechanism audit did not pass')
            if r2:require(self.manifest['parameters']==PARAMS,'Compact source is not r=2')
            indexes=[self.folder/'CONTENTS_SHA256.json']
        else:raise ValueError('No completed indexed run at '+str(self.folder))
        index=next((p for p in indexes if p.is_file()),None);require(index is not None,'Source content index is missing')
        rows=js(index)['files'];self.index=index;self.entries={r['path']:r for r in rows}
        require(len(rows)==len(self.entries),'Duplicate source artifact paths')
        self.file('audit/SAVED_RESULT_VALIDATION.json' if self.compact else 'run_manifest.json')
    def file(self,relative):
        p=Path(relative);require(not p.is_absolute() and '..' not in p.parts and '\\' not in relative,'Unsafe relative input path')
        row=self.entries.get(relative);target=self.folder/p
        require(row is not None and target.is_file() and not target.is_symlink(),'Indexed input absent: '+str(target))
        size=row.get('size_bytes',row.get('bytes'));require(target.stat().st_size==size and sha(target)==row['sha256'],'Input bytes changed: '+str(target))
        self.used[relative]=dict(path=relative,sha256=row['sha256'],size_bytes=size);return target
    def csv(self,relative):return read_csv(self.file(relative))
    def json(self,relative):return js(self.file(relative))
    def arrays(self,relative):
        with np.load(self.file(relative),allow_pickle=False) as d:return {k:d[k] for k in d.files}
    def record(self):return dict(folder=str(self.folder),manifest=self.manifest,index_sha256=sha(self.index),compact=self.compact,used=list(self.used.values()))

def locate(root,pattern,explicit=None,r2=True):
    if explicit:return Source(explicit,r2)
    failures=[]
    for p in candidate_runs(root,pattern):
        try:return Source(p,r2)
        except (ValueError,OSError,KeyError) as e:failures.append(str(e))
    raise ValueError('No verified completed source for '+pattern+'. Run the corresponding replay, or pass --source <completed_run_folder>. '+('; '.join(failures[:2])))

class Run:
    def __init__(self,root,key,mode):
        self.root=Path(root).resolve();self.key=key;self.mode=mode
        self.out=output_root(self.root)/(PREFIXES[key]+datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ_')+uuid.uuid4().hex[:6])
        self.out.mkdir(parents=True);self.sources={};self.checks={};self.code=1
        for name in ('results','figures','tables','audit','protocol','calibration'):(self.out/name).mkdir()
        self.log=logging.getLogger(self.out.name);self.log.setLevel(logging.INFO);self.log.propagate=False
        self.handlers=[logging.StreamHandler(sys.stdout),logging.FileHandler(str(self.out/'run_log.txt'),encoding='utf-8')]
        for h in self.handlers:h.setFormatter(logging.Formatter('%(asctime)s %(levelname)s %(message)s'));self.log.addHandler(h)
        self.log.info('%s | %s | target r=2; outputs: %s',key,mode,self.out)
        json_out(self.out/'protocol/RUN_DESIGN.json',dict(analysis=key,mode=mode,parameters=PARAMS,reporting='Retain all declared cases, controls and outcomes; no outcome-based omissions'))
        json_out(self.out/'audit/ENVIRONMENT.json',dict(python=sys.version,platform=platform.platform(),numpy=np.__version__))
    def add(self,key,source):self.sources[key]=source;return source
    def copy(self,source,rel,target=None):atomic(self.out/(target or rel),source.file(rel).read_bytes())
    def __enter__(self):return self
    def __exit__(self,kind,value,tb):
        if kind:
            atomic(self.out/'ERROR.txt',''.join(traceback.format_exception(kind,value,tb)).encode());self.log.error('FAILED: %s',value)
        else:self.code=0;self.log.info('Analysis completed; inspect results before manuscript use.')
        json_out(self.out/'audit/SOURCE_BINDINGS.json',{k:s.record() for k,s in self.sources.items()})
        json_out(self.out/'audit/CHECKS.json',self.checks)
        json_out(self.out/'run_manifest.json',dict(run_id=self.out.name,analysis=self.key,mode=self.mode,parameters=PARAMS,exit_code=self.code,
            status='COMPLETED_REQUIRES_REVIEW' if self.code==0 else 'FAILED_REQUIRES_REVIEW',official_method_changed=False))
        for p in sorted((self.root/'src/experiments/supplementary_r2').rglob('*')):
            if p.is_file() and '__pycache__' not in p.parts:
                atomic(self.out/'code_snapshot'/p.relative_to(self.root),p.read_bytes())
        for relative in ('tools/supplementary_r2/run.py',
                         'configs/experiments/supplementary_r2_dependencies.json',
                         'configs/experiments/supplementary_r2_module_binding.json',
                         'configs/experiments/backbone_r2.json',
                         'tools/supplementary_r2/README_URDU.md'):
            p=self.root/relative
            if p.is_file():atomic(self.out/'code_snapshot'/relative,p.read_bytes())
        for h in self.handlers:h.flush()
        review=make_review(self.out)
        for h in self.handlers:self.log.removeHandler(h);h.close()
        print('RESULTS FOLDER:',self.out);print('REVIEW ZIP VERIFIED:',review,flush=True)
        return False

def make_review(out):
    files=[p for p in sorted(out.rglob('*')) if p.is_file() and 'review' not in p.relative_to(out).parts and p.name!='REVIEW_CONTENTS.json']
    rows=[dict(path=p.relative_to(out).as_posix(),size_bytes=p.stat().st_size,sha256=sha(p)) for p in files]
    index=out/'audit/REVIEW_CONTENTS.json';json_out(index,dict(files=rows))
    target=out/'review'/(out.name+'_REVIEW.zip');target.parent.mkdir(exist_ok=True)
    with zipfile.ZipFile(target,'w',zipfile.ZIP_DEFLATED,compresslevel=6) as z:
        for p in files+[index]:z.write(p,p.relative_to(out))
    with zipfile.ZipFile(target) as z:
        require(z.testzip() is None,'Review ZIP CRC failed')
        for r in rows:require(hashlib.sha256(z.read(r['path'])).hexdigest()==r['sha256'],'Review ZIP bytes differ')
    return target

def table(out,name,caption,headers,rows):
    md=['| '+' | '.join(headers)+' |','|'+'|'.join('---' for _ in headers)+'|']
    md+=['| '+' | '.join(str(x) for x in r)+' |' for r in rows]
    def escape(x):return str(x).replace('↑',r'$\uparrow$').replace('↓',r'$\downarrow$').replace('%',r'\%').replace('_',r'\_')
    tex=[r'\begin{table*}[!t]',r'\centering\footnotesize',r'\caption{'+caption+'}',
         r'\begin{tabular}{@{}'+'l'*len(headers)+r'@{}}',r'\toprule',' & '.join(escape(x) for x in headers)+r' \\',r'\midrule']
    tex+=[' & '.join(escape(x) for x in r)+r' \\' for r in rows];tex +=[r'\bottomrule',r'\end{tabular}',r'\end{table*}']
    atomic(out/'tables'/(name+'.md'),('\n'.join(md)+'\n').encode());atomic(out/'tables'/(name+'.tex'),('\n'.join(tex)+'\n').encode())

def metrics(r):return [str(int(r[k])) for k in ('before5m','before10m','detected_180s','normal_alarms')]+['%.2f'%float(r[k]) for k in ('FA_per_hour','capped_mean_delay_180s')]
HEADERS=['Before 5 m ↑','Before 10 m ↑','Within 180 s ↑','NA ↓','FA/h ↓','Capped delay (s) ↓']
