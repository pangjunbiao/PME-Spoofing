"""Immutable parent verification and restartable, hashed inference chunks."""
import hashlib
import json
from pathlib import Path
import shutil
import sys
import numpy as np
from src.config import canonical_hash
from src.contracts import ConfigurationError
from src.utils.provenance import sha256_file,write_json


def require(ok,message):
    if not bool(ok):raise ConfigurationError(message)


def verify_parent(root,pin,log):
    folder=Path(root)/'outputs'/pin['run_id']
    require(folder.is_dir() and not folder.is_symlink(),'Reviewed parent missing: '+str(folder))
    for name,key in [('run_manifest.json','manifest_sha256'),('review/package_manifest.json','package_manifest_sha256')]:
        require(sha256_file(folder/name)==pin[key],'Reviewed parent identity differs: '+name)
    run=json.loads((folder/'run_manifest.json').read_text(encoding='utf-8'))
    require(run['exit_code']==0,'Reviewed parent did not complete')
    rows=json.loads((folder/'review/package_manifest.json').read_text(encoding='utf-8'))['files']
    names=set()
    for i,row in enumerate(rows):
        rel=Path(row['path']);require(not rel.is_absolute() and '..' not in rel.parts,'Unsafe parent path')
        p=folder/rel;require(row['path'] not in names and p.is_file() and not p.is_symlink(),'Duplicate/missing parent artifact')
        names.add(row['path'])
        require(p.stat().st_size==row['size_bytes'] and sha256_file(p)==row['sha256'],'Reviewed artifact changed: '+row['path'])
        if (i+1)%150==0:log('Verified %s artifacts %d/%d',pin['run_id'],i+1,len(rows))
    return folder,dict(run_id=run['run_id'],stage_name=run['stage_name'],manifest_sha256=pin['manifest_sha256'],
        package_manifest_sha256=pin['package_manifest_sha256'],verified_artifacts=len(rows))


def load_npz(path):
    with np.load(str(path),allow_pickle=False) as z:return {k:z[k] for k in z.files}


def save_npz(path,values):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    temporary=path.with_name(path.stem+'.writing.npz')
    np.savez_compressed(str(temporary),**values);temporary.replace(path)


def matrix_hash(values):
    h=hashlib.sha256()
    for k in sorted(values):
        v=np.ascontiguousarray(values[k]);h.update(k.encode());h.update(str((v.shape,v.dtype.str)).encode());h.update(v.tobytes())
    return h.hexdigest()


class ChunkCache:
    """Reuse only completed chunks from this exact code/config/input signature."""
    def __init__(self,root,out,signature,enabled=True):
        self.folder=Path(out)/'inference/full/chunks';self.folder.mkdir(parents=True,exist_ok=True)
        self.signature=signature;self.previous=[];self.reused=0
        if enabled:
            for p in sorted((Path(root)/'outputs').glob('REGISTERED_FULL_EXPERIMENTS_AND_RESULTS_RELEASE_*/inference/full/chunks'),reverse=True):
                if p.resolve()!=self.folder.resolve() and not p.is_symlink():self.previous.append(p)

    def get(self,key):
        token=canonical_hash(dict(signature=self.signature,key=key))
        for folder in [self.folder]+self.previous:
            meta=folder/(token+'.json');data=folder/(token+'.npz')
            if not meta.is_file() or not data.is_file():continue
            try:
                m=json.loads(meta.read_text());valid=m['signature']==self.signature and m['key']==key and sha256_file(data)==m['sha256']
                if not valid:continue
                value=load_npz(data)
            except (OSError,ValueError,KeyError):continue
            if folder!=self.folder:
                shutil.copyfile(data,self.folder/data.name);shutil.copyfile(meta,self.folder/meta.name);self.reused+=1
            return value
        return None

    def put(self,key,value):
        token=canonical_hash(dict(signature=self.signature,key=key));p=self.folder/(token+'.npz')
        save_npz(p,value);write_json(p.with_suffix('.json'),dict(signature=self.signature,key=key,sha256=sha256_file(p),complete=True))


def source_signature(root,config,parent_records):
    files=[]
    for prefix in ('src','configs'):
        for p in sorted((Path(root)/prefix).rglob('*')):
            if p.is_file() and p.suffix in ('.py','.yaml','.json'):files.append((p.relative_to(root).as_posix(),sha256_file(p)))
    files.append(('main.py',sha256_file(Path(root)/'main.py')))
    return canonical_hash(dict(files=files,configuration=config,parents=parent_records,
        numerical_environment=dict(numpy=np.__version__,python=list(sys.version_info[:3]),byteorder=sys.byteorder)))


def inference_cache_signature(root,config,parent_records,calibration_sha256):
    # Presentation-only edits must not force an hour of identical detector work.
    # Every function that creates a cached representation/PADS history remains
    # bound, together with exact fitted calibration, inputs and numeric versions.
    prefixes=('src/baselines/','src/evidence/','src/detection/','src/models/')
    extra={'src/data/attack_profiles.py','src/experiments/external_evaluation.py',
        'src/experiments/external_normal.py','src/experiments/policies.py',
        'src/experiments/release_support.py','src/training/calibrate.py','main.py'}
    paths=[p for p in (Path(root)/'src').rglob('*.py') if p.relative_to(root).as_posix().startswith(prefixes) or p.relative_to(root).as_posix() in extra]
    paths.append(Path(root)/'main.py')
    files=sorted((p.relative_to(root).as_posix(),sha256_file(p)) for p in paths)
    settings={k:v for k,v in config.items() if k!='generate_figures'}
    return canonical_hash(dict(files=files,configuration=settings,parents=parent_records,calibration_sha256=calibration_sha256,
        numpy=np.__version__,python=list(sys.version_info[:3]),byteorder=sys.byteorder))
