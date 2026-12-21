"""Read-only discovery and content verification of the reviewed TEX-CUP sources."""
import csv
import hashlib
import io
import json
import re
import zipfile
from pathlib import Path

from src.contracts import ConfigurationError
from src.utils.provenance import sha256_file


def require(condition, message):
    if not bool(condition):
        raise ValueError(message)


def read_csv(path):
    with Path(path).open(encoding='utf-8-sig', newline='') as stream:
        return list(csv.DictReader(stream))


def write_csv(path, rows):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text('', encoding='utf-8'); return
    fields = list(dict.fromkeys(k for row in rows for k in row))
    with path.open('w', encoding='utf-8-sig', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader(); writer.writerows(rows)


def child(root, relative):
    relative = str(relative)
    require('\\' not in relative and not Path(relative).is_absolute(), 'Invalid source-relative path: '+relative)
    result = (Path(root)/relative).resolve()
    require(Path(root).resolve() in result.parents, 'Source path escapes its root: '+relative)
    return result


def verify_manifest(root, filename, log=None):
    root = Path(root); rows = read_csv(root/filename); seen = set(); report = []
    require(len(rows)>0, 'Empty source manifest: '+str(root/filename))
    for index, row in enumerate(rows):
        relative = row['file']; require(relative not in seen, 'Duplicate manifest entry: '+relative); seen.add(relative)
        path = child(root, relative)
        require(path.is_file() and not path.is_symlink(), 'Missing source file: '+str(path))
        require(path.stat().st_size == int(row['bytes']), 'Source size changed: '+str(path))
        digest = sha256_file(path)
        require(digest == row['sha256'], 'Source content changed: '+str(path))
        report.append(dict(file=relative, bytes=path.stat().st_size, sha256=digest, verified=True))
        if log and ((index+1)%250==0 or index+1==len(rows)):
            log('Verified %d / %d files in %s', index+1, len(rows), root.name)
    return report


def compare_case_catalogs(current, frozen, verified_files):
    """Compare recipes across lineages; bind current hashes to CURRENT verified files.

    A file digest is an artifact identity, not an attack parameter. Different
    independently pinned archives need not have the same NPZ container bytes.
    Only the two named digest fields receive this treatment. Every other field
    must agree; no timestamps, paths, rates, directions or roles are ignored.
    """
    digest_fields={'inputs_sha256','labels_sha256'}
    errors=[];details=[];changes={key:0 for key in sorted(digest_fields)}

    def index(rows, key, label):
        result={}
        for row in rows:
            value=row.get(key)
            if not value or value in result:
                errors.append(label+': missing or duplicate '+key+': '+str(value))
            else:result[value]=row
        return result

    now=index(current,'case_id','Current catalog')
    old=index(frozen,'case_id','Frozen catalog')
    files=index(verified_files,'file','Verified source manifest')
    if not current or not frozen:errors.append('Case catalogs must not be empty')
    if set(now)!=set(old):errors.append('Current and frozen case IDs differ')
    semantic_fields=set()
    for case_id in sorted(set(now)&set(old)):
        a,b=now[case_id],old[case_id]
        same_schema=set(a)==set(b) and digest_fields<=set(a)
        different=[key for key in sorted((set(a)|set(b))-digest_fields) if a.get(key)!=b.get(key)]
        semantic_fields.update((set(a)|set(b))-digest_fields)
        if not same_schema:errors.append(case_id+': catalog schema differs')
        if different:errors.append(case_id+': case definition differs in '+', '.join(different))
        binding=True
        for digest_key,path_key in [('inputs_sha256','runtime_file'),('labels_sha256','labels_file')]:
            for row,label in [(a,'Current'),(b,'Frozen')]:
                value=row.get(digest_key,'')
                if not isinstance(value,str) or re.fullmatch(r'[0-9a-f]{64}',value) is None:
                    errors.append(case_id+': '+label+' '+digest_key+' is invalid');binding=False
            declared=files.get(a.get(path_key))
            if not declared or declared.get('verified') is not True or declared.get('sha256')!=a.get(digest_key):
                errors.append(case_id+': current '+digest_key+' is not bound to its verified source file');binding=False
            if a.get(digest_key)!=b.get(digest_key):changes[digest_key]+=1
        detail=dict(case_id=case_id,recipe_metadata_match=same_schema and not different,
                    current_binary_manifest_binding_match=binding,different_recipe_fields=';'.join(different))
        for key in sorted(digest_fields):
            detail['current_'+key]=a.get(key,'');detail['frozen_'+key]=b.get(key,'')
        details.append(detail)
    report=dict(passed=not errors,current_cases=len(current),frozen_cases=len(frozen),
        compared_cases=len(details),strict_recipe_fields=sorted(semantic_fields),
        separate_binary_identity_fields=sorted(digest_fields),binary_identity_difference_counts=changes,
        current_file_hash_binding_required=True,errors_count=len(errors),errors=errors[:30],
        interpretation='Current files remain bound to the pinned current manifest; the frozen archive remains independently pinned. Matching recipes do not assert byte-identical original GNSS files. Numerical label, RTK and factor checks are separate and still required.')
    return report,details


def _locate(root, explicit, pattern, marker, expected_hash, description):
    if explicit:
        candidate = Path(explicit).expanduser()
        candidate = candidate if candidate.is_absolute() else root/candidate
        candidates = [candidate.resolve()]
    else:
        candidates = sorted(root.glob(pattern))
    matches = [p for p in candidates if (p/marker).is_file() and sha256_file(p/marker)==expected_hash]
    if len(matches)!=1:
        raise ConfigurationError('Expected one verified '+description+'; found '+str(len(matches))+
                                 '. Set its path in configs/data/texcup.yaml. Source identities were not relaxed.')
    return matches[0]


def discover(root, paths, config):
    data = Path(paths['data']); legacy = Path(paths['legacy_test'])
    benchmark = _locate(data, config['locations']['benchmark'], 'benchmarks/TEXCUP_PVT_ATTACK_DATASET_V1_*',
                        'DATASET_MANIFEST.csv', config['identities']['benchmark_manifest_sha256'], 'full attack benchmark')
    foundation = _locate(data, config['locations']['normal_foundation'], 'processed/TEXCUP_NORMAL_FOUNDATION_V1_*',
                         'PACKAGE_MANIFEST.csv', config['identities']['foundation_manifest_sha256'], 'normal foundation')
    raw = data/(config['locations']['raw_subset'] or 'TEX_CUP_GNSS_IMU_2Days')
    require((raw/'SOURCE_MANIFEST.json').is_file(), 'Raw subset SOURCE_MANIFEST.json is missing')
    require(sha256_file(raw/'SOURCE_MANIFEST.json')==config['identities']['raw_source_manifest_sha256'], 'Raw source identity changed')
    explicit = config['locations']['frozen_evidence_zip']
    evidence = Path(explicit).expanduser() if explicit else legacy/'MODULE2_V2_COMPLETE_EVIDENCE.zip'
    if explicit and not evidence.is_absolute(): evidence = root/evidence
    require(evidence.is_file(), 'Frozen evidence ZIP is missing: '+str(evidence))
    require(sha256_file(evidence)==config['identities']['frozen_evidence_sha256'], 'Frozen evidence ZIP identity differs')
    return dict(benchmark=benchmark.resolve(), foundation=foundation.resolve(), raw=raw.resolve(), evidence=evidence.resolve())


def verify_raw(root):
    rows = json.loads((root/'SOURCE_MANIFEST.json').read_text(encoding='utf-8'))['files']
    for row in rows:
        path=child(root,row['file'])
        require(path.is_file() and path.stat().st_size==row['bytes'] and sha256_file(path)==row['sha256'],
                'Raw file missing or changed: '+row['file'])
    return rows


class FrozenEvidence:
    """Only explicitly named numerical members are read; Python/pickle is never executed."""
    def __init__(self, path):
        self.zip = zipfile.ZipFile(path)
        require(len(self.zip.namelist())==len(set(self.zip.namelist())), 'Duplicate evidence ZIP member')
        bad=self.zip.testzip(); require(bad is None, 'Evidence ZIP CRC failure: '+str(bad))

    def json(self, name):
        return json.loads(self.zip.read(name).decode('utf-8-sig'))

    def csv(self, name):
        return list(csv.DictReader(io.StringIO(self.zip.read(name).decode('utf-8-sig'))))

    def npz(self, name):
        import numpy as np
        with np.load(io.BytesIO(self.zip.read(name)), allow_pickle=False) as arrays:
            return {k:arrays[k] for k in arrays.files}

    def close(self):
        self.zip.close()


def rtk_normal(benchmark, role, evidence):
    """Recreate the operational AsteRx4 RTK input, not ATLANS reference truth."""
    import calendar
    from datetime import datetime
    import numpy as np
    day='2019May09' if '05_09' in role['source_day'] else '2019May12'
    name='models_and_receiver_sources/receiver_inputs/'+day+'_asterx4_rtk.log'
    expected={'2019May09':'39fc3cfaf14f4c05182c831a08a6bd4e77a394209b6481c9faca6408d928f9eb',
              '2019May12':'6e3c37151717096e6bcc8edaa9ada744bb1d511c3e1962cff0b63841fbac9717'}
    data=evidence.zip.read(name);require(hashlib.sha256(data).hexdigest()==expected[day], 'RTK export changed')
    times=[];values=[]
    for line in data.decode('latin1').splitlines():
        if not line or line.startswith('#'):continue
        fields=line.split();require(len(fields)==11, 'Unexpected RTK export columns')
        second,fraction=fields[1].split('.')
        date=datetime.strptime(fields[0]+' '+second,'%Y/%m/%d %H:%M:%S')
        times.append(calendar.timegm(date.timetuple())*1000000000+int(fraction.ljust(9,'0')))
        values.append([float(x) for x in fields[2:]])
    rt=np.asarray(times,np.int64);a=np.asarray(values,float)
    require(np.all(np.diff(rt)>0), 'RTK export time is not strictly ordered')
    with np.load(str(benchmark/role['normal_control_file']),allow_pickle=False) as arrays:t=arrays['time_utc_ns']
    index=np.searchsorted(rt,t);ii=np.minimum(index,len(rt)-1);good=(index<len(rt))&(rt[ii]==t);a=a[ii]
    origin=json.loads((benchmark/'metadata/origins'/(role['source_day']+'.json')).read_text())
    lat,lon=np.deg2rad(a[:,1]),np.deg2rad(a[:,2]);height=a[:,3]+a[:,8]
    e2=6.6943799901413165e-3;N=6378137./np.sqrt(1-e2*np.sin(lat)**2)
    xyz=np.c_[(N+height)*np.cos(lat)*np.cos(lon),(N+height)*np.cos(lat)*np.sin(lon),(N*(1-e2)+height)*np.sin(lat)]
    position=((xyz-np.asarray(origin['surface_ECEF_m']))@np.asarray(origin['ENU_rows_from_ECEF']).T)[:,:2]
    good &= np.isfinite(position).all(1)&np.isin(a[:,0],[1,2,4,5]);position[~good]=np.nan
    scale=np.maximum(.02,np.sqrt(a[:,4]**2+a[:,5]**2));scale[~good]=1000.
    mode=a[:,0].astype(np.int16);mode[~good]=-1
    return dict(time_ns=t,position_EN_m=position,usable=good,position_scale_m=scale,receiver_mode=mode)
