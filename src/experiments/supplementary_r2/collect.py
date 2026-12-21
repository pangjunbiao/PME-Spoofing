"""Collect completed named review ZIPs without reclassifying their execution modes."""
import argparse
from .common import *

def main(root,argv=None):
    p=argparse.ArgumentParser(description=__doc__);p.parse_args(argv);root=Path(root).resolve();selected={}
    for key,prefix in PREFIXES.items():
        selected[key]=locate(root,prefix+'*')
    folder=output_root(root)/('TEX-CUP_SUPPLEMENTARY_REVIEW_COLLECTION_R2_'+datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ'))
    folder.mkdir(parents=True);records=[]
    for key,source in selected.items():
        index=js(source.index)
        for row in index['files']:source.file(row['path'])
        review=source.folder/'review'/(source.folder.name+'_REVIEW.zip')
        require(review.is_file(),'Named review ZIP missing: '+str(review))
        with zipfile.ZipFile(review) as z:
            require(z.testzip() is None,'Child review CRC failed')
            for row in index['files']:require(hashlib.sha256(z.read(row['path'])).hexdigest()==row['sha256'],'Child review content differs')
        target=folder/(key+'_REVIEW.zip');shutil.copyfile(review,target)
        records.append(dict(analysis=key,mode=source.manifest['mode'],run_id=source.folder.name,parameters=source.manifest['parameters'],
            review_zip=target.name,review_sha256=sha(target),source_index_sha256=sha(source.index)))
    json_out(folder/'COLLECTION_MANIFEST.json',dict(status='ALL_FIVE_NAMED_RUNS_COMPLETED_REQUIRES_REVIEW',analyses=records,
        warning='Saved-record analyses are not new detector replays; consult each recorded mode and checks. No publication conclusion is automatic.'))
    target=folder.with_suffix('.zip')
    with zipfile.ZipFile(target,'w',zipfile.ZIP_DEFLATED) as z:
        for file in sorted(folder.iterdir()):z.write(file,file.name)
    with zipfile.ZipFile(target) as z:require(z.testzip() is None,'Collection CRC failed')
    print('ALL FIVE REVIEW ZIPS VERIFIED:',target)
    for row in records:print(row['analysis'],'|',row['mode'],'|',row['run_id'])
    return 0
