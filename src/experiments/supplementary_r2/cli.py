"""Named runners. Full detector studies delegate to their actual existing pipelines."""
import argparse,importlib
from pathlib import Path
from .common import *
from . import analyses

def external(root,key,batch=24):
    modules=dict(paired='src.experiments.mechanism_validation_v2',factorial='src.experiments.backbone_r2',cost='src.experiments.gsd_comparable_cost')
    args=['--batch-size',str(batch)] if key=='paired' else []
    module=importlib.import_module(modules[key]);code=module.main(root,args,output_parent=output_root(root))
    require(code==0,'The actual '+key+' replay failed. Inspect its ERROR/log/review ZIP; no statistical result will be published from it.')

def main(root,key,argv=None):
    p=argparse.ArgumentParser(description='Named supplementary '+key+' analysis; finalized method unchanged.')
    p.add_argument('--source',help='Completed indexed source run (or paired source for intervals)')
    p.add_argument('--cost-source',help='Completed indexed decision-cost source for paired intervals')
    p.add_argument('--saved-analysis',action='store_true',help='Recalculate from verified saved records only; no new detector replay')
    p.add_argument('--batch-size',type=int,default=24)
    args=p.parse_args(argv);root=Path(root).resolve()
    if key=='pme':
        from .pme_validation import run
        return run(root,args)
    mode='SAVED_RECORD_STATISTICAL_ANALYSIS' if key=='intervals' or args.saved_analysis else 'ACTUAL_PIPELINE_REPLAY_THEN_VALIDATION'
    with Run(root,key,mode) as result:
        if key!='intervals' and not args.saved_analysis:
            require(args.source is None,'--source is for --saved-analysis; full replay chooses its newly completed run')
            require(1<=args.batch_size<=48,'Batch size must be 1--48')
            external(root,key,args.batch_size)
        if key=='paired':analyses.paired(result,analyses.mechanism_source(root,args.source))
        elif key=='factorial':analyses.factorial(result,locate(root,'TEX-CUP_READOUT_ARCHITECTURES_R2_*',args.source))
        elif key=='cost':analyses.cost(result,locate(root,'TEX-CUP_GSD_COMPARABLE_COST_R2_*',args.source))
        elif key=='intervals':
            analyses.intervals(result,analyses.mechanism_source(root,args.source),locate(root,'TEX-CUP_GSD_COMPARABLE_COST_R2_*',args.cost_source))
        else:raise ValueError('Unknown analysis')
    return 0
