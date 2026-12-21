"""Three fixed ordinary-scale CfC fits; no architecture or threshold search."""
import hashlib
import json
from pathlib import Path
import shutil
import numpy as np
from src.config import canonical_hash
from src.experiments.release_support import matrix_hash, load_npz, save_npz, require
from src.utils.provenance import sha256_file, write_json


def prepare_examples(inputs, ids, cases, deadlines):
    from src.models.readouts import windows
    from src.training.fit import examples
    # Recover the endpoint features. The examples helper forms the same 13-row,
    # <=60 s histories, retaining the unique normal history exactly once.
    w, ok = windows(inputs)
    endpoint = w[:, :, -1, :].copy()
    del w
    return examples(endpoint, inputs['time_ns'], ok, ids, cases, deadlines, 'LONG')


def fit_or_restore(root, out, train, config, log):
    import torch
    import importlib.metadata
    from src.training.fit import fit_one
    from src.models.backbones import make_model
    torch.set_num_threads(1)
    settings = dict(widths={'CFC_LONG':16}, epochs={'CFC_LONG':20},
        learning_rates={'CFC_LONG':.001}, weight_decay={'LONG':1e-4},
        batch_sizes={'LONG':128}, minimum_updates_per_epoch=8, gradient_clip_norm=1.)
    identity = dict(settings=settings, seeds=[17,29,43], training_arrays=matrix_hash(
        dict(x=train[0], y=train[1], probability=train[2])), torch=str(torch.__version__),
        ncps=importlib.metadata.version('ncps'), numpy=np.__version__, training_device='cpu',
        training_dtype='float32', source_files={n:sha256_file(Path(root)/n) for n in (
        'src/training/fit.py','src/models/backbones.py','src/training/backbone_control.py')})
    token = canonical_hash(identity); checkpoint_dir = Path(out)/'fitting/ordinary_cfc'
    checkpoint_dir.mkdir(parents=True, exist_ok=True); nets=[]; metadata=[]
    for seed in config['seeds']:
        dest=checkpoint_dir/('seed_%d.npz'%seed); found=None
        for prior in sorted((Path(root)/'outputs').glob('TEX-CUP_EFFECT_ACROSS_BACKBONES_*/fitting/ordinary_cfc/seed_%d.npz'%seed), reverse=True):
            try:
                record=json.loads(prior.with_suffix('.identity.json').read_text())
                if record['signature']==token and sha256_file(prior)==record['weights_sha256']:
                    found=(prior,record);break
            except (OSError, ValueError, KeyError):
                continue
        if found:
            shutil.copyfile(str(found[0]), str(dest)); rec=found[1]
            write_json(dest.with_suffix('.identity.json'), rec)
            for suffix in ('.json','.csv'):
                p=found[0].with_suffix(suffix)
                if p.exists():shutil.copyfile(str(p), str(dest.with_suffix(suffix)))
            net=load_npz(dest); log('Ordinary-scale CfC seed %d: verified completed fit reused.',seed)
        else:
            log('Fitting ordinary-scale CfC: seed %d, fixed width 16, 20 epochs; no search.',seed)
            model, meta, history=fit_one('CFC_LONG',seed,train,settings,'cpu',dest.with_suffix('.pt'),log)
            net={k:v.detach().cpu().numpy() for k,v in model.state_dict().items()}
            save_npz(dest,net);rec=dict(signature=token,weights_sha256=sha256_file(dest),seed=seed,
                source='FIT_ONLY_ORDINARY_SCALE_MATCHED_CONTROL',training_identity=identity)
            write_json(dest.with_suffix('.identity.json'),rec)
        nets.append(net);metadata.append(dict(seed=seed,weights_sha256=sha256_file(dest),
            training_signature=token,reused=bool(found),parameters=sum(v.size for v in net.values())))
    return nets,metadata,identity
