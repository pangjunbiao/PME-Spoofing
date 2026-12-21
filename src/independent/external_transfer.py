"""Isolated independent-detector transfer worker; no proposed modules.

Only prepared raw GNSS/native IMU and frozen baseline weights are accepted.
The request contains case IDs and receiver-file paths, never onset labels.
"""
import ast
import copy
import json
import sys
from pathlib import Path

import numpy as np

from src.config import canonical_hash
from src.independent import navigation as nav, statistics as stats, networks
from src.independent.io import npz, validate_gnss, validate_imu
from src.utils.provenance import write_json, sha256_file

FORBIDDEN = ('src.imu', 'src.evidence', 'src.detection', 'src.models', 'src.training')


def require(ok, message):
    if not bool(ok):
        raise ValueError(message)


def independence_audit(root):
    paths = []
    for p in sorted((Path(root)/'src/independent').glob('*.py')):
        names = []
        for node in ast.walk(ast.parse(p.read_text(encoding='utf-8'))):
            if isinstance(node, ast.Import):
                names.extend(x.name for x in node.names)
            elif isinstance(node, ast.ImportFrom):
                names.append(node.module or '')
        require(not any(s == f or s.startswith(f+'.') for s in names for f in FORBIDDEN),
                'Proposed import in independent source: '+str(p))
        paths.append(dict(path=p.relative_to(root).as_posix(), sha256=sha256_file(p)))
    loaded = [n for n in sys.modules if any(n == f or n.startswith(f+'.') for f in FORBIDDEN)]
    require(not loaded, 'Proposed module loaded in isolated baseline worker: '+str(loaded))
    return dict(passed=True, source_files=paths, runtime_proposed_modules_loaded=loaded,
                proposed_features_or_weights_used=False)


def prefix(rep, cutoff):
    keep = rep['time_ns'] < int(cutoff)
    return dict(time_ns=rep['time_ns'][keep], features=rep['features'][:, keep],
        available=rep['available'][:, keep], history_supported=rep['history_supported'][:, keep],
        groups={key: {name: value[:, keep] for name, value in group.items()}
                for key, group in rep.get('groups', {}).items()})


def normal_guard(values):
    x = np.asarray(values, float); x = x[np.isfinite(x)]
    require(len(x) > 0, 'No supported normal-calibration scores')
    maximum = max(0., float(x.max()))
    return maximum+max(1e-6, maximum*1e-6)


def native(path):
    a = npz(path)
    return validate_imu(a['time_ns'], a['force_mps2'], a['gyro_radps'],
                        (a['row_flags'] & 31) == 0)


def load_models(request, device):
    import torch
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.enabled = False
    torch.backends.cudnn.benchmark = False
    models = {}
    for kind, record in request['neural'].items():
        models[kind] = []
        for member in record['members']:
            path = Path(member['path'])
            require(sha256_file(path) == member['sha256'], 'Frozen baseline checkpoint changed')
            models[kind].append(networks.load_model(path, kind, len(nav.FEATURE_NAMES),
                record['profile'], device, request['neural_settings']['dropout']))
    return models


def representation(g, imu, calibration, positions):
    physical = nav.physical(g, imu, calibration)
    return nav.residuals(g, physical, positions, calibration['settings'])


def all_traces(rep, calibration, models, request, device):
    result = {}
    for kind in stats.METHODS:
        r = calibration['classical'][kind]
        inp = nav.statistical_input(rep, r['whitener'])
        result[kind] = stats.run(inp, kind, r['parameter'], r['persistence'], r['guard'])
    for kind in ('MLP', 'CFC'):
        score = networks.predict(rep, request['neural_scaler'], models[kind],
            request['neural'][kind]['profile'], request['neural_settings'], device)
        result[kind] = stats.trace(rep['time_ns'], score, calibration['neural'][kind]['guard'])
    return result


def save_arrays(path, values):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.stem+'.writing.npz')
    np.savez_compressed(tmp, **values); tmp.replace(path)


def calibrate(request, root, out, models, device):
    g = validate_gnss(npz(request['medium']['gnss'])); imu = native(request['medium']['imu'])
    fit_end = int(request['physical_fit_end_ns']); cal_end = int(request['normal_calibration_end_ns'])
    good = g['time_ns'] < fit_end; q = g['time_ns'][good]
    fg = {k: v[good] for k, v in g.items()}
    # Calibration reads only the assigned normal prefix, including native IMU.
    end = int(np.searchsorted(imu['time_ns'], q[-1], side='right'))
    fi = {k: v[:end] for k, v in imu.items()}
    physical = nav.calibrate(fg, fi, request['physical_settings'])
    rep = representation(g, imu, physical, g['position_EN_m'][None])
    fit = prefix(rep, cal_end); classical = {}
    for kind in stats.METHODS:
        source = request['classical'][kind]
        w = source['whitener']
        whitener = nav.fit_whitener(fit, w['window'], w['view'], w['quality'])
        inp = nav.statistical_input(fit, whitener)
        scores, _ = stats.statistic(inp, kind, source['parameter'], source['persistence'])
        classical[kind] = dict(whitener=whitener, parameter=source['parameter'],
            persistence=source['persistence'], guard=normal_guard(scores))
    neural = {}
    for kind in ('MLP', 'CFC'):
        score = networks.predict(fit, request['neural_scaler'], models[kind],
            request['neural'][kind]['profile'], request['neural_settings'], device)
        neural[kind] = dict(guard=normal_guard(score))
    calibration = dict(physical=physical, classical=classical, neural=neural,
        physical_fit_end_ns=fit_end, normal_calibration_end_ns=cal_end,
        normal_calibration_rows=len(fit['time_ns']),
        source_model_profile_or_parameter_search=False, neural_weights_changed=False,
        reference_or_attack_labels_used=False, normal_history='MEDIUM_ONLY')
    write_json(out/'calibration/INDEPENDENT_BASELINES.json', calibration)
    for kind, trace in all_traces(rep, calibration, models, request, device).items():
        save_arrays(out/'traces'/kind/'MEDIUM.npz', dict(stream_ids=np.array(['NORMAL']), **trace))
    write_json(out/'audit/BASELINE_CALIBRATION_INDEPENDENCE.json', independence_audit(root))
    print('Independent baselines: Medium-only calibration frozen; no neural training or search.', flush=True)
    return calibration


def evaluate(request, root, out, models, device):
    calibration_path = out/'calibration/INDEPENDENT_BASELINES.json'
    require(sha256_file(calibration_path) == request['calibration_sha256'],
            'Frozen baseline calibration changed')
    require(sha256_file(Path(request['frozen_protocol_path'])) == request['frozen_protocol_sha256'],
            'Comparison protocol changed before external scoring')
    calibration = json.loads(calibration_path.read_text(encoding='utf-8'))
    g = validate_gnss(npz(request['deep']['gnss'])); imu = native(request['deep']['imu'])
    physical = nav.physical(g, imu, calibration['physical'])
    jobs = request['case_jobs']; batch = int(request['case_batch_size'])
    collected = {kind: [] for kind in ('DIRECT', 'CUSUM', 'EWMA', 'SR', 'MLP', 'CFC')}
    cache_dir = out/'inference/full/independent_chunks'; cache_dir.mkdir(parents=True,exist_ok=True)
    for start in range(0, len(jobs), batch):
        chosen = jobs[start:start+batch]
        p = np.stack([g['position_EN_m']]+[validate_gnss(npz(job['path']))['position_EN_m'] for job in chosen])
        rep = nav.residuals(g, physical, p, calibration['physical']['settings'])
        traces = all_traces(rep, calibration, models, request, device)
        for kind, trace in traces.items():
            # Each chunk includes a fresh clean stream and complete histories.
            # No attack-onset state reset or clean-pair feature is available.
            save_arrays(cache_dir/(kind+'_%04d.npz' % start), trace)
            collected[kind].append(trace)
        print('Independent frozen detectors: %d / %d attack histories completed.' %
              (min(start+batch, len(jobs)), len(jobs)), flush=True)
    ids = np.asarray(['NORMAL']+[j['case_id'] for j in jobs])
    for kind, parts in collected.items():
        trace = {key: parts[0][key] if key == 'time_ns' else np.concatenate(
            [p[key] if i == 0 else p[key][1:] for i, p in enumerate(parts)], axis=0)
            for key in parts[0]}
        save_arrays(out/'traces'/kind/'DEEP.npz', dict(stream_ids=ids, **trace))
    write_json(out/'audit/BASELINE_EXTERNAL_INDEPENDENCE.json', independence_audit(root))
    write_json(out/'audit/BASELINE_EXTERNAL_COMPLETED.json', dict(methods=6,
        attack_histories=len(jobs), neural_training=False, source_models_unchanged=True,
        onset_labels_or_reference_inputs=False, complete=True))


def main():
    require(len(sys.argv) == 3, 'Usage: external_transfer calibrate|evaluate request.json')
    phase = sys.argv[1]; request = json.loads(Path(sys.argv[2]).read_text(encoding='utf-8'))
    root = Path(request['project_root']); out = Path(request['run_directory'])
    independence_audit(root)
    device = request['device']; models = load_models(request, device)
    if phase == 'calibrate':
        calibrate(request, root, out, models, device)
    elif phase == 'evaluate':
        evaluate(request, root, out, models, device)
    else:
        raise ValueError('Unknown independent-worker phase')


if __name__ == '__main__':
    main()
