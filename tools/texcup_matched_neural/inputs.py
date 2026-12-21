"""Pinned saved sources. No relaxed identities or replacement feature caches."""
import json
from pathlib import Path
import numpy as np
from .reference.io import Reviewed, benchmark_file, validate_gnss
from .common import read_csv, sha256_file, write_json, bool_value

ROLES = ('DEVELOPMENT_FIT', 'DEVELOPMENT_VALIDATION',
         'INSPECTED_CROSS_DAY_CHECK')
LABELS = dict(zip(ROLES, ('FIT', 'DEVELOPMENT', 'CROSS_DAY')))
DEFAULT = {
    'DEVELOPMENT_VALIDATION': (158, 266, 345, 0, 58.92),
    'INSPECTED_CROSS_DAY_CHECK': (175, 236, 321, 0, 69.32),
}
OLD_NEURAL = {
    ('DEVELOPMENT_VALIDATION', 'MLP'): (2, 15, 62, 0, 170.31),
    ('INSPECTED_CROSS_DAY_CHECK', 'MLP'): (23, 36, 62, 5, 163.38),
    ('DEVELOPMENT_VALIDATION', 'CFC'): (130, 191, 323, 0, 79.87),
    ('INSPECTED_CROSS_DAY_CHECK', 'CFC'): (80, 157, 304, 9, 100.22),
}


def verify_code(package):
    meta = json.loads((package / 'SOURCE_PROVENANCE.json').read_text())
    for row in meta['files']:
        if sha256_file(package / row['bundled_path']) != row['bundled_sha256']:
            raise ValueError('Reference source changed: ' + row['bundled_path'])


def open_inputs(root, config, log):
    parents = {name: Reviewed(root, config[key], log) for name, key in
               [('foundation', 'foundation'), ('features', 'accepted_baseline_parent'),
                ('original', 'original_standalone_parent')]}
    foundation = parents['foundation']
    source = parents['features']
    independent = source.json('audit/BASELINE_INDEPENDENCE.json')
    if not independent['passed'] or independent['proposed_modules_or_weights_used']:
        raise ValueError('Feature source independence check failed')
    if not source.json('audit/COMPETITIVE_BASELINE_SUMMARY.json')['passed']:
        raise ValueError('Feature-cache source was not completed')
    benchmark, binding = benchmark_file(root, foundation, 'metadata/case_manifest.csv')
    allowed = ('case_id', 'role_id', 'role', 'onset_group_id', 'family',
               'nominal_plateau_rate_mps', 'direction', 'protocol_onset_ns',
               'onset_motion_proxy')
    cases = [{k: row[k] for k in allowed if k in row} for row in read_csv(benchmark)]
    if len(cases) != 1152 or len({c['case_id'] for c in cases}) != 1152:
        raise ValueError('Expected original 1152 attack recipes')
    datasets = {}
    for row in foundation.csv('foundation/role_support.csv'):
        rid = row['role_id']
        g = validate_gnss(foundation.arrays(
            'foundation/operational/RTK/normal/' + rid + '.npz'))
        cc = [c for c in cases if c['role_id'] == rid]
        if len(cc) != 384:
            raise ValueError('Expected 384 cases per role')
        datasets[row['role']] = dict(role=row['role'], role_id=rid, g=g, cases=cc)
    if set(datasets) != set(ROLES):
        raise ValueError('Unexpected experimental partitions')
    return datasets, parents, binding


def cache_path(parent, role, package):
    name = 'inference/full/FEATURES/' + LABELS[role] + '.npz'
    scope = parent.json('review/archive_scope.json')
    row = next((r for r in scope['omitted_inference_array_files']
                if r['path'] == name), None)
    path = parent.folder / name
    if row is None or not path.is_file() or path.is_symlink():
        raise ValueError('Original full feature cache required: ' + str(path) +
                         '. Compact REVIEW ZIPs omit this cache; do not substitute another run.')
    if path.stat().st_size != row['size_bytes'] or sha256_file(path) != row['sha256']:
        raise ValueError('Original feature cache changed: ' + str(path))
    code = next(r for r in parent.json('audit/source_snapshot.json')
                if r['path'] == 'src/independent/navigation.py')
    if sha256_file(package / 'reference/navigation.py') != code['sha256']:
        raise ValueError('Bundled feature definition differs from cache source')
    parent.used.append(dict(path=name, sha256=row['sha256'], purpose='EXACT_FEATURE_CACHE'))
    return path


def load_cache(path, dataset, log):
    with np.load(path, allow_pickle=False) as z:
        rep = {k: z[k] for k in ('time_ns', 'features', 'available', 'history_supported')}
    n = len(dataset['g']['time_ns'])
    if rep['features'].shape != (385, n, 56) or any(
            rep[k].shape != (385, n) for k in ('available', 'history_supported')):
        raise ValueError('Original 56-feature cache shape differs')
    if not np.array_equal(rep['time_ns'], dataset['g']['time_ns']):
        raise ValueError('Feature-cache timestamps differ')
    if not np.isfinite(rep['features'][rep['history_supported']]).all():
        raise ValueError('Nonfinite supported cached features')
    # Original cache ordering is bound by the pinned case manifest and parent source.
    for i, c in enumerate(dataset['cases'], 1):
        prefix = rep['time_ns'] <= int(c['protocol_onset_ns'])
        for key in ('available', 'history_supported', 'features'):
            if not np.array_equal(rep[key][i, prefix], rep[key][0, prefix], equal_nan=True):
                raise ValueError('Cached pre-onset feature mismatch: ' + c['case_id'])
    log('Loaded verified independent features: %s', dataset['role'])
    return rep


def validate_metrics(row, expected):
    actual = tuple(int(row[k]) for k in ('before5m', 'before10m', 'detected_180s',
                                        'normal_alarms'))
    if actual != expected[:4] or int(row['cases']) != 384:
        raise ValueError('Saved reference counts differ: ' + str(actual))
    if abs(float(row['capped_mean_delay_180s']) - expected[4]) > 0.00501:
        raise ValueError('Saved reference delay differs')


def verify_saved_references(root, config, parents, out):
    pin = config['proposed_r2_reference']
    folder = root / 'outputs' / pin['run_id']
    for name, digest in pin['files'].items():
        path = folder / name
        if not path.is_file() or path.is_symlink() or sha256_file(path) != digest:
            raise ValueError('Final r=2 saved reference missing/changed: ' + str(path))
    manifest = json.loads((folder / 'run_manifest.json').read_text())
    if manifest['exit_code'] != 0 or manifest['parameters'] != dict(
            eta=0.5, kappa=0.25, persistence_rows=2, tau_s=30.0):
        raise ValueError('Proposed default identity differs')
    summaries = read_csv(folder / 'results/ROLE_COHORT_METRICS.csv')
    verified = []
    for role in DEFAULT:
        row = next(r for r in summaries if r['role'] == role and r['cohort'] == 'ALL'
                   and r['method'] == 'MLP__PROTECTED__GSD')
        validate_metrics(row, DEFAULT[role])
        cases = read_csv(folder / ('case_metrics/' + role + '/MLP__PROTECTED__GSD.csv'))
        if len(cases) != 384 or len({c['case_id'] for c in cases}) != 384:
            raise ValueError('Saved proposed reference case denominator differs')
        for key in ('before5m', 'before10m', 'detected_180s'):
            if sum(bool_value(c[key]) for c in cases) != int(row[key]):
                raise ValueError('Reference case/summary disagreement')
        if abs(np.mean([float(c['capped_delay_180s']) for c in cases]) -
               float(row['capped_mean_delay_180s'])) > 1e-9:
            raise ValueError('Reference case/mean delay disagreement')
        verified.append(dict(row, source='PROPOSED_R2_SAVED_REFERENCE'))
    original = parents['original'].csv('results/PRIMARY_ROLE_METRICS.csv')
    for key, expected in OLD_NEURAL.items():
        row = next(r for r in original if r['role'] == key[0] and r['method'] == key[1]
                   and r['cohort'] == 'ALL')
        validate_metrics(row, expected)
        verified.append(dict(row, source='ORIGINAL_180S_STANDALONE_SAVED_REFERENCE'))
    write_json(out / 'audit/SAVED_REFERENCE_CHECKS.json', dict(
        passed=True, verification='Hash-verified saved records, not a new proposed-method replay',
        proposed_changed=False, records=verified))
    return verified
