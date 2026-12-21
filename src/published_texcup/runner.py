"""Source-mapped, normal-FIT-only published comparison activity.

The sensor-only comparators receive no attack recipe, labels, reference,
PME/GSD representation or neural weights. Frozen recipes belong exclusively
to input injection and evaluation. Original proposed decisions are read from
their pinned reviewed artifact; they are not retrained or recalibrated here.
"""
import ast
import io
import json
import os
import sys
import tempfile
import time
import unittest
from pathlib import Path
import numpy as np
from src.config import read_config, canonical_hash
from src.utils.provenance import write_json, sha256_file, _replace_with_retry
from src.data.texcup import write_csv
from src.independent.io import Reviewed, find_texcup_imu, validate_gnss, positions
from src.independent import navigation as nav
from src.independent.statistics import trace as make_trace
from src.published_texcup import motion, mm_vidc, pads, forest
from src.evaluation.release_metrics import deadlines_for
from src.evaluation.metrics import case_metrics, summarize

PRIMARY = ('PADS_ROLLING_MONITOR_ADAPTED', 'MM_VIDC_ORDER1_PVT_ADAPTED', 'MM_VIDC_ORDER2_PVT_ADAPTED', 'SENSOR_RANDOM_FOREST_CONTROL')
SCREENED = 'PADS_O_BOUNDED_SCREENING_ADAPTED'
CONVENTIONAL = 'CONVENTIONAL_VIDC_PVT_REFERENCE'
ALL = PRIMARY+(SCREENED, CONVENTIONAL)
DISPLAY = {PRIMARY[0]: 'PADS rolling monitor (adapted; no screening feedback)',
    PRIMARY[1]: 'MM-VIDC, first order (PVT adaptation)',
    PRIMARY[2]: 'MM-VIDC, second order (PVT adaptation)',
    PRIMARY[3]: 'Sensor random forest (independent control)',
    SCREENED: 'PADS-O (bounded screening adaptation)',
    CONVENTIONAL: 'Conventional VIDC (PVT reference)', 'PME_GSD_FROZEN': 'PME-GSD (frozen)'}


def registration(c):
    if c['version'] != 'TEXCUP_PUBLISHED_COMPARISON_REPAIR_V2' or c['dataset'] != 'TEX_CUP_ONLY':
        raise ValueError('Published registration differs')
    if tuple(c['primary_methods']) != PRIMARY or c['independent_paper_count'] != 2:
        raise ValueError('Variants and standard controls are not independent SOTA papers')
    if c['faithful_author_reproductions'] or c['held_outcome_selection'] or c['neural_training']:
        raise ValueError('This is a disclosed adaptation/control study')
    if c['mm_vidc']['window_arguments'] != dict(rows=10, minimum_speed=.5):
        raise ValueError('Registered window changed')
    if c['pads']['maximum_accepted_anchor_age_s'] != c['pads']['window_s']:
        raise ValueError('Screening anchor horizon must match the declared window')
    if c['forest']['trees'] != 96 or c['forest']['maximum_depth'] != 10:
        raise ValueError('One fixed forest; no unregistered architecture search')


def save_npz(path, **arrays):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(prefix='.npz-', suffix='.tmp', dir=str(path.parent))
    try:
        with os.fdopen(fd, 'wb') as f: np.savez_compressed(f, **arrays)
        _replace_with_retry(Path(name), path)
    finally:
        try: os.unlink(name)
        except OSError: pass


def source_audit(root):
    paths = list((root/'src/published_texcup').glob('*.py'))+[root/'src/independent/navigation.py', root/'src/baselines/published/loda.py']
    files = []; forbidden = ('src.imu', 'src.evidence', 'src.detection', 'src.models', 'src.training')
    for path in sorted(paths):
        imports = []
        for node in ast.walk(ast.parse(path.read_text(encoding='utf-8'))):
            if isinstance(node, ast.Import): imports.extend(x.name for x in node.names)
            elif isinstance(node, ast.ImportFrom): imports.append(node.module or '')
        if any(any(x == f or x.startswith(f+'.') for f in forbidden) for x in imports): raise ValueError('Proposed dependency: '+str(path))
        files.append(dict(path=path.relative_to(root).as_posix(), sha256=sha256_file(path), imports=imports))
    return dict(passed=True, proposed_modules_used=False, source_files=files,
        source_registry_sha256=sha256_file(root/'configs/comparisons/texcup_published_sources.yaml'))


def verify_tests(out):
    stream = io.StringIO(); suite = unittest.defaultTestLoader.loadTestsFromNames(['tests.test_published_texcup', 'tests.test_published_repair_v2', 'tests.test_pads_source_core', 'tests.test_budget_and_delay_metrics'])
    r = unittest.TextTestRunner(stream=stream, verbosity=2).run(suite)
    (out/'audit').mkdir(parents=True, exist_ok=True)
    (out/'audit/PUBLISHED_COMPARISON_TESTS.txt').write_text(stream.getvalue(), encoding='utf-8')
    record = dict(passed=r.wasSuccessful(), tests_run=r.testsRun, failures=len(r.failures), errors=len(r.errors))
    write_json(out/'audit/PUBLISHED_COMPARISON_TESTS.json', record)
    if not record['passed']: raise ValueError('Published tests failed; inspect audit report')
    return record


def bind_and_load(root, c, log):
    foundation = Reviewed(root, c['foundation_parent'], log); selected = Reviewed(root, c['selected_parent'], log)
    recipe = foundation.json('audit/foundation_configuration.json')['existing_attacks']['protocol']
    if canonical_hash(recipe) != canonical_hash(read_config(root/'configs/attacks/existing_v1.yaml')['protocol']): raise ValueError('Attack protocol changed')
    native, bindings = find_texcup_imu(root, foundation, read_config(root/'configs/data/texcup.yaml'))
    fields = ('case_id', 'role_id', 'role', 'onset_group_id', 'family', 'nominal_plateau_rate_mps', 'direction', 'protocol_onset_ns', 'onset_motion_proxy')
    catalog = [{k: r[k] for k in fields if k in r} for r in foundation.csv('foundation/offline_only/case_manifest.csv', 'FROZEN_RECIPES_NOT_DETECTOR_INPUT')]
    if len(catalog) != 1152 or len({x['case_id'] for x in catalog}) != 1152: raise ValueError('Complete case catalog required')
    datasets = []
    for row in foundation.csv('foundation/role_support.csv'):
        rid = row['role_id']; g = validate_gnss(foundation.arrays('foundation/operational/RTK/normal/'+rid+'.npz'))
        cases = [dict(x, protocol_onset_ns=int(x['protocol_onset_ns']), nominal_plateau_rate_mps=float(x['nominal_plateau_rate_mps'])) for x in catalog if x['role_id'] == rid]
        if len(cases) != 384: raise ValueError('Expected 384 cases: '+rid)
        datasets.append(dict(role=row['role'], role_id=rid, g=g, cases=cases, imu=native[row['source_day']]))
    return datasets, recipe, foundation, selected, bindings


def primary_guard(normal):
    x = np.asarray(normal); x = x[np.isfinite(x)]
    if len(x) < 100: raise ValueError('Too few normal-FIT scores')
    level = float(x.max()); return level+max(1e-8, 1e-7*abs(level))


def decision_metrics(t, trace, ids, cases, recipe, method):
    deadline = deadlines_for(cases, recipe)
    if max(deadline.values()) > int(t[-1]): raise ValueError('Incomplete 10-m follow-up')
    lookup = {str(v): i for i, v in enumerate(ids)}
    if len(ids) != 385 or set(lookup) != {'NORMAL'} | {c['case_id'] for c in cases}: raise ValueError('Denominator differs')
    records = []
    for case in cases:
        i = lookup[case['case_id']]; prefix = t <= int(case['protocol_onset_ns'])
        for key in ('available', 'alarm'):
            if not np.array_equal(trace[key][i, prefix], trace[key][0, prefix]): raise ValueError('Pre-onset causal prefix differs')
        if 'raw_score' in trace and not np.allclose(trace['raw_score'][i, prefix], trace['raw_score'][0, prefix], rtol=1e-10, atol=1e-10, equal_nan=True):
            raise ValueError('Pre-onset raw comparator scores differ')
        if np.any(np.diff(t[trace['alarm'][i]]) < 60_000_000_000): raise ValueError('Report wait violated')
        records.append(dict(method=method, **case_metrics(t, trace['alarm'][i], trace['available'][i], case, deadline)))
    role = cases[0]['role']; hours = (int(t[-1])-int(t[0]))/3.6e12
    metrics = [dict(method=method, **r) for r in summarize(records, {role: int(trace['alarm'][0].sum())}, {role: hours})]
    return records, metrics


def selected_trace(parent, role, g, ids):
    a = parent.arrays('decisions/'+role+'/MLP__PROTECTED__GSD.npz'); shape = tuple(int(v) for v in a['shape'])
    if shape != (385, len(g['time_ns'])) or not np.array_equal(a['time_ns'], g['time_ns']): raise ValueError('Selected clock differs')
    old = [str(v) for v in a['stream_ids']]
    if len(set(old)) != len(old) or set(old[1:]) != set(str(v) for v in ids[1:]): raise ValueError('Selected population differs')
    # Old normal ID is the role_id. The attack IDs determine alignment.
    order = [0]+[old.index(str(v)) for v in ids[1:]]
    return {k: np.unpackbits(a[k+'_bits'], axis=1, bitorder='little')[order, :shape[1]].astype(bool) for k in ('alarm', 'available')}


def cache_load(root, relative, signature):
    for old in sorted((root/'outputs').glob('TEX-CUP_PUBLISHED_DETECTOR_COMPARISONS_*/'+relative), reverse=True):
        try:
            r = json.loads(old.with_suffix('.complete.json').read_text(encoding='utf-8'))
            if r['signature'] != signature or sha256_file(old) != r['sha256']: continue
            with np.load(old, allow_pickle=False) as a: arrays = {k: a[k] for k in a.files}
            return arrays, str(old)
        except (OSError, ValueError, KeyError): continue
    return None, None


def cached_publish(path, signature, arrays):
    save_npz(path, **arrays)
    write_json(path.with_suffix('.complete.json'), dict(signature=signature, sha256=sha256_file(path), complete=True))


def pads_population(g, physical, position_streams, settings, model, histogram, log):
    b, n, _ = position_streams.shape; first = []
    for i in range(1, b):
        same = (position_streams[i] == position_streams[0]) | (np.isnan(position_streams[i]) & np.isnan(position_streams[0]))
        different = np.flatnonzero(~np.all(same, axis=1)); first.append(int(different[0]) if len(different) else n)
    cache = pads.Kernels(settings)
    normal, states = pads.run(g, physical, settings, model, histogram, cache=cache, checkpoint_indices=set(first)-{n})
    fields = ('score', 'raw_score', 'available', 'candidate', 'alarm', 'motion_only', 'anchor_expired', 'last_accepted_index')
    out = {key: np.empty((b, n), dtype=normal[key].dtype) for key in fields}
    for key in fields: out[key][0] = normal[key]
    started = time.perf_counter()
    for i, begin in enumerate(first, 1):
        if begin == n: result = normal
        else:
            current = dict(g, position_EN_m=position_streams[i])
            result, _ = pads.run(current, physical, settings, model, histogram, cache=cache, start=begin, initial_state=states[begin], prefix=normal)
        for key in fields: out[key][i] = result[key]
        if i % 16 == 0 or i == b-1: log('PADS %s: %d/%d complete histories; %.1f elapsed minutes; no training/search.', 'bounded screened' if settings.get('screening_feedback', True) else 'rolling monitor', i, b-1, (time.perf_counter()-started)/60.)
    out['time_ns'] = g['time_ns'].copy(); return out


def markdown_tables(out, rows):
    lines = ['# TEX-CUP published-method comparisons', '',
        'Two published families with disclosed adaptations and one standard supervised forest control. No faithful author reproduction or general SOTA superiority claim.', '',
        'Normal-FIT guards are frozen; held false-alarm rates are measured, not forced to match.',
        'These are diagnostic candidate tables, not automatically submission-ready SOTA evidence. The forest is a standard control; the two MM orders are one paper.', '']
    for role, title in [('DEVELOPMENT_VALIDATION', '9 May: development validation'), ('INSPECTED_CROSS_DAY_CHECK', '12 May: inspected cross-day check')]:
        lines += ['## '+title, '', '| Detector | Before 5 m | Before 10 m | Within 180 s | Normal alarms | FA/h | Delay (s) |', '|---|---:|---:|---:|---:|---:|---:|']
        for method in ALL+('PME_GSD_FROZEN',):
            r = next(x for x in rows if x['role'] == role and x['method'] == method and x['cohort'] == 'ALL')
            lines.append('| {} | {}/{} | {}/{} | {}/{} | {} | {:.2f} | {:.2f} |'.format(DISPLAY[method], r['before5m'], r['cases'], r['before10m'], r['cases'], r['detected_180s'], r['cases'], r['normal_alarms'], r['FA_per_hour'], r['capped_mean_delay_180s']))
        lines.append('')
    lines += ['Read PAIRED_NORMAL_DIAGNOSTICS.csv and SUPPORT_COVERAGE.csv beside these counts. A low alarm count with little evidence availability is not success.',
        'The rolling PADS monitor removes rejection feedback; bounded screened PADS can require reinitialization. Both are disclosed adaptations.',
        'All declared sensitivity points are exported, without choosing an evaluation winner.',
        'Delay is the mean of min(first post-onset delay, 180 s); misses contribute 180 s.',
        'Budget deadlines are continuous and strict. Unsupported cases remain in the denominator.',
        'Zero observed normal alarms are not a future false-alarm guarantee.',
        'These days were inspected previously; variants are not independent physical drives.',
        'Read input adaptations and support coverage before any superiority claim.']
    (out/'results/PAPER_TABLES.md').write_text('\n'.join(lines)+'\n', encoding='utf-8')


def forest_training(data, recipe, cal, settings, log):
    """FIXED FIT data only; no validation or cross-day input."""
    g = data['g']; cases = data['cases']; p = positions(g, cases, recipe)
    physical = nav.physical(g, data['imu'], cal)
    deadline = deadlines_for(cases, recipe)
    xx = []; yy = []; ii = []
    for start in range(0, len(cases), 16):
        batch_cases = cases[start:start+16]
        pp = np.concatenate([p[:1], p[start+1:start+1+len(batch_cases)]])
        rep = nav.residuals(g, physical, pp, cal['settings'])
        x, y, _, ix, _ = forest.training_rows(rep, batch_cases, deadline, settings, allow_empty_positives=True)
        keep = np.ones(len(y), bool) if start == 0 else y == 1
        ix[ix[:, 0] > 0, 0] += start
        xx.append(x[keep]); yy.append(y[keep]); ii.append(ix[keep])
    log('Fitting one fixed 96-tree sensor forest on early FIT positives and the unique normal FIT history; no grid or neural training.')
    return forest.fit_rows(np.concatenate(xx), np.concatenate(yy), np.concatenate(ii), settings)


def forest_population(g, physical, p, estimator, settings, physical_settings, log):
    score = np.full(p.shape[:2], np.nan)
    for start in range(0, len(p), 16):
        rep = nav.residuals(g, physical, p[start:start+16], physical_settings)
        score[start:start+16] = forest.predict(rep, estimator, settings)
    return score


def normal_diagnostics(g, tr, cases, recipe, method):
    """Compare actual alarms with those already present in paired normal data."""
    ids = np.asarray(['NORMAL']+[c['case_id'] for c in cases])
    normal = {k: np.broadcast_to(tr[k][:1], tr[k].shape) for k in ('alarm', 'available')}
    _, mm = decision_metrics(g['time_ns'], normal, ids, cases, recipe, method)
    m = next(x for x in mm if x['cohort'] == 'ALL')
    ok = tr['available'][0]
    candidate = tr.get('candidate', tr.get('raw_candidate', np.isfinite(tr['score']) & (tr['score'] > 1)))
    return dict(role=cases[0]['role'], method=method,
        paired_normal_before5m=m['before5m'], paired_normal_before10m=m['before10m'],
        paired_normal_within180s=m['detected_180s'],
        complete_attack_alarm_streams_identical_to_normal=int(np.all(tr['alarm'][1:] == tr['alarm'][0], axis=1).sum()),
        normal_candidate_fraction=float(candidate[0, ok].mean()) if ok.any() else '',
        normal_expired_anchor_rows=int(tr.get('anchor_expired', np.zeros_like(ok))[0].sum()) if 'anchor_expired' in tr else 0,
        interpretation='Paired-normal counts diagnose background alarms; they do not replace registered metrics')


def run_published(root, bundle, out, log):
    c = read_config(root/'configs/experiments/published_texcup.yaml'); registration(c)
    audit = source_audit(root); write_json(out/'audit/COMPARATOR_INDEPENDENCE.json', audit); tests = verify_tests(out)
    data, recipe, foundation, selected, bindings = bind_and_load(root, c, log)
    fit = next(d for d in data if d['role'] == 'DEVELOPMENT_FIT')
    log('Published-comparison repair V2: bounded PADS screening, a separately named rolling monitor, unchanged MM tests, and one independent forest control.')
    cal = nav.calibrate(fit['g'], fit['imu'], c['physical']); write_json(out/'calibration/INDEPENDENT_PHYSICAL.json', cal)
    ph_fit = motion.reduce(fit['g'], fit['imu'], cal)
    observation = mm_vidc.windows(fit['g'], ph_fit, fit['g']['position_EN_m'][None], **c['mm_vidc']['window_arguments'])
    covariance = mm_vidc.covariance_fit(observation, c['mm_vidc']['covariance_shrinkage']); guards = {}; sensitivity = []
    for method, order in [(PRIMARY[1], 1), (PRIMARY[2], 2), (CONVENTIONAL, None)]:
        score = mm_vidc.statistic(fit['g']['time_ns'], observation, covariance, order); guards[method] = primary_guard(score)
        finite = score[np.isfinite(score)]
        for q in c['guard_sensitivity_quantiles']:
            sensitivity.append(dict(method=method, normal_FIT_quantile=q,
                guard=guards[method] if q == 1. else max(1e-12, float(np.quantile(finite, q))), primary=q == 1.))
    monitor_settings = dict(c['pads'], screening_feedback=False)
    screened_settings = dict(c['pads'], screening_feedback=True)
    # Fitting sees an accepting normal stream in either case. Only screening
    # feedback at inference differs; both source adaptations remain explicit.
    model, hist, trials = pads.fit(fit['g'], ph_fit, monitor_settings)
    guards[PRIMARY[0]] = model['raw_guard']; guards[SCREENED] = model['raw_guard']
    save_npz(out/'calibration/PADS_LODA.npz', **hist)
    write_json(out/'calibration/PADS_O.json', dict(model, variants={PRIMARY[0]: monitor_settings, SCREENED: screened_settings}))
    write_json(out/'calibration/VIDC_COVARIANCE.json', covariance)
    write_csv(out/'calibration/PADS_GP_NORMAL_SELECTION.csv', trials)
    estimator, forest_arrays, forest_record, training_indices = forest_training(fit, recipe, cal, c['forest'], log)
    save_npz(out/'calibration/SENSOR_FOREST.npz', **forest_arrays)
    save_npz(out/'calibration/FOREST_FIT_ROWS.npz', stream_index=training_indices[:, 0], row_index=training_indices[:, 1])
    write_json(out/'calibration/SENSOR_FOREST.json', forest_record)
    fit_ph = nav.physical(fit['g'], fit['imu'], cal)
    fit_rep = nav.residuals(fit['g'], fit_ph, fit['g']['position_EN_m'][None], cal['settings'])
    forest_normal = forest.predict(fit_rep, estimator, c['forest'])
    guards[PRIMARY[3]] = primary_guard(forest_normal)
    if guards[PRIMARY[3]] >= 1.:
        log('WARNING: forest normal-FIT maximum saturates its primary guard. Keep the inactive result visible; inspect sensitivity, do not lower the primary guard after evaluation.')
    for method, raw in [(PRIMARY[0], pads.run(fit['g'], ph_fit, monitor_settings, model, hist)[0]['raw_score']), (PRIMARY[3], forest_normal.ravel())]:
        raw = raw[np.isfinite(raw)]
        for q in c['guard_sensitivity_quantiles']:
            sensitivity.append(dict(method=method, normal_FIT_quantile=q,
                guard=guards[method] if q == 1. else max(1e-12, float(np.quantile(raw, q))), primary=q == 1.))
    write_csv(out/'calibration/DECLARED_SENSITIVITY_GUARDS.csv', sensitivity)
    frozen = dict(config=c, physical_calibration=cal, covariance=covariance, guards=guards, PADS=model, forest=forest_record,
        forest_sha256=sha256_file(out/'calibration/SENSOR_FOREST.npz'),
        LODA_sha256=sha256_file(out/'calibration/PADS_LODA.npz'), reference_values_read=False,
        attack_outcomes_used_for_selection=False, forest_FIT_attack_labels_used=True)
    signature = canonical_hash(dict(frozen=frozen, sources=audit, numpy=np.__version__, python=list(sys.version_info[:3])))
    write_json(out/'calibration/FROZEN_BEFORE_ATTACK_REPLAY.json', dict(signature=signature, **frozen))
    write_json(out/'audit/NATIVE_BINDINGS.json', dict(files=bindings))
    records = []; summaries = []; timing = []; coverage = []; diagnostics = []; sensitivity_results = []
    for d in data:
        role = d['role']; g = d['g']; ids = np.asarray(['NORMAL']+[x['case_id'] for x in d['cases']]); p = positions(g, d['cases'], recipe)
        physical = ph_fit if role == 'DEVELOPMENT_FIT' else motion.reduce(g, d['imu'], cal)
        nav_ph = fit_ph if role == 'DEVELOPMENT_FIT' else nav.physical(g, d['imu'], cal)
        save_npz(out/'physical'/('INDEPENDENT_'+role+'.npz'), **physical); windows = None
        log('%s: %d observations; all 384 histories retained. Calibration is frozen.', role, len(g['time_ns']))
        for method in ALL:
            started = time.perf_counter(); rel = 'published_traces/'+role+'/'+method+'.npz'
            identity = canonical_hash(dict(signature=signature, role=role, method=method)); trace, reused = cache_load(root, rel, identity)
            if trace is not None:
                log('%s | %s: exact-signature completed trace reused.', role, DISPLAY[method])
            elif method in (PRIMARY[0], SCREENED):
                settings = monitor_settings if method == PRIMARY[0] else screened_settings
                trace = pads_population(g, physical, p, settings, model, hist, log)
            elif method == PRIMARY[3]:
                raw = forest_population(g, nav_ph, p, estimator, c['forest'], cal['settings'], log)
                trace = make_trace(g['time_ns'], raw, guards[method]); trace['raw_score'] = raw
            else:
                if windows is None: windows = mm_vidc.windows(g, physical, p, **c['mm_vidc']['window_arguments'])
                order = 1 if method == PRIMARY[1] else 2 if method == PRIMARY[2] else None
                raw = mm_vidc.statistic(g['time_ns'], windows, covariance, order)
                trace = make_trace(g['time_ns'], raw, guards[method]); trace['raw_score'] = raw
            if not np.array_equal(trace['time_ns'], g['time_ns']): raise ValueError('Trace clock differs')
            trace['stream_ids'] = ids; cached_publish(out/rel, identity, trace)
            rr, mm = decision_metrics(g['time_ns'], trace, ids, d['cases'], recipe, method); records += rr; summaries += mm
            m = next(x for x in mm if x['cohort'] == 'ALL')
            log('%s | %s: before5m %d/384; before10m %d/384; within180s %d/384; normal alarms %d; FA/h %.5f; delay %.2f s', role, DISPLAY[method], m['before5m'], m['before10m'], m['detected_180s'], m['normal_alarms'], m['FA_per_hour'], m['capped_mean_delay_180s'])
            supported = np.flatnonzero(trace['available'][0])
            coverage.append(dict(role=role, method=method, observation_rows=len(g['time_ns']), normal_supported_rows=len(supported), first_normal_support_s=(int(g['time_ns'][supported[0]])-int(g['time_ns'][0]))/1e9 if len(supported) else '', normal_supported_fraction=len(supported)/len(g['time_ns']), cases_without_first180s_support=sum(x['first180s_supported_fraction'] == 0 for x in rr), cases_retained=len(rr)))
            diagnostics.append(normal_diagnostics(g, trace, d['cases'], recipe, method))
            # These methods have threshold-independent internal features/state.
            # Screening-feedback PADS is intentionally excluded: changing its
            # threshold would require a fresh stateful replay, not a rescore.
            for setting in [x for x in sensitivity if x['method'] == method]:
                raw = trace['raw_score']
                if method == PRIMARY[0]:
                    h = setting['guard']
                    candidate = np.isfinite(raw) & (raw > h)
                    from src.independent.statistics import reports
                    test_trace = dict(available=np.isfinite(raw), alarm=reports(g['time_ns'], candidate))
                else:
                    test_trace = make_trace(g['time_ns'], raw, setting['guard'])
                _, rows = decision_metrics(g['time_ns'], test_trace, ids, d['cases'], recipe, method)
                sensitivity_results.extend(dict(**row, normal_FIT_quantile=setting['normal_FIT_quantile'], primary=setting['primary'], guard=setting['guard']) for row in rows)
            timing.append(dict(role=role, method=method, elapsed_s=time.perf_counter()-started, cache_reused=bool(reused)))
        original = selected_trace(selected, role, g, ids); rr, mm = decision_metrics(g['time_ns'], original, ids, d['cases'], recipe, 'PME_GSD_FROZEN')
        records += rr; summaries += mm
        save_npz(out/'published_traces'/role/'PME_GSD_FROZEN.npz', time_ns=g['time_ns'], stream_ids=ids, **original)
        write_csv(out/'results/CASE_METRICS.csv', records); write_csv(out/'results/ROLE_COHORT_METRICS.csv', summaries)
        write_csv(out/'audit/SUPPORT_COVERAGE.csv', coverage); write_csv(out/'audit/TIMING.csv', timing)
        write_csv(out/'results/PAIRED_NORMAL_DIAGNOSTICS.csv', diagnostics)
        write_csv(out/'results/ALL_DECLARED_OPERATING_POINTS.csv', sensitivity_results)
        write_json(out/'audit/COMPLETED_ROLES.json', dict(roles=sorted({x['role'] for x in summaries}), signature=signature))
    for role, expected in [('DEVELOPMENT_VALIDATION', (154, 269, 345, 0)), ('INSPECTED_CROSS_DAY_CHECK', (169, 236, 321, 0))]:
        r = next(x for x in summaries if x['method'] == 'PME_GSD_FROZEN' and x['role'] == role and x['cohort'] == 'ALL')
        if tuple(r[x] for x in ('before5m', 'before10m', 'detected_180s', 'normal_alarms')) != expected:
            raise ValueError('Selected-method regression changed')
    write_csv(out/'results/MAIN_PUBLISHED_COMPARISON.csv', [x for x in summaries if x['role'] != 'DEVELOPMENT_FIT' and x['cohort'] == 'ALL'])
    markdown_tables(out, summaries)
    write_json(out/'audit/SOURCE_AND_EQUATION_MAP.json', read_config(root/'configs/comparisons/texcup_published_sources.yaml'))
    write_json(out/'audit/READ_INPUT_LEDGER.json', dict(foundation=foundation.record, selected=selected.record))
    summary = dict(passed=True, stage_number=13, repair_version=c['version'], parent_artifact=selected.record,
        primary_comparators=4, independent_papers=2, standard_supervised_controls=1,
        faithful_author_reproductions=0, attack_histories_per_method=1152,
        reference_values_read=False, proposed_modules_used_by_comparators=False,
        neural_training_run=False, forest_training_run=True,
        scientific_claim_review_required=True, tests=tests, signature=signature,
        interpretation='Input-adapted published families and one fixed independent forest. Performance, support and background alarms must all be reviewed; no SOTA superiority guarantee.')
    write_json(out/'audit/PUBLISHED_COMPARISON_SUMMARY.json', summary)
    log('Comparison V2 complete. Review PAPER_TABLES.md, PAIRED_NORMAL_DIAGNOSTICS.csv, SUPPORT_COVERAGE.csv and all declared operating points before claims.')
    return summary
