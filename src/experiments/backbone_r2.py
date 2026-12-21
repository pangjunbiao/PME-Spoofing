"""Frozen MLP/CfC factorial replay under the accepted B decision setting.

Both architectures keep their own frozen readouts and neural normalization.
Only GSD normal-FIT guards/support cutoffs are recalibrated for r=2. Complete
r=3 histories, unchanged direct controls, and accepted B MLP histories are
regression references. No models are trained and no evaluation setting is chosen.
"""
import argparse
import copy
import logging
import shutil
import sys
import traceback
import uuid
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from src.config import read_config
from src.experiments import backbone_r2_reference as reference
from src.experiments.backbone_r2_io import (
    require, digest, atomic_file, write_json, read_json, write_csv, review_zip)
from src.experiments.backbone_effect import evaluate_decisions
from src.experiments.gsd_controls import run_direct
from src.experiments.policies import guard as neural_guard
from src.experiments.texcup_ablations import rebase_inputs
from src.experiments.texcup_release import input_for
from src.independent.io import Reviewed
from src.training.calibrate import load_frozen

PREFIX = 'TEX-CUP_READOUT_ARCHITECTURES_R2_'
ARCHITECTURES = ('MLP', 'CFC')
SCALES = ('ORDINARY', 'PROTECTED')
EVAL_ROLES = ('DEVELOPMENT_VALIDATION', 'INSPECTED_CROSS_DAY_CHECK')
METRICS = ('before5m', 'before10m', 'detected_180s', 'normal_alarms',
           'FA_per_hour', 'capped_mean_delay_180s')
OWN_FILES = ('tools/supplementary_r2/run.py', 'src/experiments/backbone_r2.py',
             'src/experiments/backbone_r2_reference.py',
             'src/experiments/backbone_r2_io.py',
             'configs/experiments/backbone_r2.json', 'configs/experiments/supplementary_r2_dependencies.json',
             'tools/supplementary_r2/README_URDU.md', 'tests/test_backbone_r2_protocol.py')


class AcceptedR2(Reviewed):
    def __init__(self, root, pin, log):
        self.folder = Path(root) / 'outputs' / pin['run_id']; self.used = []
        for name, key in (('run_manifest.json', 'manifest_sha256'),
                          ('audit/REVIEW_CONTENTS.json', 'package_manifest_sha256')):
            p = self.folder / name
            require(p.is_file() and not p.is_symlink() and digest(p) == pin[key],
                    'Accepted r=2 ablation identity missing/changed: ' + str(p))
        self.run = read_json(self.folder / 'run_manifest.json')
        require(self.run['status'] == 'COMPLETED_REQUIRES_REVIEW'
                and self.run['exit_code'] == 0 and self.run['parameters'] == reference_values(),
                'Accepted r=2 ablation did not complete under B')
        rows = read_json(self.folder / 'audit/REVIEW_CONTENTS.json')['files']
        self.entries = {r['path']: r for r in rows}
        require(len(self.entries) == len(rows), 'Duplicate r=2 artifact paths')
        self.record = dict(pin, used_artifacts=self.used)
        log('Accepted r=2 MLP reference verified: %s', pin['run_id'])


def reference_values():
    return dict(tau_s=30., kappa=.25, eta=.5, persistence_rows=2)


def cells():
    return [(b, s, p) for b in ARCHITECTURES for s, p in
            (('ORDINARY', 'DIRECT'), ('PROTECTED', 'DIRECT'),
             ('ORDINARY', 'GSD'), ('PROTECTED', 'GSD'))]


def key_for(backbone, scale, decision):
    return '__'.join((backbone, scale, decision))


def base_models(original, ordinary_record, old_calibration):
    """Architecture-specific neural guards, common physical transform by scale."""
    result = {}
    for backbone in ARCHITECTURES:
        result[backbone] = {}
        for scale in SCALES:
            source = old_calibration[backbone][scale]
            require(source['held_outcomes_used'] is False,
                    'Historical calibration used evaluation outcomes')
            model = copy.deepcopy(original)
            model.update(normal_transform=(original['normal_transform'] if scale == 'PROTECTED'
                else ordinary_record['normal_transform']),
                long_guard=source['long_guard'], short_guard=source['short_guard'],
                global_guard=source['policy']['default']['global_guard'],
                moving_guard=source['policy']['default']['moving_guard'],
                support_cutoff=source['policy']['persistence_3']['support_cutoff'])
            require(model['long_guard'] > 0 and model['short_guard'] > 0,
                    'Invalid frozen neural normalization')
            result[backbone][scale] = model
    return result


def prepare(learning, backbone_parent, role, transforms, originals, normal_only=False):
    """No labels, onset times or expected alarms enter the operational interface."""
    data = learning.arrays('policy_inputs/' + role['role_id'] + '.npz')
    raw = backbone_parent.arrays('readouts/' + role['role'] + '.npz')
    ids = data['stream_ids']; st = data['short_time_ns']; lt = data['long_time_ns']
    require(len(ids) == 385 and len(set(ids.tolist())) == 385
            and str(ids[0]) == role['role_id'], 'One normal plus all 384 cases required')
    require(np.array_equal(raw['stream_ids'], ids)
            and np.array_equal(raw['short_time_ns'], st)
            and np.array_equal(raw['long_time_ns'], lt), 'Cached readout clock/order differs')
    bins = data['PROTECTED__motion_bin']
    inputs = {scale: rebase_inputs(input_for(data, scale), bins, transforms[scale],
              originals['MLP'][scale]['normal_transform']) for scale in SCALES}
    require(np.array_equal(inputs['ORDINARY']['available'], inputs['PROTECTED']['available']),
            'Scale intervention changed physical support')
    result = {}
    for architecture in ARCHITECTURES:
        short = raw[architecture + '__SHORT']
        require(not np.isinf(short).any()
                and np.array_equal(np.isfinite(short), raw['short_available']),
                'Short readout support differs: ' + architecture)
        for scale in SCALES:
            model = originals[architecture][scale]
            long = raw[architecture + '__' + scale]
            require(long.shape == bins.shape and not np.isinf(long).any(),
                    'Long readout shape/values differ')
            inp = inputs[scale]
            current_ids, current_bins = ids, bins
            ln = long / model['long_guard']; sn = short / model['short_guard']
            if normal_only:
                inp = {k: v if k == 'time_ns' else v[:1] for k, v in inp.items()}
                current_ids, current_bins, ln, sn = ids[:1], bins[:1], ln[:1], sn[:1]
            result[architecture, scale] = dict(inputs=inp, bins=current_bins,
                ids=current_ids, short_time=st, long_normalized=ln, short_normalized=sn)
    return result


def replay(prepared, model, count, decision):
    if decision == 'GSD':
        return reference.replay(prepared, model, count)
    require(decision == 'DIRECT', 'Unknown decision rule')
    return run_direct(prepared['inputs']['time_ns'], prepared['short_time'],
                      prepared['long_normalized'], prepared['short_normalized'])


def unpack(data):
    shape = tuple(int(x) for x in data['shape'])
    require(shape == (len(data['stream_ids']), len(data['time_ns'])), 'Invalid packed stream shape')
    result = dict(time_ns=data['time_ns'])
    for field in ('alarm', 'available'):
        result[field] = np.unpackbits(data[field + '_bits'], axis=1,
            count=shape[1], bitorder='little').astype(bool)
    return data['stream_ids'], result


def compare(trace, ids, old, label):
    expected_ids, expected = unpack(old)
    require(np.array_equal(ids, expected_ids)
            and np.array_equal(trace['time_ns'], expected['time_ns']), label + ': identity differs')
    for field in ('alarm', 'available'):
        require(np.array_equal(trace[field], expected[field]), label + ': ' + field + ' changed')
    return dict(reference=label, histories=len(ids), passed=True,
                alarm_mismatches=0, availability_mismatches=0)


def save_decisions(path, trace, ids):
    require(trace['alarm'].shape == trace['available'].shape
            and np.all(~trace['alarm'] | trace['available']), 'Unsupported emitted alarm')
    with atomic_file(path, binary=True) as f:
        np.savez_compressed(f, time_ns=trace['time_ns'], stream_ids=ids,
            shape=np.asarray(trace['alarm'].shape, np.int64),
            alarm_bits=np.packbits(trace['alarm'], axis=1, bitorder='little'),
            available_bits=np.packbits(trace['available'], axis=1, bitorder='little'))


def display_cell(name):
    b, s, p = name.split('__')
    return ('CfC' if b == 'CFC' else b, s.title(), 'GSD' if p == 'GSD' else 'Direct')


def write_tables(out, summaries, config):
    lookup = {(r['role'], r['method']): r for r in summaries if r['cohort'] == 'ALL'}
    main = config['main_cells']; full = [key_for(*cell) for cell in cells()]
    for name, names, label, caption in (
            ('MAIN', main, 'tab:backbone_comparison', 'Detection performance across neural readouts.'),
            ('FULL_FACTORIAL', full, 'tab:readout_full_factorial', 'Complete scale and decision comparison across neural readouts.')):
        csv_rows = []
        for role in EVAL_ROLES:
            lines = ['| Readout | Scale | Decision | Before 5 m | Before 10 m | Within 180 s | NA | FA/h | Delay (s) |',
                     '|---|---|---|---:|---:|---:|---:|---:|---:|']
            for method in names:
                r = lookup[role, method]; b, s, p = display_cell(method)
                lines.append('| %s | %s | %s | %d/384 | %d/384 | %d/384 | %d | %.2f | %.2f |' % (
                    b, s, p, r['before5m'], r['before10m'], r['detected_180s'],
                    r['normal_alarms'], r['FA_per_hour'], r['capped_mean_delay_180s']))
                csv_rows.append(dict(readout=b, scale=s, decision=p, **r))
            with atomic_file(out / 'tables' / (name + '_' + role + '.md')) as f:
                f.write('\n'.join(lines) + '\n')
        write_csv(out / 'tables' / ('TEXCUP_READOUT_R2_' + name + '.csv'), csv_rows)
        tex = [r'\begin{table*}[!t]', r'\caption{' + caption + '}', r'\label{' + label + '}',
               r'\centering', r'\footnotesize', r'\setlength{\tabcolsep}{1pt}',
               r'\renewcommand{\arraystretch}{1.12}',
               r'\begin{tabular*}{\textwidth}{@{\extracolsep{\fill}}lll*{12}{r}@{}}',
               r'\toprule', r'& & & \multicolumn{6}{c}{\textbf{9 May: development validation}}',
               r'& \multicolumn{6}{c}{\textbf{12 May: inspected cross-day check}} \\',
               r'\cmidrule(lr){4-9}\cmidrule(lr){10-15}',
               r'\textbf{Readout} & \textbf{Scale} & \textbf{Decision}']
        headings = [r'\textbf{5 m}$\uparrow$', r'\textbf{10 m}$\uparrow$',
                    r'\textbf{180 s}$\uparrow$', r'\textbf{NA}$\downarrow$',
                    r'\textbf{FA/h}$\downarrow$', r'\textbf{Delay (s)}$\downarrow$']
        tex += ['& ' + ' & '.join(headings * 2) + r' \\', r'\midrule']
        for method in names:
            highlight = name == 'MAIN' and method == 'MLP__PROTECTED__GSD'
            if highlight:
                tex.append(r'\midrule')
            values = list(display_cell(method))
            for role in EVAL_ROLES:
                r = lookup[role, method]
                values += [str(r[k]) for k in METRICS[:4]]
                values += ['%.2f' % r[k] for k in METRICS[4:]]
            if highlight:
                values = [r'\textbf{' + v + '}' for v in values]
            tex.append(' & '.join(values) + r' \\')
        tex += [r'\bottomrule', r'\end{tabular*}', r'\end{table*}', '']
        with atomic_file(out / 'tables' / ('TEXCUP_READOUT_R2_' + name + '.tex')) as f:
            f.write('\n'.join(tex))


def paired_effects(rows, summaries):
    lookup = {(r['role'], r['method']): r for r in summaries if r['cohort'] == 'ALL'}
    output = []
    for role in EVAL_ROLES:
        for b in ARCHITECTURES:
            for effect, left, right in (
                ('SCALE_WITH_DIRECT', ('ORDINARY', 'DIRECT'), ('PROTECTED', 'DIRECT')),
                ('SCALE_WITH_GSD', ('ORDINARY', 'GSD'), ('PROTECTED', 'GSD')),
                ('GSD_WITH_ORDINARY', ('ORDINARY', 'DIRECT'), ('ORDINARY', 'GSD')),
                ('GSD_WITH_PROTECTED', ('PROTECTED', 'DIRECT'), ('PROTECTED', 'GSD'))):
                lk, rk = key_for(b, *left), key_for(b, *right)
                a = {r['case_id']: r for r in rows if r['role'] == role and r['method'] == lk}
                z = {r['case_id']: r for r in rows if r['role'] == role and r['method'] == rk}
                require(set(a) == set(z) and len(a) == 384, 'Unpaired factorial cases')
                for metric in METRICS[:3]:
                    gained = sum(z[k][metric] and not a[k][metric] for k in a)
                    lost = sum(a[k][metric] and not z[k][metric] for k in a)
                    output.append(dict(role=role, readout=b, effect=effect, metric=metric,
                        left=lk, right=rk, gained=gained, lost=lost, net=gained-lost,
                        normal_alarm_change=lookup[role, rk]['normal_alarms']-lookup[role, lk]['normal_alarms'],
                        delay_change_s=lookup[role, rk]['capped_mean_delay_180s']-lookup[role, lk]['capped_mean_delay_180s'],
                        independent_driving_trials=False))
    return output


def claim_checks(out, summaries):
    lookup = {(r['role'], r['method']): r for r in summaries if r['cohort'] == 'ALL'}
    checks = []
    for role in EVAL_ROLES:
        md = lookup[role, 'MLP__ORDINARY__DIRECT']; mg = lookup[role, 'MLP__PROTECTED__GSD']
        cd = lookup[role, 'CFC__ORDINARY__DIRECT']; cg = lookup[role, 'CFC__PROTECTED__GSD']
        checks.append(dict(role=role,
            MLP_combined_design_fewer_normal_alarms=mg['normal_alarms'] < md['normal_alarms'],
            MLP_combined_design_more_before5m=mg['before5m'] > md['before5m'],
            MLP_combined_design_more_before10m=mg['before10m'] > md['before10m'],
            MLP_combined_design_lower_delay=mg['capped_mean_delay_180s'] < md['capped_mean_delay_180s'],
            CFC_combined_design_fewer_normal_alarms=cg['normal_alarms'] < cd['normal_alarms'],
            CFC_combined_design_fewer_before10m=cg['before10m'] < cd['before10m'],
            CFC_combined_design_fewer_within180s=cg['detected_180s'] < cd['detected_180s'],
            CFC_combined_design_higher_delay=cg['capped_mean_delay_180s'] > cd['capped_mean_delay_180s'],
            protected_GSD_MLP_more_before5m=mg['before5m'] > cg['before5m'],
            protected_GSD_MLP_more_before10m=mg['before10m'] > cg['before10m'],
            protected_GSD_MLP_lower_delay=mg['capped_mean_delay_180s'] < cg['capped_mean_delay_180s'],
            protected_GSD_MLP_zero_observed_normal_alarms=mg['normal_alarms'] == 0,
            protected_GSD_CFC_more_within180s=cg['detected_180s'] > mg['detected_180s']))
    write_json(out / 'audit/SUBSECTION_CLAIM_CHECKS.json', checks)
    lines = ['# B-setting readout architecture replay', '',
        'r is a GSD persistence/corroboration parameter, not an MLP or CfC architecture parameter. '
        'Both GSD readout families use r=2 here. Direct cells have no r parameter.', '',
        'The main table has four paired configurations. The full factorial table contains all eight. '
        'The main pairs change both scaling and decision logic; use the factorial controls for '
        'individual component effects. These readouts are within the proposed physical evidence '
        'pipeline, distinct from standalone independent neural baselines.', '',
        'All neural weights and normalization guards were retained. Architecture-specific '
        'GSD guards/support cutoffs were frozen on one unique normal FIT history before replay. '
        'No neural training, architecture selection or new setting search ran.', '',
        'Every old A cell, every unchanged direct cell, and both accepted B MLP scaling variants '
        'were checked using complete alarm and availability histories.', '',
        'Use the following checks before updating the subsection. False is an observed outcome, '
        'not a failed software check; do not retain an old statement that is false:']
    for r in checks:
        lines += ['', '## ' + r['role']]
        lines += ['- %s: %s' % (k, v) for k, v in r.items() if k != 'role']
    lines += ['', 'Keep the 12 May role named inspected cross-day check. B was retained after '
        'inspection of both dates. This activity neither creates a new blind test nor establishes '
        'universal superiority of an architecture. All outcomes and all cases are retained.']
    with atomic_file(out / 'REPORT.md') as f:
        f.write('\n'.join(lines) + '\n')


def execute(root, out, config, log):
    require(config['dataset'] == 'TEX_CUP_ONLY' and config['parameters'] == reference_values()
            and config['protocol'] == 'NORMAL_FIT_RECALIBRATED'
            and config['support_quantile'] == .9
            and not config['neural_training'] and not config['search_run'], 'Fixed B protocol changed')
    require(config['main_cells'] == ['MLP__ORDINARY__DIRECT', 'CFC__ORDINARY__DIRECT',
            'CFC__PROTECTED__GSD', 'MLP__PROTECTED__GSD']
            and [r['role'] for r in config['roles']] == ['DEVELOPMENT_FIT'] + list(EVAL_ROLES),
            'Registered role coverage or main table cells changed')
    learning = Reviewed(root, config['learning_parent'], log)
    backbone = Reviewed(root, config['backbone_parent'], log)
    accepted = AcceptedR2(root, config['accepted_r2_ablation'], log)
    bindings = read_json(root / 'configs/experiments/supplementary_r2_dependencies.json')
    require(digest(root / 'src/experiments/backbone_r2_reference.py')
            == bindings['accepted_reference_source']['sha256'],
            'Accepted B calibration/replay reference changed')
    for relative, expected in bindings['math_sources'].items():
        require((root / relative).is_file() and digest(root / relative) == expected,
                'Accepted mathematical source changed: ' + relative)
    original, unused_weights = load_frozen(root,
        read_config(root / 'configs/method/frozen_reference.yaml')['payload_manifest_sha256'])
    original_a = accepted.json('calibration/ORIGINAL_A_MODELS.json')
    require(original == original_a['PROTECTED'], 'Original selected physical/model identity differs')
    old_calibration = backbone.json('calibration/FROZEN_BEFORE_EVALUATION.json')
    require(old_calibration['held_outcomes_used'] is False
            and old_calibration['paired_policies_reuse_identical_weights'] is True,
            'Original paired fitting identity differs')
    ordinary_record = accepted.json('calibration/ORDINARY_READOUT_PROVENANCE.json')
    require(ordinary_record['seeds'] == [17, 29, 43]
            and ordinary_record['held_results_used_for_selection'] is False,
            'Ordinary-scale matching readout provenance differs')
    originals = base_models(original, ordinary_record, old_calibration['calibration'])
    transforms = learning.json('calibration/FROZEN_BEFORE_ROLE_EVALUATION.json')['normal_transforms']
    normal = prepare(learning, backbone, config['roles'][0], transforms, originals, normal_only=True)
    models = {b: {} for b in ARCHITECTURES}; audits = {b: {} for b in ARCHITECTURES}
    for b in ARCHITECTURES:
        for scale in SCALES:
            p = normal[b, scale]; base = originals[b][scale]
            lg = neural_guard(p['long_normalized'][0] * base['long_guard'], p['inputs']['available'][0])
            sg = neural_guard(p['short_normalized'][0] * base['short_guard'],
                              np.isfinite(p['short_normalized'][0]))
            require(np.isclose(lg, base['long_guard'], rtol=2e-5, atol=1e-7)
                    and np.isclose(sg, base['short_guard'], rtol=2e-5, atol=1e-7),
                    'Frozen neural guard differs from normal FIT: ' + b + '/' + scale)
            models[b][scale], audits[b][scale] = reference.calibrate(p, base,
                config['parameters'], config['support_quantile'])
    locked = out / 'calibration/FROZEN_BEFORE_EVALUATION.json'
    write_json(locked, dict(parameters=config['parameters'], models=models, audits=audits,
        normal_FIT_only=True, neural_weights_changed=False, neural_guards_changed=False,
        evaluation_outcomes_used=False))
    lock_sha = digest(locked)
    accepted_b = accepted.json('calibration/FROZEN_BEFORE_EVALUATION.json')
    for scale in SCALES:
        require(models['MLP'][scale] == accepted_b['models'][scale],
                'MLP B calibration differs from the accepted ablation: ' + scale)
    write_json(out / 'calibration/ORIGINAL_A_MODELS.json', originals)
    log('Four architecture/scale calibrations frozen on unique normal FIT; all neural guards retained.')
    for b in ARCHITECTURES:
        log('%s short-support cutoff at r=2: %.12g', b, models[b]['PROTECTED']['support_cutoff'])
    written = []; regressions = []
    accepted_methods = {('MLP', 'PROTECTED', 'GSD'): 'PME_GSD_FULL',
                        ('MLP', 'ORDINARY', 'GSD'): 'PME_ORDINARY_SCALE',
                        ('MLP', 'PROTECTED', 'DIRECT'): 'DIRECT_READOUT_DECISIONS'}
    for role in config['roles'][1:]:
        prepared = prepare(learning, backbone, role, transforms, originals)
        label = role['role']
        for b, scale, decision in cells():
            name = key_for(b, scale, decision); p = prepared[b, scale]
            old = backbone.arrays('decisions/' + label + '/' + name + '.npz')
            a = replay(p, originals[b][scale], 3, decision)
            regressions.append(compare(a, p['ids'], old, label + '/A/' + name))
            trace = replay(p, models[b][scale], 2, decision)
            if decision == 'DIRECT':
                regressions.append(compare(trace, p['ids'], old, label + '/DIRECT_UNCHANGED/' + name))
            if (b, scale, decision) in accepted_methods:
                method = accepted_methods[b, scale, decision]
                regressions.append(compare(trace, p['ids'], accepted.arrays(
                    'decisions/' + label + '/' + method + '.npz'), label + '/ACCEPTED_B/' + name))
            path = out / 'decisions' / label / (name + '.npz')
            save_decisions(path, trace, p['ids']); written.append((role, name, path))
        require(digest(locked) == lock_sha, 'Calibration changed during decision replay')
        log('%s: eight B streams saved, 385 histories each; A, direct and B controls passed.', label)
    # Open onset/deadline metadata only after every new operational stream exists.
    recipe = read_config(root / 'configs/attacks/existing_v1.yaml')['protocol']
    write_json(out / 'protocol/ATTACK_PROTOCOL.json', recipe)
    catalog = reference.case_catalog(backbone, config['roles'][1:], recipe)
    all_rows = []; summaries = []
    from src.data.attack_profiles import distance
    for role, name, path in written:
        with np.load(str(path), allow_pickle=False) as z:
            ids, trace = unpack({k: z[k] for k in z.files})
        cases, deadlines = catalog[role['role']]
        rows, metrics = evaluate_decisions(trace, ids, cases, deadlines, role['role'], name)
        for row in rows:
            age = row['full_followup_delay_s']
            value = None if age is None else float(distance(age, row['family'],
                row['nominal_plateau_rate_mps'], recipe))
            row['added_displacement_at_alarm_m'] = value
            for budget in (5, 10):
                require(row['before%dm' % budget] == (value is not None and value < budget),
                        'Continuous displacement/deadline accounting differs')
        write_csv(out / 'case_metrics' / role['role'] / (name + '.csv'), rows)
        all_rows.extend(rows); summaries.extend(metrics)
        r = next(r for r in metrics if r['cohort'] == 'ALL')
        log('%s | %s: before5m %d/384; before10m %d/384; within180s %d/384; '
            'normal alarms %d; FA/h %.5f; delay %.2f s', role['role'], name,
            r['before5m'], r['before10m'], r['detected_180s'], r['normal_alarms'],
            r['FA_per_hour'], r['capped_mean_delay_180s'])
    require(len(all_rows) == 6144 and len(summaries) == 48 and len(regressions) == 30,
            'Incomplete factorial replay/evaluation')
    write_csv(out / 'results/CASE_METRICS.csv', all_rows)
    write_csv(out / 'results/ROLE_COHORT_METRICS.csv', summaries)
    write_csv(out / 'results/PAIRED_FACTORIAL_EFFECTS.csv', paired_effects(all_rows, summaries))
    write_json(out / 'audit/COMPLETE_STREAM_REGRESSIONS.json', regressions)
    write_tables(out, summaries, config)
    claim_checks(out, summaries)
    write_json(out / 'audit/INPUT_LEDGER.json', dict(learning=learning.record,
        backbone=backbone.record, accepted_r2_ablation=accepted.record))
    require(digest(locked) == lock_sha, 'Calibration changed during offline evaluation')
    for relative in OWN_FILES + tuple(bindings['math_sources']):
        target = out / 'code_snapshot' / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(str(root / relative), str(target))
    write_json(out / 'audit/SOURCE_BINDING.json', dict(math_sources=bindings['math_sources'],
        delivered_files={p: digest(root / p) for p in OWN_FILES}))
    return dict(passed=True, parameters=config['parameters'], dataset='TEX_CUP_ONLY',
        configurations=8, main_configurations=4, evaluation_roles=2,
        attack_records=len(all_rows), complete_stream_regressions=len(regressions),
        regression_histories=sum(r['histories'] for r in regressions),
        neural_training=False, architecture_search=False, setting_search=False,
        independent_blind_test=False, normal_FIT_calibration_sha256=lock_sha,
        all_case_denominators_retained=True, original_results_unchanged=True)


def main(project_root, argv=None, output_parent=None):
    parser = argparse.ArgumentParser(description='Frozen MLP/CfC r=2 replay; no neural training')
    parser.add_argument('--check-only', action='store_true', help='Check parent manifests and numerical sources only')
    args = parser.parse_args(argv)
    root = Path(project_root).resolve()
    config = read_json(root / 'configs/experiments/backbone_r2.json')
    if args.check_only:
        for key in ('learning_parent', 'backbone_parent'):
            Reviewed(root, config[key], print_log)
        AcceptedR2(root, config['accepted_r2_ablation'], print_log)
        bindings = read_json(root / 'configs/experiments/supplementary_r2_dependencies.json')
        require(digest(root / 'src/experiments/backbone_r2_reference.py')
                == bindings['accepted_reference_source']['sha256'], 'Accepted numerical reference changed')
        for rel, expected in bindings['math_sources'].items():
            require((root / rel).is_file() and digest(root / rel) == expected, 'Numerical source differs: ' + rel)
        print('Parent/source checks: PASSED. No replay or fitting ran.')
        return 0
    run_id = PREFIX + datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ_') + uuid.uuid4().hex[:6]
    out = (Path(output_parent) if output_parent is not None else root / 'outputs') / run_id; out.mkdir(parents=True, exist_ok=False)
    logger = logging.getLogger(run_id); logger.setLevel(logging.INFO); logger.propagate = False
    handlers = [logging.StreamHandler(sys.stdout), logging.FileHandler(str(out / 'run_log.txt'), encoding='utf-8')]
    for h in handlers:
        h.setFormatter(logging.Formatter('%(asctime)s %(levelname)s %(message)s')); logger.addHandler(h)
    status = 'FAILED_REQUIRES_REVIEW'; code = 1
    try:
        logger.info('Neural readout architectures at B/r=2: frozen readouts; eight cells; no training or search.')
        logger.info('Results folder: %s', out)
        result = execute(root, out, config, logger.info)
        write_json(out / 'audit/SUMMARY.json', result)
        code = 0; status = 'COMPLETED_REQUIRES_REVIEW'
        logger.info('Completed: 6144 evaluation records; all 30 full-history regressions passed.')
        logger.info('Main paper table: %s', out / 'tables/TEXCUP_READOUT_R2_MAIN.tex')
        logger.info('Supplementary factorial table: %s', out / 'tables/TEXCUP_READOUT_R2_FULL_FACTORIAL.tex')
    except Exception:
        failure = traceback.format_exc()
        with atomic_file(out / 'audit/FAILURE.txt') as f:
            f.write(failure)
        logger.error('Readout replay did not complete:\n%s', failure)
    write_json(out / 'run_manifest.json', dict(run_id=run_id, status=status, exit_code=code,
        parameters=config['parameters'], version=config['version'], neural_training=False))
    logger.info('Run status: %s', status)
    for h in handlers:
        h.flush(); logger.removeHandler(h); h.close()
    archive = review_zip(out)
    print('REVIEW ZIP VERIFIED: ' + str(archive))
    print('RESULTS FOLDER: ' + str(out))
    return code


def print_log(fmt, *values):
    print(fmt % values if values else fmt)
