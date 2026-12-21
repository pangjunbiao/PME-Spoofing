"""Reuse unchanged FIT artifacts; never choose checkpoints using held results."""
import ast
import json
import shutil
from pathlib import Path

import numpy as np
import torch

from src.config import read_config
from src.data.texcup import child, read_csv, require
from src.models.backbones import make_model
from src.utils.provenance import sha256_file, write_json


MATH_FILES = (
    'src/experiments/representations.py', 'src/experiments/policies.py',
    'src/experiments/specifications.py', 'src/experiments/selection.py',
    'src/evidence/pme.py', 'src/evidence/short_physics.py',
    'src/evidence/mechanism.py', 'src/models/readouts.py',
    'src/models/backbones.py', 'src/training/calibrate.py',
    'src/training/targets.py', 'src/detection/gsd.py',
    'src/baselines/sequential.py', 'src/data/operational_loader.py',
    'src/imu/factors.py', 'src/imu/context.py',
    'src/evaluation/labels.py', 'src/evaluation/cohorts.py',
)
MATCHED_CONFIGS = (
    'configs/comparisons/decision_rules.yaml',
    'configs/comparisons/neural_baselines.yaml',
    'configs/comparisons/ablations.yaml',
    'configs/comparisons/same_backbone.yaml',
    'configs/method/frozen_reference.yaml',
    'configs/method/pme_gsd.yaml', 'configs/evaluation/metrics.yaml',
)
TRAINING_FIELDS = (
    'seed_groups', 'epochs', 'widths', 'learning_rates', 'batch_sizes',
    'weight_decay', 'gradient_clip_norm', 'minimum_updates_per_epoch',
    'prediction_batch_size', 'representation_batch_streams',
    'inference_dtype', 'inference_device', 'target', 'normal_population',
    'class_mass', 'attack_weighting', 'normalization', 'backbone_transfer_scope',
)


def _json(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def _function(path, name):
    tree = ast.parse(Path(path).read_text(encoding='utf-8-sig'))
    return next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == name)


def validate_recipe(root, previous, config):
    """Only the separately fitted short-MLP recipe may change."""
    old = read_config(previous / 'code_snapshot/configs/training.yaml')
    for name in TRAINING_FIELDS:
        require(config[name] == old[name], 'Cannot reuse changed training setting: ' + name)
    old_dtype = old['training_dtype']
    old_long_dtype = old_dtype['LONG'] if isinstance(old_dtype, dict) else old_dtype
    require(config['training_dtype']['LONG'] == old_long_dtype,
            'Cannot reuse changed long training dtype')
    for name in MATH_FILES:
        require(sha256_file(root / name) == sha256_file(previous / 'code_snapshot' / name),
                'Cannot reuse changed mathematical source: ' + name)
    for name in MATCHED_CONFIGS:
        require(read_config(root / name) == read_config(previous / 'code_snapshot' / name),
                'Cannot reuse changed configuration: ' + name)
    new_path, old_path = root / 'src/training/fit.py', previous / 'code_snapshot/src/training/fit.py'
    for name in ('examples', 'windows', 'state_hash', 'predict'):
        require(ast.dump(_function(new_path, name)) == ast.dump(_function(old_path, name)),
                'Cannot reuse changed population/inference function: ' + name)
    current, prior = _function(new_path, 'fit_one'), _function(old_path, 'fit_one')
    # The restored short trainer returns early. The long trainer below it is unchanged.
    if current.body and isinstance(current.body[0], ast.If) and 'MLP_SHORT' in ast.dump(current.body[0].test):
        current.body = current.body[1:]
    require(ast.dump(current) == ast.dump(prior), 'Cannot reuse changed long fitting procedure')


class LearningReuse:
    def __init__(self, root, out, pin, config, foundation_record, log):
        self.root, self.out, self.log = Path(root), Path(out), log
        self.source = child(self.root / 'outputs', pin['run_id'])
        require(self.source.is_dir(), 'Previous Learning output folder is missing: ' + str(self.source))
        for name, field in (('run_manifest.json', 'manifest_sha256'),
                            ('review/package_manifest.json', 'package_manifest_sha256')):
            require(sha256_file(self.source / name) == pin[field], 'Previous Learning record changed: ' + name)
        manifest = _json(self.source / 'run_manifest.json')
        require(manifest['run_id'] == pin['run_id'] and manifest['exit_code'] == 0 and
                manifest['status'] == 'LEARNING_BASELINES_AND_MATCHED_CONTROLS_COMPLETED_REQUIRES_REVIEW',
                'Previous Learning run is incomplete')
        rows = _json(self.source / 'review/package_manifest.json')['files']
        self.files = {r['path']: r for r in rows}
        require(len(self.files) == len(rows), 'Duplicate previous package entries')
        for row in rows:
            self._verified(row)
        self.summary = _json(self.source / 'audit/LEARNING_SUMMARY.json')
        require(self.summary['passed'] and self.summary['F5_passed'] and
                self.summary['models_fitted'] == 72 and self.summary['omitted_required_trials'] == 0,
                'Previous Learning coverage failed')
        require(self.summary['foundation_artifact']['manifest_sha256'] == foundation_record['manifest_sha256'],
                'Cannot reuse artifacts from a different foundation')
        validate_recipe(self.root, self.source, config)
        self.ledger = _json(self.source / 'calibration/FROZEN_BEFORE_ROLE_EVALUATION.json')
        require(sha256_file(self.source / 'calibration/FROZEN_BEFORE_ROLE_EVALUATION.json') ==
                self.summary['calibration_ledger_sha256'], 'Previous FIT ledger changed')
        require(self.ledger['held_results_used'] is False, 'Previous fitting used held results')
        scope = _json(self.source / 'review/archive_scope.json')
        self.representations = scope['omitted_representation_files']
        require(len(self.representations) == 51 and len({r['path'] for r in self.representations}) == 51,
                'Expected all 51 original feature batches')
        self.origin = dict(stage_name=manifest['stage_name'], run_id=manifest['run_id'],
                           manifest_sha256=pin['manifest_sha256'],
                           package_manifest_sha256=pin['package_manifest_sha256'])
        self.reused_models = 0
        self.reused_representations = []
        write_json(out / 'audit/REUSE_REGISTRATION.json', dict(
            source=self.origin, selected_by='fixed source identity, never held performance',
            expected_long_checkpoints=54, expected_feature_batches=51,
            short_readouts_fitted_again=18, original_artifacts_modified=False))
        self.log('Verified previous Learning source and unchanged long recipe; 54 long checkpoints will be reused.')

    def _verified(self, row):
        path = child(self.source, row['path'])
        require(path.is_file() and not path.is_symlink(), 'Missing reusable artifact: ' + str(path))
        require(path.stat().st_size == int(row['size_bytes']) and sha256_file(path) == row['sha256'],
                'Reusable artifact hash/size changed: ' + row['path'])
        return path

    def check_representations(self):
        for row in self.representations:
            try:
                self._verified(row)
            except (OSError, ValueError) as error:
                raise ValueError('The original complete Learning output must remain in outputs/. '
                                 'Its REVIEW ZIP excludes the 51 feature batches. Restore the full '
                                 'original folder, or explicitly set learning_reuse.yaml enabled=false '
                                 'for a complete recomputation. ' + str(error))

    def role_files(self, role_id):
        rows = sorted((r for r in self.representations if
                       Path(r['path']).name.startswith(role_id + '__batch_')), key=lambda r: r['path'])
        require(len(rows) == 17, 'Expected 17 feature batches for ' + role_id)
        result = []
        for row in rows:
            source = self._verified(row)
            target = child(self.out, row['path'])
            require(not target.exists(), 'Feature destination already exists: ' + str(target))
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(str(source), str(target))
            require(sha256_file(target) == row['sha256'], 'Feature copy changed')
            result.append(target)
            self.reused_representations.append(row)
        write_json(self.out / 'audit/REUSED_FEATURE_BATCHES.json', self.reused_representations)
        self.log('%s: reused all %d verified operational feature batches.', role_id, len(result))
        return result

    def long_model(self, repetition, job, kind, seed, train, config, checkpoint):
        require(kind != 'MLP_SHORT' and not job.endswith('SHORT'), 'Short models must be fitted again')
        meta = dict(self.ledger['repetitions'][repetition]['models'][job]['replicas'][
            self.ledger['repetitions'][repetition]['seeds'].index(seed)])
        require(meta['seed'] == seed and meta['kind'] == kind, 'Reused checkpoint identity differs')
        y = train[1]
        require(meta['normal_rows'] == int((y == 0).sum()) and
                meta['positive_rows'] == int((y == 1).sum()), 'Reused checkpoint population differs')
        relative = 'fitting/model_artifacts/%s/%s/seed_%d.pt' % (repetition, job, seed)
        source = self._verified(self.files[relative])
        require(sha256_file(source) == meta['checkpoint_sha256'], 'Checkpoint differs from FIT ledger')
        state = torch.load(str(source), map_location='cpu', weights_only=True)
        require(all(bool(torch.isfinite(value).all()) for value in state.values()), 'Nonfinite reused model')
        model = make_model(kind, config['widths'][kind]).cpu().double()
        model.load_state_dict(state, strict=True)
        checkpoint = Path(checkpoint)
        require(not checkpoint.exists(), 'Reused checkpoint destination already exists')
        checkpoint.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(str(source), str(checkpoint))
        meta.update(training_reused=True, origin_run_id=self.origin['run_id'])
        write_json(checkpoint.with_suffix('.json'), meta)
        history_row = self.files[relative[:-3] + '.csv']
        history_path = self._verified(history_row)
        shutil.copyfile(str(history_path), str(checkpoint.with_suffix('.csv')))
        history = read_csv(history_path)
        self.reused_models += 1
        self.log('%s %s seed %d: verified checkpoint reused; no long retraining.', repetition, job, seed)
        return model.eval(), meta, history

    def normal_transforms(self):
        return _json(self.source / 'calibration/normal_transforms.json')

    def common_selection(self):
        value = _json(self.source / 'calibration/COMMON_FIT_SELECTION.json')
        require(value['selected'] == self.ledger['common_rules'], 'Common FIT selection differs from ledger')
        return value['selected'], value['trials']

    def verify_mechanism(self, roles):
        """Recompute all saved fixed-design tests, including the unfloored scale."""
        rows = read_csv(self.source / 'audit/F5_declared_span_scale.csv')
        require(len(rows) == 81, 'Expected 81 F5 windows/templates')
        role_ids = {r['role']: r['role_id'] for r in roles}
        for row in rows:
            relative = 'audit/F5_fixed_design/%s/%s' % (role_ids[row['role']], row['matrix_artifact'])
            source = self._verified(self.files[relative])
            with np.load(source, allow_pickle=False) as saved:
                b, bp, q = saved['B_before'], saved['B_after'], saved['noise_basis']
                bank, coefficients = saved['drift_bank'], saved['injection_coefficients']
                change = bank[int(row['template'])] @ coefficients
                scale = max(1., float(np.max(np.abs(bp))), float(np.max(np.abs(b))))
                require(np.max(np.abs(bp - b - change)) <= 2e-10 * scale, 'F5 injection differs')
                require(np.max(np.abs(q.T @ q - np.eye(q.shape[1])) ) < 1e-9, 'F5 basis not orthogonal')
                require(q.shape[1] == int(row['noise_rank']), 'F5 rank differs')
                before, after = b - q @ (q.T @ b), bp - q @ (q.T @ bp)
                for name, observed in (('before', before), ('after', after)):
                    require(np.max(np.abs(observed - saved['projected_' + name])) <= 2e-10 * scale,
                            'F5 stored projected operator differs')
                    value = max(0., float(np.linalg.eigvalsh(observed.T @ observed)[0]))
                    nu, floor = float(row['residual_divisor']), float(row['scale_floor_' + name])
                    require(nu > 0 and floor > 0, 'Invalid F5 scale settings')
                    require(abs(value - float(row['J_perp_' + name])) <= 2e-9 * max(1., value),
                            'F5 protected cost differs')
                    raw = np.sqrt(value / nu)
                    require(abs(raw - float(row['unfloored_protected_scale_' + name])) <= 2e-8 * max(1., raw),
                            'F5 unfloored scale differs')
                    require(abs(max(floor, raw) - float(row['final_scale_' + name])) <= 2e-8 * max(1., raw),
                            'F5 final scale differs')
                difference = float(np.max(np.abs(before - after)))
                require(difference <= float(row['numeric_tolerance']), 'F5 invariance failed')
                require(row['passed'] == 'True' and row['fixed_design_hash_match'] == 'True',
                        'Original F5 check did not pass')
                row.update(passed=True, matrix_reverified=True,
                           recomputed_projected_difference=difference, origin_run_id=self.origin['run_id'])
            target = child(self.out, relative)
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(str(source), str(target))
        return rows
