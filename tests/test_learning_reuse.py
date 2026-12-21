"""Reuse must preserve identities and reject changed evidence or fitting rules."""
import copy
import json
import shutil
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from src.config import read_config
from src.data.texcup import write_csv
from src.experiments.reuse import LearningReuse, MATH_FILES, MATCHED_CONFIGS, _function
from src.models.backbones import make_model, parameter_count
from src.training.fit import state_hash
from src.utils.provenance import make_review_zip, sha256_file, write_json

ROOT = Path(__file__).resolve().parents[1]


class ReuseTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.source = self.root / 'outputs/fixture'
        self.out = self.root / 'outputs/new_run'
        self.out.mkdir(parents=True)
        self.config = read_config(ROOT / 'configs/training.yaml')
        for name in set(MATH_FILES + MATCHED_CONFIGS + ('src/training/fit.py',)):
            p = self.root / name
            p.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(str(ROOT / name), str(p))
            p = self.source / 'code_snapshot' / name
            p.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(str(ROOT / name), str(p))
        old_fit = self.source / 'code_snapshot/src/training/fit.py'
        lines = old_fit.read_text().splitlines(keepends=True)
        conditional = _function(old_fit, 'fit_one').body[0]
        del lines[conditional.lineno - 1:conditional.end_lineno]
        old_fit.write_text(''.join(lines))
        old_config = copy.deepcopy(self.config)
        old_config['training_dtype'] = 'float32'
        write_json(self.source / 'code_snapshot/configs/training.yaml', old_config)
        torch.manual_seed(101)
        self.net = make_model('MLP_LONG', 4)
        model_dir = self.source / 'fitting/model_artifacts/REPETITION_1/PROTECTED_MLP'
        model_dir.mkdir(parents=True)
        checkpoint = model_dir / 'seed_101.pt'
        torch.save(self.net.state_dict(), str(checkpoint))
        self.meta = dict(seed=101, kind='MLP_LONG', width=4, parameters=parameter_count(self.net),
                         normal_rows=2, positive_rows=2, epochs=20, learning_rate=.003,
                         initial_sha256=state_hash(self.net.state_dict()),
                         checkpoint_sha256=sha256_file(checkpoint))
        write_json(checkpoint.with_suffix('.json'), self.meta)
        write_csv(checkpoint.with_suffix('.csv'), [dict(kind='MLP_LONG', seed=101, epoch=1,
                                                      mean_loss=.5, updates=8)])
        ledger = dict(held_results_used=False, common_rules={}, normal_transforms={},
                      repetitions={'REPETITION_1': dict(seeds=[101, 103, 107],
                          models={'PROTECTED_MLP': dict(replicas=[self.meta])})})
        write_json(self.source / 'calibration/FROZEN_BEFORE_ROLE_EVALUATION.json', ledger)
        write_json(self.source / 'calibration/normal_transforms.json', {})
        write_json(self.source / 'calibration/COMMON_FIT_SELECTION.json', dict(selected={}, trials=[]))
        self.foundation = dict(manifest_sha256='a' * 64)
        write_json(self.source / 'audit/LEARNING_SUMMARY.json', dict(
            passed=True, F5_passed=True, models_fitted=72, omitted_required_trials=0,
            foundation_artifact=self.foundation,
            calibration_ledger_sha256=sha256_file(self.source / 'calibration/FROZEN_BEFORE_ROLE_EVALUATION.json')))
        representations = []
        for role in ('first', 'second', 'third'):
            for batch in range(17):
                p = self.source / ('representations/full/%s__batch_%04d.npz' % (role, batch * 24))
                p.parent.mkdir(parents=True, exist_ok=True)
                np.savez_compressed(p, stream_ids=np.asarray(['example']), long_time_ns=np.arange(3))
                representations.append(self.row(p))
        write_json(self.source / 'review/archive_scope.json', dict(omitted_representation_files=representations))
        write_json(self.source / 'run_manifest.json', dict(run_id='fixture', exit_code=0,
            stage_name='Learning, Baselines and Matched Controls',
            status='LEARNING_BASELINES_AND_MATCHED_CONTROLS_COMPLETED_REQUIRES_REVIEW'))
        files = [self.row(p) for p in self.source.rglob('*') if p.is_file() and
                 'representations' not in p.parts]
        write_json(self.source / 'review/package_manifest.json', dict(files=files))
        self.pin = dict(run_id='fixture', manifest_sha256=sha256_file(self.source / 'run_manifest.json'),
                        package_manifest_sha256=sha256_file(self.source / 'review/package_manifest.json'))

    def row(self, p):
        return dict(path=p.relative_to(self.source).as_posix(), size_bytes=p.stat().st_size,
                    sha256=sha256_file(p))

    def reuse(self):
        return LearningReuse(self.root, self.out, self.pin, self.config, self.foundation, lambda *a: None)

    def population(self):
        return np.zeros((4, 13, 7), np.float32), np.asarray([0, 0, 1, 1]), np.full(4, .25)

    def test_checkpoint_reuse_preserves_bytes_and_predictions(self):
        reuse = self.reuse()
        destination = self.root / 'models/new.pt'
        model, meta, history = reuse.long_model('REPETITION_1', 'PROTECTED_MLP', 'MLP_LONG',
                                               101, self.population(), self.config, destination)
        self.assertEqual(sha256_file(destination), self.meta['checkpoint_sha256'])
        x = torch.randn(3, 13, 7, dtype=torch.float64)
        with torch.no_grad():
            np.testing.assert_array_equal(model(x).numpy(), self.net.double()(x).numpy())
        self.assertTrue(meta['training_reused'])
        self.assertEqual(len(history), 1)
        self.assertEqual(reuse.reused_models, 1)

    def test_short_models_cannot_be_reused(self):
        with self.assertRaisesRegex(ValueError, 'Short models'):
            self.reuse().long_model('REPETITION_1', 'PROTECTED_MLP', 'MLP_SHORT',
                                   101, self.population(), self.config, self.root / 'model.pt')

    def test_changed_training_budget_is_rejected(self):
        self.config = copy.deepcopy(self.config)
        self.config['epochs']['MLP_LONG'] += 1
        with self.assertRaisesRegex(ValueError, 'changed training setting'):
            self.reuse()

    def test_changed_mathematical_source_is_rejected(self):
        path = self.root / 'src/evidence/pme.py'
        path.write_text(path.read_text() + '\n# altered source\n')
        with self.assertRaisesRegex(ValueError, 'changed mathematical source'):
            self.reuse()

    def test_changed_checkpoint_is_rejected(self):
        p = self.source / 'fitting/model_artifacts/REPETITION_1/PROTECTED_MLP/seed_101.pt'
        with p.open('ab') as f:
            f.write(b'changed')
        with self.assertRaisesRegex(ValueError, 'hash/size changed'):
            self.reuse()

    def test_changed_training_population_is_rejected(self):
        x, y, p = self.population()
        y[0] = 1
        with self.assertRaisesRegex(ValueError, 'population differs'):
            self.reuse().long_model('REPETITION_1', 'PROTECTED_MLP', 'MLP_LONG',
                                   101, (x, y, p), self.config, self.root / 'model.pt')

    def test_verified_feature_batches_are_copied_without_changing_source(self):
        reuse = self.reuse()
        reuse.check_representations()
        files = reuse.role_files('first')
        self.assertEqual(len(files), 17)
        for p in files:
            self.assertEqual(sha256_file(p), sha256_file(self.source / p.relative_to(self.out)))

    def test_missing_feature_cache_has_actionable_diagnostic(self):
        reuse = self.reuse()
        (self.source / reuse.representations[0]['path']).unlink()
        with self.assertRaisesRegex(ValueError, 'REVIEW ZIP excludes the 51'):
            reuse.check_representations()

    def test_partial_review_cache_is_not_reported_complete(self):
        p = self.out / 'predictions/REPETITION_1/first.npz'
        p.parent.mkdir(parents=True)
        np.savez_compressed(p, scores=np.ones(3))
        make_review_zip(self.out, 'partial')
        scope = json.loads((self.out / 'review/archive_scope.json').read_text())
        self.assertFalse(scope['normalized_readout_cache_complete'])
        self.assertFalse(scope['policy_input_cache_complete'])

    def test_complete_review_cache_is_included(self):
        for rep in range(3):
            for role in range(3):
                p = self.out / ('predictions/REPETITION_%d/role_%d.npz' % (rep, role))
                p.parent.mkdir(parents=True, exist_ok=True)
                np.savez_compressed(p, scores=np.ones(3))
        for role in range(3):
            p = self.out / ('policy_inputs/role_%d.npz' % role)
            p.parent.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(p, times=np.arange(3))
        make_review_zip(self.out, 'complete')
        scope = json.loads((self.out / 'review/archive_scope.json').read_text())
        self.assertTrue(scope['normalized_readout_cache_complete'])
        self.assertTrue(scope['policy_input_cache_complete'])
        manifest = json.loads((self.out / 'review/package_manifest.json').read_text())
        self.assertEqual(sum(r['path'].startswith(('predictions/', 'policy_inputs/'))
                             for r in manifest['files']), 12)


if __name__ == '__main__':
    unittest.main(verbosity=2)
