"""Component deletions, frozen calibration and cache integrity contracts."""
import copy
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from src.config import load_configuration, read_config
from src.experiments import policies
from src.experiments.texcup_ablations import (check_registration, rebase_inputs,
    predict_long_bounded, run_variants, paired_changes, read_selected_outputs)
from src.utils.provenance import sha256_file, write_json

ROOT = Path(__file__).resolve().parents[1]


def fixture():
    st = np.arange(120, dtype=np.int64) * 1000000000
    lt = st[::5]; n = len(lt)
    inputs = dict(time_ns=lt, z=np.full((1, n), 1.5), available=np.ones((1, n), bool),
                  quality=np.full((1, n), .7), direction=np.ones((1, n, 2)),
                  gain_factor=np.full((1, n), .8), fit_factor=np.full((1, n), .9))
    cal = dict(default=dict(global_guard=.3, moving_guard=.1),
               persistence_3=dict(support_cutoff=.5))
    return st, inputs, np.zeros((1, n)), cal


class AblationTests(unittest.TestCase):
    def test_original_ablation_stage_remains_available(self):
        bundle = load_configuration(ROOT, ROOT / 'configs/project.yaml', stage_override='texcup_contribution_ablations')
        self.assertEqual(bundle['project']['stage'], 'texcup_contribution_ablations')
        config = read_config(ROOT / 'configs/experiments/texcup_ablations.yaml')
        check_registration(config)

    def test_registration_rejects_external_scoring_or_search(self):
        config = read_config(ROOT / 'configs/experiments/texcup_ablations.yaml')
        for key, value in [('dataset', 'URBANNAV'), ('training_run', True), ('search_run', True)]:
            changed = copy.deepcopy(config); changed[key] = value
            with self.assertRaises(ValueError): check_registration(changed)

    def test_long_only_cannot_receive_short_corroboration(self):
        st, inp, bins, cal = fixture(); ln = np.full_like(inp['z'], .8)
        a = policies.run(inp, bins, st, ln, np.zeros((1, len(st))), cal, 'NO_SHORT')
        b = policies.run(inp, bins, st, ln, np.full((1, len(st)), 5.), cal, 'NO_SHORT')
        np.testing.assert_array_equal(a['alarm'], b['alarm'])
        np.testing.assert_allclose(a['score'], b['score'], equal_nan=True)

    def test_short_only_ignores_long_evidence_and_readout(self):
        st, inp, bins, cal = fixture(); sn = np.full((1, len(st)), 1.1)
        a = policies.run(inp, bins, st, np.zeros_like(inp['z']), sn, cal, 'NO_LONG')
        changed = dict(inp, z=np.full_like(inp['z'], -100.))
        b = policies.run(changed, bins, st, np.full_like(inp['z'], 100.), sn, cal, 'NO_LONG')
        np.testing.assert_array_equal(a['alarm'], b['alarm'])

    def test_direct_decision_has_no_short_persistence(self):
        st, inp, bins, cal = fixture(); sn = np.zeros((1, len(st))); sn[0, 20] = 2.
        direct = policies.run(inp, bins, st, np.zeros_like(inp['z']), sn, cal, 'STANDARD')
        short = policies.run(inp, bins, st, np.zeros_like(inp['z']), sn, cal, 'NO_LONG')
        self.assertTrue(direct['alarm'][0, 20]); self.assertFalse(short['alarm'].any())

    def test_full_policy_matches_canonical_selected_states(self):
        st, inp, bins, cal = fixture()
        model = dict(long_guard=2., short_guard=3., global_guard=.3, moving_guard=.1,
                     support_cutoff=.5, accumulation=policies.PARAMS,
                     anchors=dict(long=.01, short=.1))
        prepared = dict(PROTECTED=inp, ORDINARY=inp, bins=bins, short_time_ns=st,
                        long_raw=np.ones_like(inp['z']), ordinary_raw=np.ones_like(inp['z']),
                        short_raw=np.full((1, len(st)), 2.))
        calibration = dict(PROTECTED=cal, ORDINARY=cal, ordinary_neural_guard=2.,
                           protected_neural_guard=2., short_neural_guard=3.)
        specs = read_config(ROOT / 'configs/experiments/texcup_ablations.yaml')['comparisons']
        result = run_variants(prepared, calibration, model, specs)
        self.assertEqual(len(result), 5)
        self.assertGreater(result['PME_GSD_FULL']['alarm'].sum(), 0)

    def test_rebase_preserves_underlying_force_error_quality(self):
        st, inp, bins, cal = fixture()
        old = dict(centers=[1., 2., 3.], scales=[2., 3., 4.], gain_scale=3., remaining_scale=4.)
        target = dict(centers=[2., 1., 0.], scales=[1., 2., 3.], gain_scale=6., remaining_scale=2.)
        value = rebase_inputs(inp, bins, old, target)
        np.testing.assert_allclose(value['z'], 2.)
        np.testing.assert_array_equal(value['available'], inp['available'])
        reverse = rebase_inputs(value, bins, target, old)
        for key in ('z', 'gain_factor', 'fit_factor', 'quality'):
            np.testing.assert_allclose(reverse[key], inp[key], atol=1e-14)

    def test_bounded_predict_matches_whole_batch_and_masks_unsupported(self):
        st, inp, bins, cal = fixture()
        inp = {k: v if k == 'time_ns' else np.repeat(v, 3, axis=0) for k, v in inp.items()}
        inp['available'][1, 4] = False
        rng = np.random.default_rng(1)
        nets = [dict(W1=rng.normal(size=(91, 4)), b1=np.zeros(4), W2=np.eye(4),
                     b2=np.zeros(4), W3=np.ones((4, 1)), b3=np.zeros(1))]
        a = predict_long_bounded(nets, inp, batch=1)
        b = predict_long_bounded(nets, inp, batch=24)
        np.testing.assert_allclose(a, b, equal_nan=True)
        self.assertTrue(np.isnan(a[1, 4]))

    def test_modified_operational_cache_is_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d); p = root / 'inference/full/role__batch_0000.npz'
            p.parent.mkdir(parents=True)
            t = np.arange(3, dtype=np.int64)
            np.savez_compressed(p, time_ns=t, long_time_ns=t, stream_ids=['role'],
                                short_readout=np.zeros((1, 3)), long_readout=np.zeros((1, 3)),
                                long_standardized=np.zeros((1, 3)), long_quality=np.zeros((1, 3)))
            row = dict(path=p.relative_to(root).as_posix(), size_bytes=p.stat().st_size, sha256=sha256_file(p))
            write_json(root / 'review/package_manifest.json', dict(files=[]))
            write_json(root / 'review/archive_scope.json', dict(omitted_inference_array_files=[row]))
            actual = read_selected_outputs(root, 'role', np.array(['role']), t, t, [])
            self.assertEqual(actual['short'].shape, (1, 3))
            with p.open('ab') as stream: stream.write(b'changed')
            with self.assertRaises(ValueError):
                read_selected_outputs(root, 'role', np.array(['role']), t, t, [])

    def test_pairing_retains_both_directions_of_case_changes(self):
        rows = []
        for role in ('DEVELOPMENT_VALIDATION', 'INSPECTED_CROSS_DAY_CHECK'):
            for method in ('PME_GSD_FULL', 'PME_ORDINARY_SCALE', 'LONG_ONLY', 'SHORT_ONLY', 'DIRECT_READOUT_DECISIONS'):
                for i in range(384):
                    good = i % 2 == (0 if method == 'PME_GSD_FULL' else 1)
                    rows.append(dict(role=role, method=method, case_id=str(i),
                                     before5m=good, before10m=good, detected_180s=good))
        result = paired_changes(rows)
        self.assertEqual(len(result), 24)
        self.assertTrue(all(r['full_only_successes'] == r['ablation_only_successes'] == 192 for r in result))


if __name__ == '__main__': unittest.main()
