"""Mechanism counterchecks and causal checks; no labels or fitted examples."""
import csv
import tempfile
import unittest
from pathlib import Path

import numpy as np
from src.experiments import supplement_mechanism_causality as study
from src.evidence import pme, mechanism


def design():
    rng = np.random.RandomState(41)
    N = rng.normal(size=(22, 2))
    N[-2:] = np.eye(2) / 3.
    G = rng.normal(size=(3, 22, 2))
    G[:, -2:] = 0.
    Q = pme.orthogonal_basis(np.concatenate([N] + list(G), axis=1))
    return dict(G=G, Q0=pme.orthogonal_basis(N), noise_Q=Q, noise_divisor=11,
                noise_rank=Q.shape[1], normal_rows=20, motion_bin=0,
                indices=np.arange(20), directions=rng.normal(size=(20, 2)),
                weights=np.ones(20), design=np.array([np.c_[N, g] for g in G]))


def trace():
    t = np.arange(21, dtype=np.int64)
    result = dict(time_ns=t, long_time_ns=t[::5])
    for key in study.SHORT_FIELDS:
        result[key] = np.zeros((1, len(t)), bool if key in ('alarm', 'available', 'short_supported') else float)
    result['short_features'] = np.zeros((1, len(t), 13), np.float32)
    for key in study.LONG_FIELDS:
        result[key] = np.zeros((1, len(t[::5])), bool if key in ('long_candidate', 'long_ready', 'corroboration') else float)
    return result


class SupplementChecks(unittest.TestCase):
    def test_declared_span_preserves_unfloored_and_final_scale(self):
        w = design()
        B = np.random.RandomState(5).normal(size=(22, 2))
        B[-2:] = 0.
        for j in (-1, 0, 1, 2):
            for a in study.AMPLITUDES:
                r = study.protected_check(B, w, .1, a, j)
                self.assertTrue(r['passed'])
                self.assertLess(r['unfloored_scale_absolute_change'], 1e-10)

    def test_outside_span_change_is_not_protected(self):
        w = design()
        full, _, _ = np.linalg.svd(w['noise_Q'], full_matrices=True)
        outside = full[:, w['noise_rank']:w['noise_rank'] + 2]
        _, before = mechanism.scale_measurement(np.zeros((22, 2)), w, .01)
        _, after = mechanism.scale_measurement(outside, w, .01)
        self.assertGreater(after['unfloored_protected_scale'], before['unfloored_protected_scale'] + .1)
        self.assertGreater(after['final_scale'], before['final_scale'])

    def test_floor_does_not_replace_unfloored_check(self):
        w = design()
        B = np.random.RandomState(9).normal(size=(22, 2))
        r = study.protected_check(B, w, 100., 8., 1)
        self.assertTrue(r['floor_active'])
        self.assertTrue(r['passed'])
        self.assertEqual(r['final_scale_before'], 100.)
        self.assertLess(r['unfloored_scale_absolute_change'], 1e-10)

    def test_geometry_fingerprint_detects_changed_weights(self):
        w = design()
        digest = mechanism.design_hash(w)
        w['weights'][0] *= 2.
        self.assertNotEqual(digest, mechanism.design_hash(w))

    def test_future_gnss_intervention_leaves_all_past_inputs_unchanged(self):
        g = dict(time_ns=np.arange(50, dtype=np.int64) * 10**9,
                 position_EN_m=np.zeros((50, 2)), usable=np.ones(50, bool),
                 position_scale_m=np.ones(50), receiver_mode=np.ones(50, np.int8))
        changed = study.alter_future_gnss(g, 25)
        self.assertEqual(study.history_hash(g, 25), study.history_hash(changed, 25))
        self.assertFalse(np.array_equal(g['position_EN_m'][25:], changed['position_EN_m'][25:]))
        self.assertFalse(np.array_equal(g['usable'][25:], changed['usable'][25:]))

    def test_future_output_changes_are_ignored_only_after_cut(self):
        a, b = trace(), trace()
        b['score'][:, 11:] = 99.
        b['long_evidence'][:, 3:] = 99.
        self.assertTrue(all(r['passed'] for r in study.compare_prefix(a, b, 10)))

    def test_past_alarm_difference_fails(self):
        a, b = trace(), trace()
        b['alarm'][0, 5] = True
        records = study.compare_prefix(a, b, 10)
        self.assertFalse(next(r for r in records if r['field'] == 'alarm')['passed'])

    def test_future_leak_canary_in_past_evidence_fails(self):
        a, b = trace(), trace()
        b['long_evidence'][0, 1] = 1.
        records = study.compare_prefix(a, b, 10)
        self.assertFalse(next(r for r in records if r['field'] == 'long_evidence')['passed'])

    def test_append_only_output_prefix_has_identical_history(self):
        a, b = trace(), trace()
        b['time_ns'] = b['time_ns'][:11]
        b['long_time_ns'] = b['long_time_ns'][:3]
        for key in study.SHORT_FIELDS:
            b[key] = b[key][:, :11]
        for key in study.LONG_FIELDS:
            b[key] = b[key][:, :3]
        self.assertTrue(all(r['passed'] for r in study.compare_prefix(a, b, 10)))

    def test_native_future_changes_preserve_nontrivial_context(self):
        t = np.arange(7101, dtype=np.int64) * 10_000_000
        imu = dict(time_ns=t, force_mps2=np.tile([0., 0., 9.80665], (len(t), 1)),
                   gyro_radps=np.zeros((len(t), 3)), row_flags=np.zeros(len(t), np.uint8))
        q = np.arange(71, dtype=np.int64) * 10**9
        startup = dict(effective_gyro_zero_native_radps=[0., 0., 0.])
        force = dict(CALIBRATED_FACTOR=dict(bias=[0., 0., 0.], quantile=1., cov=np.eye(3).tolist()))
        forest = dict(left=np.array([[-1]]), right=np.array([[-1]]), feature=np.array([[0]]),
                      threshold=np.array([[0.]]), probability=np.array([[.99]]), max_depth=np.array(0))
        f0, c0 = study.native_prefix(imu, q, 0, len(t), startup, force, forest, lambda *a: None)
        changed = {k: v.copy() for k, v in imu.items()}
        future = t > q[35]
        changed['force_mps2'][future] += [5., -3., 2.]
        changed['gyro_radps'][future] += [.03, .01, -.02]
        changed['row_flags'][np.flatnonzero(future)[::11]] |= 1
        f1, c1 = study.native_prefix(changed, q[:36], 0, len(t), startup, force, forest, lambda *a: None)
        self.assertTrue(c0['ready'][:36].any())
        for a, b in ((f1, study.prefix_rows(f0, 36)), (c1, study.prefix_rows(c0, 36))):
            self.assertTrue(all(r['passed'] for r in study.audit.check_arrays(a, b, tuple(b))))

    def test_heterogeneous_audit_fields_are_preserved(self):
        with tempfile.TemporaryDirectory() as folder:
            p = Path(folder) / 'checks.csv'
            study.write_csv(p, [dict(field='score', passed=True), dict(field='factor', passed=True, future_samples=10)])
            with p.open(encoding='utf-8-sig', newline='') as f:
                rows = list(csv.DictReader(f))
            self.assertEqual(rows[1]['future_samples'], '10')


if __name__ == '__main__':
    unittest.main()
