"""Equation equivalence, causal support, screening and saved-run integrity."""
import copy
import unittest
from pathlib import Path
import numpy as np
from src.config import read_config, load_configuration
from src.published_texcup import motion, mm_vidc, pads
from src.published_texcup.runner import registration, source_audit, primary_guard, selected_trace, save_npz, cached_publish, cache_load
from src.baselines.published import pads_core, loda
ROOT = Path(__file__).resolve().parents[1]


def fixture(n=100, irregular=False):
    dt = np.ones(n)
    if irregular: dt[::3] = .8; dt[1::3] = 1.2
    t = np.cumsum(dt)-dt[0]; tn = (t*1e9).astype(np.int64)+1_500_000_000_000_000_000
    g = dict(time_ns=tn, position_EN_m=np.c_[2*t+.1*t*t, np.zeros(n)], usable=np.ones(n, bool), position_scale_m=np.full(n, .02))
    ph = dict(time_ns=tn, dt_s=np.r_[0., np.diff(t)], available=np.r_[False, np.ones(n-1, bool)], segment=np.zeros(n, int),
        body_acceleration_mps2=np.tile([.2, 0.], (n, 1)), acceleration_local_mps2=np.tile([.2, 0.], (n, 1)), relative_yaw_rad=np.zeros(n), interval_heading_rad=np.zeros(n))
    return g, ph


def settings(): return read_config(ROOT/'configs/experiments/published_texcup.yaml')['pads']


def histogram():
    return dict(center=np.zeros(4), scale=np.ones(4), projections=np.eye(4), edges=np.tile([-100., 0., 100.], (4, 1)), density=np.tile([.001, .01], (4, 1)), bins=np.full(4, 2, int))


def model(guard=20.):
    return dict(endpoint_tolerance_m=[.1, .1], GP=dict(length_s=5., nugget=.2, amplitude_m2=[1., 1.]), raw_guard=guard, score_origin=0.)


class PublishedTests(unittest.TestCase):
    def test_default_and_previous_named_stages(self):
        c = load_configuration(ROOT, ROOT/'configs/project.yaml', stage_override='texcup_published_detector_comparisons')
        self.assertEqual(c['project']['stage'], 'texcup_published_detector_comparisons')
        self.assertEqual(len(c['suite']['implemented_stages']), 14)
        for stage in c['suite']['implemented_stages']:
            self.assertEqual(load_configuration(ROOT, ROOT/'configs/project.yaml', stage_override=stage)['project']['stage'], stage)

    def test_source_count_and_no_fake_fidelity(self):
        c = read_config(ROOT/'configs/experiments/published_texcup.yaml'); registration(c)
        for key, value in [('independent_paper_count', 3), ('held_outcome_selection', True), ('faithful_author_reproductions', True), ('dataset', 'URBANNAV')]:
            changed = copy.deepcopy(c); changed[key] = value
            with self.assertRaises(ValueError): registration(changed)

    def test_no_proposed_dependency(self): self.assertTrue(source_audit(ROOT)['passed'])

    def test_matched_interval_average_constant_acceleration(self):
        for irregular in (False, True):
            g, ph = fixture(irregular=irregular); w = mm_vidc.windows(g, ph, g['position_EN_m'][None]); finite = w[np.isfinite(w)]
            self.assertGreater(len(finite), 100); np.testing.assert_allclose(finite, 0., atol=3e-8)

    def test_common_global_rotation_does_not_change_residual(self):
        g, ph = fixture(); w = mm_vidc.windows(g, ph, g['position_EN_m'][None]); angle = .8
        R = np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])
        rotated = dict(g, position_EN_m=g['position_EN_m']@R.T)
        np.testing.assert_allclose(w, mm_vidc.windows(rotated, ph, rotated['position_EN_m'][None]), equal_nan=True, atol=1e-10)

    def test_source_iid_equation14(self):
        rng = np.random.RandomState(18); t = np.arange(15, dtype=np.int64)*10**9; x = rng.normal(size=(3, 15, 10, 2))
        c = dict(center=np.zeros(20), cholesky=np.eye(20)*2.)
        for order in (1, 2):
            s = mm_vidc.statistic(t, x, c, order); H = np.vander(np.arange(10.), order+1, increasing=True)
            theta = np.linalg.solve(H.T@H, H.T@x[0, -1]); expected = np.sum(theta*(H.T@H@theta))/4.
            self.assertAlmostEqual(s[0, -1], expected, places=11)

    def test_gls_matches_dense_likelihood_improvement(self):
        rng = np.random.RandomState(4); t = np.arange(15, dtype=np.int64)*10**9; x = rng.normal(size=(1, 15, 10, 2))
        A = rng.normal(size=(20, 20)); C = A@A.T+np.eye(20); center = rng.normal(size=20)
        H = np.kron(np.vander(np.arange(10.), 3, increasing=True), np.eye(2)); y = x[0, -1].ravel()-center; inv = np.linalg.inv(C)
        theta = np.linalg.solve(H.T@inv@H, H.T@inv@y)
        expected = y@inv@y-(y-H@theta)@inv@(y-H@theta)
        result = mm_vidc.statistic(t, x, dict(center=center, cholesky=np.linalg.cholesky(C)), 2)
        self.assertAlmostEqual(result[0, -1], expected, places=10)

    def test_nested_polynomial_energy(self):
        rng = np.random.RandomState(5); t = np.arange(20, dtype=np.int64)*10**9; x = rng.normal(size=(2, 20, 10, 2))
        c = dict(center=np.zeros(20), cholesky=np.eye(20)); a, b, full = [mm_vidc.statistic(t, x, c, order) for order in (1, 2, None)]
        ok = np.isfinite(a); self.assertTrue(np.all(a[ok] <= b[ok]+1e-10)); self.assertTrue(np.all(b[ok] <= full[ok]+1e-10))

    def test_support_break_invalidates_window(self):
        g, ph = fixture(); ph['available'][40] = False; ph['segment'][40:] = 1
        self.assertFalse(np.isfinite(mm_vidc.windows(g, ph, g['position_EN_m'][None])[0, 45]).any())

    def test_mm_causal_append(self):
        g, ph = fixture(); full = mm_vidc.windows(g, ph, g['position_EN_m'][None]); gg = {k: v[:70] for k, v in g.items()}; pp = {k: v[:70] for k, v in ph.items()}
        np.testing.assert_allclose(full[:, :70], mm_vidc.windows(gg, pp, gg['position_EN_m'][None]), equal_nan=True, atol=0)

    def test_stationary_positions_do_not_supply_heading(self):
        g, ph = fixture(); p = np.zeros_like(g['position_EN_m'])
        self.assertFalse(np.isfinite(motion.heading_offsets(g, p, ph)).any())
        self.assertFalse(np.isfinite(mm_vidc.windows(g, ph, p[None])).any())

    def test_endpoint_cache_matches_constrained_wls(self):
        rng = np.random.RandomState(14); cache = pads.Kernels(settings())
        for n in (3, 7, 15):
            t = np.arange(-n+1, 1, dtype=float); p = rng.normal(size=(n, 2)); target = rng.normal(size=2); eps = np.array([.1, .4])
            weights = cache.endpoint_weights(tuple(int(s*1e9) for s in t))
            expected = pads_core.constrained_polynomial(t, p, np.exp(-t*t), target, eps, 2)['endpoint']
            np.testing.assert_allclose(np.clip(weights@p, target-eps, target+eps), expected, atol=1e-10)

    def test_gp_cache_matches_kriging_kkt(self):
        t = np.arange(-10, 0, dtype=float); weights, variance = pads.Kernels(settings()).gp_weights(tuple(int(x*1e9) for x in t), 5., .2)
        K = np.exp(-.5*((t[:, None]-t[None])/5.)**2)+np.eye(10)*.2; c = np.exp(-.5*(t/5.)**2)
        expected = pads_core.residual_prediction(K, c, 1.2, np.c_[t, t*t])
        np.testing.assert_allclose(weights, expected['weights'], atol=1e-12); self.assertAlmostEqual(variance, expected['variance'], places=12)

    def test_fast_loda_matches_fitted_histograms(self):
        rng = np.random.RandomState(12); x = rng.normal(size=(120, 4)); hist, _ = loda.fit(x, minimum=12, maximum=16)
        points = np.r_[x, rng.normal(size=(30, 4))*12.]; fast = pads.FastLODA(hist)
        np.testing.assert_allclose([fast(v) for v in points], loda.score(hist, points), atol=1e-12)

    def test_fast_loda_edge_rule(self):
        hist = histogram(); fast = pads.FastLODA(hist)
        for v in (-101., -100., -1e-13, 0., 1e-13, 100., 101.): self.assertAlmostEqual(fast(np.full(4, v)), loda.score(hist, np.full(4, v)), places=12)

    def test_rejected_gnss_is_not_accepted_later_as_history(self):
        g, ph = fixture(); r, _ = pads.run(g, ph, settings(), model(1.), histogram()); hits = np.flatnonzero(r['candidate'])
        self.assertGreater(len(hits), 5); self.assertTrue(np.all(r['last_accepted_index'][hits] == hits[0]-1))

    def test_screening_and_report_wait_are_distinct(self):
        g, ph = fixture(n=180); r, _ = pads.run(g, ph, settings(), model(1.), histogram())
        self.assertGreater(r['candidate'].sum(), r['alarm'].sum()); self.assertTrue(np.all(np.diff(g['time_ns'][r['alarm']]) >= 60_000_000_000))

    def test_support_gap_preserves_reporting_wait(self):
        g, ph = fixture(n=180); ph['available'][25:28] = False; r, _ = pads.run(g, ph, settings(), model(1.), histogram())
        self.assertTrue(np.all(np.diff(g['time_ns'][r['alarm']]) >= 60_000_000_000))

    def test_prefix_resume_preserves_complete_state(self):
        g, ph = fixture(); p = g['position_EN_m'].copy(); p[40:, 1] += np.arange(60)*.1
        normal, states = pads.run(g, ph, settings(), model(5.), histogram(), checkpoint_indices=(40,))
        direct, _ = pads.run(dict(g, position_EN_m=p), ph, settings(), model(5.), histogram())
        resumed, _ = pads.run(dict(g, position_EN_m=p), ph, settings(), model(5.), histogram(), start=40, initial_state=states[40], prefix=normal)
        for key in ('available', 'candidate', 'alarm', 'score', 'features', 'last_accepted_index'): np.testing.assert_allclose(direct[key], resumed[key], atol=0, equal_nan=True)

    def test_pads_causal_append(self):
        g, ph = fixture(); full, _ = pads.run(g, ph, settings(), model(), histogram())
        short, _ = pads.run({k: v[:70] for k, v in g.items()}, {k: v[:70] for k, v in ph.items()}, settings(), model(), histogram())
        for key in ('features', 'alarm', 'available', 'score'): np.testing.assert_allclose(full[key][:70], short[key], equal_nan=True, atol=0)

    def test_empirical_guard_above_fit_maximum(self):
        x = np.linspace(0, 20, 150); self.assertTrue(np.all(x < primary_guard(x)))

    def test_source_cards_declare_adaptations(self):
        c = read_config(ROOT/'configs/comparisons/texcup_published_sources.yaml'); self.assertEqual(len(c['papers']), 2)
        self.assertTrue(all(not p['faithful_author_reproduction'] and p['equation_map'] and p['adaptations'] for p in c['papers']))

    def test_selected_little_bitorder_and_old_normal_id(self):
        t = np.arange(13, dtype=np.int64)*10**9; ids = np.asarray(['NORMAL']+['case_%03d'%i for i in range(384)])
        alarm = np.zeros((385, 13), bool); alarm[1, 1] = True; alarm[2, 9] = True; available = np.ones_like(alarm); old = ids.copy(); old[0] = 'OLD_ROLE_NORMAL'
        data = dict(time_ns=t, stream_ids=old, shape=np.array(alarm.shape), alarm_bits=np.packbits(alarm, axis=1, bitorder='little'), available_bits=np.packbits(available, axis=1, bitorder='little'))
        class Parent:
            def arrays(self, name): return data
        r = selected_trace(Parent(), 'EXAMPLE', dict(time_ns=t), ids)
        np.testing.assert_array_equal(r['alarm'], alarm); np.testing.assert_array_equal(r['available'], available)

    def test_cache_rejects_corruption_and_different_signatures(self):
        import tempfile
        with tempfile.TemporaryDirectory() as d:
            root = Path(d); rel = 'published_traces/ROLE/METHOD.npz'; p = root/'outputs/TEX-CUP_PUBLISHED_DETECTOR_COMPARISONS_EXAMPLE'/rel
            cached_publish(p, 'registered', dict(values=np.arange(4)))
            self.assertIsNotNone(cache_load(root, rel, 'registered')[0]); self.assertIsNone(cache_load(root, rel, 'other')[0])
            p.write_bytes(b'corrupted'); self.assertIsNone(cache_load(root, rel, 'registered')[0])

    def test_named_entrypoint_and_review_archive(self):
        import contextlib, io, json, shutil, tempfile, zipfile
        from unittest.mock import patch
        from src.pipeline import run_project
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            for folder in ('src', 'configs', 'tests'): shutil.copytree(ROOT/folder, root/folder, ignore=shutil.ignore_patterns('__pycache__'))
            shutil.copyfile(ROOT/'main.py', root/'main.py'); (root/'data').mkdir()
            environment = dict(warnings=[], requested_device_satisfied=True, selected_device='cpu', python={'version': 'test'}, packages={'selected': {'numpy': np.__version__, 'torch': 'not needed'}})
            with patch('src.pipeline.audit_environment', return_value=environment), patch('src.published_texcup.runner.run_published', return_value=dict(parent_artifact={'scope': 'dispatch test'}, passed=True)) as worker:
                with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()): code = run_project(root, ['--stage', 'texcup_published_detector_comparisons'])
            self.assertEqual(code, 0); self.assertEqual(worker.call_count, 1)
            manifest = json.loads(next((root/'outputs').glob('*/run_manifest.json')).read_text()); self.assertEqual(manifest['stage_number'], 13)
            self.assertFalse(manifest['neural_training_run'])
            with zipfile.ZipFile(manifest['review_zip']) as z: self.assertIsNone(z.testzip()); self.assertIn('run_manifest.json', z.namelist())


if __name__ == '__main__': unittest.main()
