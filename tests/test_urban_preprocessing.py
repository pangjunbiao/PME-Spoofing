"""Information boundaries, causal context and immutable attack populations."""
import tempfile
import unittest
from pathlib import Path
import numpy as np
from src.data.urban_preprocessing import (
    locate_source, choose_context_cutoff, calibrated_context, package_attacks,
    class_metrics, read_dated_receiver, C)
from src.utils.provenance import sha256_file


def factor_fixture(n=65):
    t = np.arange(n, dtype=np.int64)*int(1e9)+int(1600000000e9)
    return dict(time_ns=t, actual_duration_s=np.ones(n),
        anchor_index=np.maximum(0, np.arange(n)-1),
        beta_corrected_mps=np.tile([0., 0., -9.80665], (n, 1)),
        delta_R=np.tile(np.eye(3), (n, 1, 1)), available=np.ones(n, bool),
        uncertainty_region_shape_m2ps2=np.tile(np.eye(3), (n, 1, 1)))


def constant_forest(prob=.7):
    return dict(left=np.array([[-1]]),right=np.array([[-1]]),
        feature=np.array([[0]]),threshold=np.array([[0.]]),
        probability=np.array([[prob]]),max_depth=np.array(8))


class PreparationTests(unittest.TestCase):
    def sentence(self, body):
        checksum=0
        for c in body:checksum ^= ord(c)
        return '$'+body+'*%02X\r\n' % checksum

    def test_metadata_dates_gga_without_future_rmc(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'x.nmea';p.write_text(''.join(self.sentence(
                'GNGGA,0628%02d.00,2218.09277,N,11411.41989,E,2,12,0.60,4.7,M,-1.6,M,,0000' % s)
                for s in [44,45,46]),encoding='ascii')
            report,a=read_dated_receiver(p,'20210521')
            self.assertEqual(len(a['time_ns']),3)
            self.assertFalse(report['future_RMC_date_backfill'])
            np.testing.assert_array_equal(a['satellites'],12)

    def test_conflicting_acquisition_date_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'x.nmea';p.write_text(self.sentence(
                'GNRMC,062910.00,A,2218.12772,N,11411.39980,E,11.412,334.45,220521,,,D,V'),encoding='ascii')
            with self.assertRaises(ValueError):read_dated_receiver(p,'20210521')

    def test_proper_frame_rotation(self):
        np.testing.assert_array_equal(C@C.T, np.eye(3))
        self.assertEqual(np.linalg.det(C), 1.)

    def test_prefix_directory_and_identical_duplicates(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d); a=root/'1_drive/deep';a.mkdir(parents=True)
            f=a/'imu.csv';f.write_bytes(b'original');(root/'imu.csv').write_bytes(b'original')
            _, report=locate_source(root,'imu.csv',sha256_file(f))
            self.assertEqual(report['identical_copies'],2)

    def test_changed_source_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            f=Path(d)/'imu.csv';f.write_bytes(b'changed')
            with self.assertRaises(ValueError):locate_source(d,'imu.csv','0'*64)

    def test_extrinsic_download_suffix(self):
        with tempfile.TemporaryDirectory() as d:
            f=Path(d)/'extrinsic(1).yaml';f.write_bytes(b'original')
            self.assertEqual(locate_source(d,'extrinsic.yaml',sha256_file(f))[0],f)

    def labels(self):
        return dict(time_ns=np.arange(100),supported=np.ones(100,bool),
            labelled=np.ones(100,bool),reference_low_motion=np.arange(100)%2==0,
            context_score=np.where(np.arange(100)%2==0,.9,.2))

    def test_only_medium_calibration_scores_select_cutoff(self):
        labels=self.labels();cut,_=choose_context_cutoff(labels,40,80)
        labels['context_score'][80:]=1.
        second,_=choose_context_cutoff(labels,40,80)
        self.assertEqual(cut,second);self.assertEqual(cut,.5)

    def test_maximum_moving_calibration_score(self):
        labels=self.labels();labels['context_score'][41]=.8
        cut,_=choose_context_cutoff(labels,40,80)
        self.assertEqual(cut,.8)
        self.assertEqual(class_metrics(labels,cut,40,80)['FP'],0)

    def test_missing_calibration_class_rejected(self):
        labels=self.labels();labels['reference_low_motion'][:]=True
        with self.assertRaises(ValueError):choose_context_cutoff(labels,40,80)

    def test_unsupported_rows_cannot_set_cutoff(self):
        labels=self.labels();labels['context_score'][41]=1.;labels['supported'][41]=False
        cut,_=choose_context_cutoff(labels,40,80);self.assertEqual(cut,.5)

    def test_first_context_requires_30_factors_and_six_scores(self):
        f=factor_fixture();c=calibrated_context(f,constant_forest(),.5)
        self.assertFalse(c['ready'][:34].any());self.assertTrue(c['ready'][34])

    def test_original_cutoff_exact_control(self):
        from src.imu.context import motion_context
        f=factor_fixture();model=constant_forest(.99)
        a=motion_context(f,model);b=calibrated_context(f,model,.95)
        for key in a:np.testing.assert_equal(a[key],b[key])

    def test_future_force_does_not_change_past_context(self):
        f=factor_fixture();before=calibrated_context(f,constant_forest(),.5)
        f['beta_corrected_mps'][50:]=[9.,2.,5.]
        after=calibrated_context(f,constant_forest(),.5)
        for key in before:np.testing.assert_equal(before[key][:50],after[key][:50])

    def test_gap_clears_proxy_and_requires_new_context(self):
        f=factor_fixture(100);f['available'][45]=False
        c=calibrated_context(f,constant_forest(),.5)
        self.assertTrue(c['ready'][44]);self.assertFalse(c['ready'][45:80].any())
        self.assertTrue(c['ready'][80])

    def test_score_must_strictly_exceed_cutoff(self):
        c=calibrated_context(factor_fixture(),constant_forest(.5),.5)
        self.assertFalse(c['ready'].any())

    def test_bad_attack_population_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'recipes.csv';p.write_text('case_id\nonly_one\n')
            with self.assertRaises(ValueError):package_attacks({}, {}, {}, {}, p, {}, Path(d), lambda *x:None)

    def test_new_stage_dispatch_and_configuration(self):
        from src.config import load_configuration
        from src.pipeline import STAGES
        root=Path(__file__).resolve().parents[1]
        result=load_configuration(root,root/'configs/project.yaml',stage_override='urbannav_preprocessing_and_transfer_readiness')
        self.assertEqual(result['project']['stage'],'urbannav_preprocessing_and_transfer_readiness')
        self.assertIn(result['project']['stage'],STAGES)


if __name__=='__main__':unittest.main()
