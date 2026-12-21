"""Time precision, causality, provenance and physical-interface regression tests."""
import csv
import hashlib
from pathlib import Path
import tempfile
import unittest

import numpy as np

from src.data.urbannav_inputs import (NS, MOTION, integer_ns, rmc_time, read_imu,
    read_nmea, read_extrinsics, causal_support, prepare_drive)


def sentence(body):
    checksum=0
    for c in body:checksum ^= ord(c)
    return '$'+body+'*%02X\n' % checksum


def rmc(time='023313.00',date='170521',status='A',mode='A'):
    return sentence('GNRMC,'+time+','+status+',2218.000,N,11410.000,E,1.2,40.0,'+date+',,,'+mode)


def gga(time='023313.00',quality=4):
    return sentence('GNGGA,'+time+',2218.000,N,11410.000,E,'+str(quality)+',15,0.9,10.0,M,2.0,M,,')


def imu_file(path,times,nonfinite=False):
    with Path(path).open('w',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=['%time','field.header.stamp','field.header.frame_id']+MOTION)
        writer.writeheader()
        for t in times:
            row={'%time':str(int(t)+1000000),'field.header.stamp':str(t),'field.header.frame_id':'imu_link'}
            row.update(dict(zip(MOTION,[0,0,0,0,0,'nan' if nonfinite else 9.81])))
            writer.writerow(row)


def extrinsic_text(marker='20210517'):
    return ('%YAML:1.0\n# '+marker+' y-axis forward, x-axis right and z-axis up\n'
        'LEFT_CAMERA_T_IMU:!!opencv-matrix (Left camera to IMU)\nrows: 4\ncols: 4\ndata: [0]\n'
        'ANTENNA_T_IMU: !!opencv-matrix\nrows: 4\ncols: 4\ndt: d\n'
        'data: [1,0,0,0, 0,1,0,0.86, 0,0,1,-0.31, 0,0,0,1]\n'
        'body_T_SPAN: !!opencv-matrix\nrows: 4\ncols: 4\ndt: d\n'
        'data: [1,0,0,0, 0,1,0,0, 0,0,1,0.14, 0,0,0,1]\n')


class UrbanNavInputTests(unittest.TestCase):
    def test_nanoseconds_preserved_beyond_float_precision(self):
        self.assertEqual(integer_ns('1621218793000000001'),1621218793000000001)
        self.assertEqual(integer_ns('1.621218793000000001E+18'),1621218793000000001)

    def test_seconds_and_nonfinite_are_not_guessed_as_ns(self):
        for value in ('1621218793.1','NaN','Infinity','0'):
            with self.assertRaises(ValueError):integer_ns(value)

    def test_nmea_calendar_is_utc_with_fractional_precision(self):
        self.assertEqual(rmc_time('170521','023313.000000001')-rmc_time('170521','023313.000000000'),1)
        self.assertEqual(rmc_time('180521','000000.0')-rmc_time('170521','235959.0'),NS)

    def test_leap_second_and_invalid_date_need_adapter(self):
        for date,time in [('310221','120000'),('170521','235960'),('','120000')]:
            with self.assertRaises(ValueError):rmc_time(date,time)

    def test_imu_clock_order_not_silently_sorted(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'imu.csv';t=rmc_time('170521','023313')
            imu_file(p,[t,t-1]);report,arrays=read_imu(p)
        self.assertFalse(report['passed']);self.assertIsNone(arrays)

    def test_nonfinite_imu_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'imu.csv';imu_file(p,[1621218793000000000],True);report,arrays=read_imu(p)
        self.assertFalse(report['passed']);self.assertEqual(report['invalid_rows'],1)

    def test_imu_quaternion_not_used(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'imu.csv';t=rmc_time('170521','023313');imu_file(p,[t,t+2500000]);report,arrays=read_imu(p)
        self.assertTrue(report['passed']);self.assertFalse(report['orientation_columns_used'])
        np.testing.assert_array_equal(arrays['time_ns'],[t,t+2500000])

    def parse(self,text):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'receiver.nmea';p.write_text(text);return read_nmea(p)

    def test_rmc_positions_and_preceding_quality(self):
        report,arrays=self.parse(gga()+rmc()+gga('023314.00',5)+rmc('023314.00'))
        self.assertTrue(report['passed']);self.assertEqual(report['positions_with_preceding_rtk_quality'],2)
        np.testing.assert_allclose(arrays['latitude_deg'],[22.3,22.3])
        self.assertTrue(np.all(arrays['gga_source_line']<arrays['source_line']))

    def test_future_gga_cannot_change_previous_record(self):
        report,arrays=self.parse(rmc()+gga()+rmc('023314.00')+gga('023314.00'))
        np.testing.assert_array_equal(arrays['preceding_gga_quality'],[-1,-1])
        self.assertTrue(report['passed']);self.assertFalse(report['future_gga_used'])

    def test_void_or_dead_reckoning_rmc_does_not_create_position(self):
        report,arrays=self.parse(rmc(status='V')+rmc(mode='E')+rmc('023314.00')+rmc('023315.00'))
        self.assertTrue(report['passed']);self.assertEqual(report['valid_position_rows'],2)

    def test_checksum_failure_is_reported_and_blocks_preparation(self):
        text=rmc();text=text[:-3]+('00' if text[-3:-1]!='00' else 'FF')+'\n'
        report,arrays=self.parse(text+rmc('023314.00')+rmc('023315.00'))
        self.assertFalse(report['passed']);self.assertIsNone(arrays);self.assertEqual(report['sentence_counts']['bad_checksum'],1)

    def test_duplicate_rmc_is_not_removed_silently(self):
        report,arrays=self.parse(rmc()+rmc())
        self.assertFalse(report['passed']);self.assertIsNone(arrays)

    def test_past_support_never_uses_nearest_future_measurement(self):
        t=rmc_time('170521','023313');indices,valid=causal_support([t,t+NS],[t-1,t+NS//2],.1)
        np.testing.assert_array_equal(indices,[-1,0]);self.assertFalse(valid.any())

    def test_future_imu_changes_leave_existing_matches_unchanged(self):
        t=rmc_time('170521','023313')
        a=causal_support([t,t+10000000],[t+5000000],.05)
        b=causal_support([t,t+10000000,t+20000000],[t+5000000],.05)
        for x,y in zip(a,b):np.testing.assert_array_equal(x,y)

    def test_opencv_extrinsics_parse_without_general_yaml_execution(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'extrinsic.yaml';p.write_text(extrinsic_text());r=read_extrinsics(p,'20210517')
        self.assertTrue(r['passed']);self.assertEqual(r['matrices']['ANTENNA_T_IMU'][1][3],.86)

    def test_wrong_drive_extrinsics_not_accepted(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'extrinsic.yaml';p.write_text(extrinsic_text());r=read_extrinsics(p,'20210521')
        self.assertFalse(r['passed'])

    def test_non_rotation_extrinsic_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'extrinsic.yaml';p.write_text(extrinsic_text().replace('data: [1,0,0,0,','data: [2,0,0,0,',1))
            with self.assertRaises(ValueError):read_extrinsics(p,'20210517')

    def test_changed_pinned_source_is_rejected_before_parsing(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);raw=root/'raw';raw.mkdir()
            for name in ('imu.csv','receiver.nmea','extrinsic.yaml'):(raw/name).write_text('changed')
            cfg=dict(name='test',role='CALIBRATION_ONLY',imu_file='imu.csv',nmea_file='receiver.nmea',pinned_input_sha256={'imu':'0'*64})
            report=prepare_drive(raw,cfg,{},root/'out',lambda *a:None)
        self.assertFalse(report['input_preparation_passed']);self.assertNotIn('imu',report)

    def test_prepared_cache_and_review_sources_without_reference_read(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);raw=root/'raw';raw.mkdir();t=rmc_time('170521','023313')
            imu_file(raw/'imu.csv',range(t,t+NS+1,2500000))
            (raw/'receiver.nmea').write_text(gga()+rmc()+gga('023314.00')+rmc('023314.00'))
            (raw/'extrinsic.yaml').write_text(extrinsic_text())
            (raw/'GT.txt').write_text('This is deliberately not a numeric trajectory')
            cfg=dict(name='test',role='HELD_EVALUATION',imu_file='imu.csv',nmea_file='receiver.nmea',extrinsic_marker='20210517')
            protocol=dict(maximum_imu_age_s=.05,maximum_gnss_interval_s=2.5,minimum_endpoint_support_fraction=.95)
            r=prepare_drive(raw,cfg,protocol,root/'out',lambda *a:None)
            self.assertTrue(r['input_preparation_passed']);self.assertFalse(r['reference_numeric_values_read'])
            self.assertFalse(r['approved_for_detector_scoring']);self.assertFalse(r['rtk_provenance_verified'])
            self.assertEqual(r['alignment']['supported_intervals'],1)
            with np.load(root/'out/full/receiver.npz',allow_pickle=False) as cache:
                self.assertEqual(cache['imu_interval_supported'].tolist(),[False,True])
            self.assertEqual((root/'out/source_examples/receiver.nmea').read_bytes(),(raw/'receiver.nmea').read_bytes())

    def test_interior_imu_gap_invalidates_interval_even_with_valid_endpoints(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);t=rmc_time('170521','023313')
            imu_file(root/'imu.csv',[t,t+10000000,t+NS])
            (root/'receiver.nmea').write_text(rmc()+rmc('023314.00'))
            (root/'extrinsic.yaml').write_text(extrinsic_text())
            cfg=dict(name='test',role='CALIBRATION_ONLY',imu_file='imu.csv',nmea_file='receiver.nmea',extrinsic_marker='20210517')
            protocol=dict(maximum_imu_age_s=.05,maximum_gnss_interval_s=2.5,minimum_endpoint_support_fraction=.95)
            r=prepare_drive(root,cfg,protocol,root/'out',lambda *a:None)
            self.assertEqual(r['alignment']['past_imu_supported'],2)
            self.assertEqual(r['alignment']['supported_intervals'],0)
            self.assertFalse(r['input_preparation_passed'])


if __name__=='__main__':unittest.main()
