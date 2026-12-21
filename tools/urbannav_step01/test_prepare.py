"""Scientific parser, timestamp, frame, and causal-support regression checks."""
import tempfile
import unittest
from pathlib import Path
import numpy as np
from prepare import (NS, DAY_NS, exact_ns, tod_ns, rmc_date_ns, assign_date,
                     nmea_degrees, dms_degrees, ecef, enu, extract_nmea,
                     parse_nmea, imu_interval_coverage, parse_extrinsic)


def sentence(body):
    c = 0
    for x in body.encode('ascii'): c ^= x
    return f'${body}*{c:02X}\r\n'.encode('ascii')


class TimestampTests(unittest.TestCase):
    def test_nanoseconds_are_not_rounded(self):
        self.assertEqual(exact_ns('1621218775548635005'), 1621218775548635005)

    def test_decimal_seconds_are_exact(self):
        self.assertEqual(exact_ns('1621218775.123456789', seconds=True), 1621218775123456789)

    def test_fractional_nanosecond_rejected(self):
        with self.assertRaises(ValueError): exact_ns('1.1')

    def test_time_of_day(self):
        self.assertEqual(tod_ns('023255.00'), 9175*NS)

    def test_invalid_time_not_clamped(self):
        with self.assertRaises(ValueError): tod_ns('246000')

    def test_midnight_after_previous_anchor(self):
        a = rmc_date_ns('170521') + tod_ns('235959')
        self.assertEqual(assign_date(tod_ns('000001'), a), rmc_date_ns('180521')+NS)

    def test_midnight_before_later_anchor(self):
        a = rmc_date_ns('180521') + NS
        self.assertEqual(assign_date(tod_ns('235959'), a), rmc_date_ns('170521')+DAY_NS-NS)


class PositionTests(unittest.TestCase):
    def test_nmea_north_east(self):
        self.assertAlmostEqual(nmea_degrees('2218.07411','N',True),22+18.07411/60)

    def test_nmea_south_west(self):
        self.assertAlmostEqual(nmea_degrees('11410.74421','W',False),-(114+10.74421/60))

    def test_invalid_nmea_minutes(self):
        with self.assertRaises(ValueError): nmea_degrees('2260.1','N',True)

    def test_negative_dms(self):
        self.assertAlmostEqual(dms_degrees(-114,10,44.5,180),-(114+10/60+44.5/3600))

    def test_wgs84_equator(self):
        np.testing.assert_allclose(ecef(0,0,0), [6378137,0,0], atol=1e-7)

    def test_enu_origin_and_up(self):
        origin=dict(latitude_deg=0.,longitude_deg=0.,ellipsoid_height_m=0.)
        np.testing.assert_allclose(enu([0,0],[0,0],[0,1],origin),[[0,0,0],[0,0,1]],atol=1e-7)


class NMEATests(unittest.TestCase):
    def make_file(self, raw):
        f = tempfile.NamedTemporaryFile(delete=False)
        f.write(raw); f.close(); p=Path(f.name)
        self.addCleanup(p.unlink,missing_ok=True)
        return p

    def test_binary_between_sentences_is_not_decoded_as_motion(self):
        body='GNGGA,023255.00,2218.07411,N,11410.74421,E,2,12,0.65,7.1,M,-1.6,M,,0000'
        p=self.make_file(b'\xff\xfe\x00'+sentence(body)+b'\xff\x80')
        records,stats=extract_nmea(p)
        self.assertEqual(len(records),1)
        self.assertEqual(stats['non_ascii_bytes'],4)

    def test_bad_checksum_rejected(self):
        p=self.make_file(b'$GNGGA,invalid*00\n'+sentence('GNVTG,,T,,M,0.118,N,0.218,K,D'))
        records,stats=extract_nmea(p)
        self.assertEqual(len(records),1)
        self.assertEqual(stats['rejected']['checksum_mismatch'],1)

    def test_calendar_uses_rmc_and_ellipsoid_adds_geoid(self):
        p=self.make_file(sentence('GNRMC,023255.00,A,2218.07411,N,11410.74421,E,0.118,,170521,,,D,V')+
                         sentence('GNGGA,023255.00,2218.07411,N,11410.74421,E,2,12,0.65,7.1,M,-1.6,M,,0000'))
        g,raw,stats=parse_nmea(p,'2021-05-17')
        self.assertEqual(int(g['time_ns'].iloc[0]),1621218775*NS)
        self.assertAlmostEqual(g['ellipsoid_height_m'].iloc[0],5.5)
        self.assertEqual(stats['calendar_source'],'CHECKSUM_VALID_RMC_OR_ZDA')

    def test_conflicting_duplicate_not_quality_selected(self):
        a='GNGGA,023255.00,2218.07411,N,11410.74421,E,2,12,0.65,7.1,M,-1.6,M,,0000'
        b=a.replace('2218.07411','2218.17411')
        p=self.make_file(sentence(a)+sentence(b))
        g,raw,stats=parse_nmea(p,'2021-05-17')
        self.assertEqual(len(g),1)
        self.assertTrue(g['duplicate_conflict'].iloc[0])
        self.assertEqual(stats['conflicting_duplicate_epochs'],1)


class SupportTests(unittest.TestCase):
    def imu(self,t,valid=None,delay=None):
        t=np.rint(np.asarray(t)*NS).astype(np.int64)
        delay=np.zeros(len(t),np.int64) if delay is None else np.rint(np.asarray(delay)*NS).astype(np.int64)
        return dict(time_ns=t,valid=np.ones(len(t),bool) if valid is None else np.asarray(valid,bool),available_time_ns=t+delay)

    def cover(self,a,b,imu):
        return imu_interval_coverage(round(a*NS),round(b*NS),imu,20_000_000)

    def test_complete_zoh_support(self):
        result=self.cover(0,.03,self.imu([0,.01,.02,.03]))
        self.assertTrue(result['fully_supported'])

    def test_no_future_sample_at_interval_start(self):
        result=self.cover(0,.01,self.imu([.001,.005,.01]))
        self.assertEqual(result['unsupported_ns'],1_000_000)

    def test_sample_expires_after_20ms(self):
        result=self.cover(0,.05,self.imu([0,.05]))
        self.assertEqual(result['covered_ns'],20_000_000)
        self.assertFalse(result['fully_supported'])

    def test_exact_expiry_is_inclusive(self):
        self.assertTrue(self.cover(0,.02,self.imu([0]))['fully_supported'])

    def test_internal_gap_cannot_be_bridged_by_endpoint(self):
        result=self.cover(0,.06,self.imu([0,.01,.05,.06]))
        self.assertEqual(result['unsupported_ns'],20_000_000)

    def test_invalid_observation_breaks_support(self):
        result=self.cover(0,.03,self.imu([0,.01,.02,.03],[True,False,True,True]))
        self.assertEqual(result['unsupported_ns'],10_000_000)

    def test_not_yet_received_measurement_not_used(self):
        result=self.cover(0,.04,self.imu([0,.01,.02,.03,.04],delay=[0,0,.1,.1,.1]))
        self.assertEqual(result['unsupported_ns'],10_000_000)
        self.assertEqual(result['latest_observed_imu_ns'],10_000_000)

    def test_interior_late_packet_can_be_used_after_arrival(self):
        result=self.cover(0,.04,self.imu([0,.01,.02,.03,.04],delay=[0,0,.005,0,0]))
        self.assertTrue(result['fully_supported'])


if __name__ == '__main__':
    unittest.main(verbosity=2)
