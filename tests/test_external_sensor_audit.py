"""Raw coverage checks must not manufacture position/reference compatibility."""
import tempfile
import unittest
from pathlib import Path
from src.data.external_audit import rinex_diagnostics, imu_csv_diagnostics, inspect_sensor_file


class ExternalAuditTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)

    def test_html_download_is_not_accepted_as_rinex(self):
        p = self.root/'receiver.obs'
        p.write_text('<html>download error</html>')
        result = rinex_diagnostics(p)
        self.assertFalse(result['valid_header'])
        self.assertFalse(result['operational_PVT_verified'])

    def test_rinex_gap_and_coverage_are_reported_without_RTK_claim(self):
        p = self.root/'receiver.obs'
        header = '     3.02           O                   M                   RINEX VERSION / TYPE\n'
        p.write_text(header + '                                                            END OF HEADER\n'
            '> 2021 05 17 02 42 29.0000000  0  1\nG01  12345.000\n'
            '> 2021 05 17 02 44 42.0000000  0  1\nG01  12345.000\n')
        result = rinex_diagnostics(p)
        self.assertTrue(result['valid_header'])
        self.assertTrue(result['numerical_coverage_audited'])
        self.assertEqual(result['maximum_gap_s'], 133.)
        self.assertFalse(result['operational_PVT_verified'])

    def test_unknown_imu_columns_require_explicit_mapping(self):
        p = self.root/'xsense_imu.csv'
        p.write_text('a,b,c\n1,2,3\n')
        result = imu_csv_diagnostics(p)
        self.assertFalse(result['numeric_sensor_audit_completed'])
        self.assertEqual(result['status'], 'COLUMN_MAPPING_REQUIRED')

    def test_finite_motion_columns_do_not_certify_units(self):
        p = self.root/'xsense_imu.csv'
        p.write_text('angular_velocity.x,angular_velocity.y,angular_velocity.z,linear_acceleration.x,linear_acceleration.y,linear_acceleration.z\n'
                     '0,0,0,0,0,9.8\n')
        result = imu_csv_diagnostics(p)
        self.assertTrue(result['numeric_sensor_audit_completed'])
        self.assertFalse(result['units_axes_and_timebase_verified'])

    def test_reference_is_hashed_without_using_its_numeric_values(self):
        p = self.root/'ground_truth.txt'
        p.write_text('this remains offline reference')
        result = inspect_sensor_file(p)
        self.assertEqual(len(result['sha256']), 64)
        self.assertFalse(result['diagnostics']['reference_numeric_values_read'])


if __name__ == '__main__':
    unittest.main(verbosity=2)
