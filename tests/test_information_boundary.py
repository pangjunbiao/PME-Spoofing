"""Verify the actual operational GNSS schema and the offline-only boundary."""
import unittest
import numpy as np
from src.contracts import validate_operational_payload
from src.data.operational_loader import validate_rtk
from src.training.targets import reference_targets
from src.data.texcup import compare_case_catalogs


class InformationBoundaryTests(unittest.TestCase):
    def normal(self):
        return dict(time_ns=np.array([0,1000000000],np.int64),position_EN_m=np.zeros((2,2)),
                    usable=np.ones(2,bool),position_scale_m=np.ones(2),receiver_mode=np.ones(2,np.int16))

    def test_operational_schema_accepts_only_declared_fields(self):
        validate_rtk(self.normal())
        for field in ('label','reference_velocity','attack_onset','paired_clean','injected_bias_EN_m'):
            values=self.normal();values[field]=np.zeros(2)
            with self.assertRaises(ValueError):validate_rtk(values)

    def test_nested_offline_data_is_rejected(self):
        with self.assertRaises(ValueError):
            validate_operational_payload({'receiver_quality':{'nested':{'attack_onset':1}}})

    def test_reference_targets_reject_non_fit_role_before_opening(self):
        for role in ('DEVELOPMENT_VALIDATION','INSPECTED_CROSS_DAY_CHECK'):
            with self.assertRaises(ValueError):reference_targets(None,{'role':role},np.array([],np.int64))

    def test_timestamp_and_supported_value_checks(self):
        values=self.normal();values['time_ns']=values['time_ns'].astype(float)
        with self.assertRaises(ValueError):validate_rtk(values)
        values=self.normal();values['position_EN_m'][0,0]=np.nan
        with self.assertRaises(ValueError):validate_rtk(values)
        values=self.normal();values['position_scale_m'][0]=0
        with self.assertRaises(ValueError):validate_rtk(values)

    def catalogs(self):
        a=dict(case_id='CASE_A',protocol_onset_ns='100',family='SMOOTH_RAMP',role='DEVELOPMENT_FIT',
               runtime_file='inputs/CASE_A.npz',labels_file='labels/CASE_A.npz',inputs_sha256='a'*64,labels_sha256='b'*64)
        b=dict(a,inputs_sha256='c'*64,labels_sha256='d'*64)
        verified=[dict(file=a['runtime_file'],sha256=a['inputs_sha256'],verified=True),
                  dict(file=a['labels_file'],sha256=a['labels_sha256'],verified=True)]
        return a,b,verified

    def test_different_binary_lineages_require_equal_case_definitions(self):
        a,b,files=self.catalogs();report,_=compare_case_catalogs([a],[b],files)
        self.assertTrue(report['passed'])
        self.assertEqual(report['binary_identity_difference_counts'],dict(inputs_sha256=1,labels_sha256=1))

    def test_changed_attack_recipe_is_rejected(self):
        for key,value in [('protocol_onset_ns','101'),('role','DEVELOPMENT_VALIDATION'),('family','LINEAR_RAMP_CONTROL')]:
            a,b,files=self.catalogs();a[key]=value
            report,_=compare_case_catalogs([a],[b],files);self.assertFalse(report['passed'])

    def test_current_hash_must_match_its_own_verified_file(self):
        a,b,files=self.catalogs();a['inputs_sha256']=b['inputs_sha256']
        report,_=compare_case_catalogs([a],[b],files);self.assertFalse(report['passed'])
        a,b,files=self.catalogs();files[0]['verified']=False
        report,_=compare_case_catalogs([a],[b],files);self.assertFalse(report['passed'])

    def test_catalog_schema_duplicates_and_missing_cases_are_rejected(self):
        a,b,files=self.catalogs()
        for current,frozen in [([a,a],[b]),([a],[]),([dict(a,unexpected='value')],[b])]:
            report,_=compare_case_catalogs(current,frozen,files);self.assertFalse(report['passed'])
