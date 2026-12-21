"""Scientific protocol gates usable without operational sensor/model archives."""
import copy
import tempfile
import unittest
from pathlib import Path
from src.experiments.supplementary_r2.common import (PARAMS, Source, boolean, json_out, locate,
                                       make_review, reference, verify_cases)


def source_folder(parent, name='RUN_0001', parameters=None, exit_code=0):
    folder=Path(parent)/'outputs'/name
    folder.mkdir(parents=True)
    json_out(folder/'run_manifest.json',dict(exit_code=exit_code,parameters=PARAMS if parameters is None else parameters))
    (folder/'values.csv').write_text('value\n1\n',encoding='utf-8')
    make_review(folder)
    return folder


def sample_cases():
    return [dict(case_id='case_%03d'%i,onset_group_id='group_%d'%(i//48),
                 protocol_onset_ns='0',first_post_onset_alarm_ns='50000000000',
                 deadline5m_ns='50000000000',deadline10m_ns='100000000000',
                 detected_180s='True',before5m='False',before10m='True',
                 capped_delay_180s='50.0') for i in range(384)]


class ProtocolGates(unittest.TestCase):
    def test_r3_run_cannot_be_reported_as_r2(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=dict(PARAMS,persistence_rows=3)
            with self.assertRaisesRegex(ValueError,'not finalized r=2'):
                Source(source_folder(tmp,parameters=p))

    def test_changed_indexed_source_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder=source_folder(tmp)
            (folder/'values.csv').write_text('value\n2\n',encoding='utf-8')
            with self.assertRaisesRegex(ValueError,'Input bytes changed'):
                Source(folder).file('values.csv')

    def test_metadata_must_match_its_index(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder=source_folder(tmp)
            json_out(folder/'run_manifest.json',dict(exit_code=0,parameters=PARAMS,changed=True))
            with self.assertRaisesRegex(ValueError,'Input bytes changed'):
                Source(folder)

    def test_latest_failed_run_is_not_reused(self):
        with tempfile.TemporaryDirectory() as tmp:
            good=source_folder(tmp,'RUN_0001')
            source_folder(tmp,'RUN_0002',exit_code=1)
            self.assertEqual(locate(Path(tmp),'RUN_*').folder,good.resolve())

    def test_displacement_deadline_is_strict(self):
        rows=sample_cases()
        verify_cases(rows)
        rows[0]['before5m']='True'
        with self.assertRaisesRegex(ValueError,'deadline differs'):
            verify_cases(rows)

    def test_180s_is_inclusive_and_late_misses_are_capped(self):
        rows=sample_cases()
        rows[0].update(first_post_onset_alarm_ns='180000000000',before10m='False',capped_delay_180s='180.0')
        rows[1].update(first_post_onset_alarm_ns='181000000000',detected_180s='False',before10m='False',capped_delay_180s='180.0')
        rows[2].update(first_post_onset_alarm_ns='',detected_180s='False',before10m='False',capped_delay_180s='180.0')
        verify_cases(rows)
        rows[1]['capped_delay_180s']='181.0'
        with self.assertRaisesRegex(ValueError,'Capped delay differs'):
            verify_cases(rows)

    def test_missing_and_duplicate_attacks_are_rejected(self):
        rows=sample_cases()
        for bad in (rows[:-1],rows[:-1]+[rows[0]]):
            with self.assertRaisesRegex(ValueError,'384 unique'):
                verify_cases(bad)

    def test_invalid_normal_exposure_is_rejected(self):
        rows=sample_cases()
        summary=dict(before5m='0',before10m='384',detected_180s='384',
                     capped_mean_delay_180s='50.0',normal_alarms='1',normal_hours='1.0',FA_per_hour='2.0')
        with self.assertRaisesRegex(ValueError,'exposure differs'):
            verify_cases(rows,summary)

    def test_pre_onset_or_onset_alarm_is_rejected(self):
        rows=sample_cases();rows[0]['first_post_onset_alarm_ns']='0'
        with self.assertRaisesRegex(ValueError,'strictly post-onset'):
            verify_cases(rows)


if __name__=='__main__':
    unittest.main()
