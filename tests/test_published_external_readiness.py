"""Prerequisite gates must never manufacture published or external results."""
import copy
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest
from src.config import read_config
from src.contracts import ConfigurationError
from src.experiments.readiness import checked_child, external_inventory, method_cards, verify_learning_parent


ROOT = Path(__file__).resolve().parents[1]


class ReadinessTests(unittest.TestCase):
    def setUp(self):
        self.external = read_config(ROOT / 'configs/data/external.yaml')
        self.published = read_config(ROOT / 'configs/comparisons/published_methods.yaml')

    def test_no_published_result_is_claimed_from_literature_cards(self):
        cards = method_cards(self.published)
        self.assertEqual(len(cards), 3)
        self.assertTrue(all(not c['faithful_reproduction'] and
                            not c['development_replay_executed'] and
                            not c['paper_result_available'] for c in cards))

    def test_an_unverified_detector_cannot_be_enabled(self):
        config = copy.deepcopy(self.published)
        config['enabled_detector_replays'] = ['PADS_O']
        with self.assertRaises(ConfigurationError):
            method_cards(config)

    def test_reference_cannot_substitute_for_operational_gnss(self):
        self.external['reference_as_operational_gnss'] = True
        with self.assertRaises(ConfigurationError):
            external_inventory(ROOT, self.external)

    def test_missing_external_files_remain_explicitly_incomplete(self):
        with tempfile.TemporaryDirectory() as folder:
            result = external_inventory(Path(folder), self.external)
        self.assertFalse(result['readiness_passed'])
        self.assertTrue(all(not d['exists'] for d in result['drives']))
        self.assertTrue(all(not d['reference_numeric_values_read'] for d in result['drives']))

    def test_filenames_alone_do_not_prove_input_readiness(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            for d in self.external['drives']:
                directory = root / d['directory']
                directory.mkdir(parents=True)
                (directory / 'reference.csv').write_bytes(b'not a valid sensor product')
            result = external_inventory(root, self.external)
        self.assertFalse(result['readiness_passed'])
        self.assertTrue(all(len(d['files']) == 1 and not d['operational_PVT_verified']
                            for d in result['drives']))

    def test_calibration_and_held_drive_directories_must_not_overlap(self):
        self.external['drives'][1]['directory'] = self.external['drives'][0]['directory']
        with self.assertRaises(ConfigurationError):
            external_inventory(ROOT, self.external)

    def test_recorded_paths_cannot_escape_the_reviewed_parent(self):
        with tempfile.TemporaryDirectory() as folder:
            for name in ('../outside', '/outside', 'C:\\outside'):
                with self.assertRaises(ConfigurationError):
                    checked_child(Path(folder), name)

    def test_a_missing_reviewed_learning_parent_cannot_be_accepted(self):
        with tempfile.TemporaryDirectory() as folder:
            with self.assertRaises(ConfigurationError):
                verify_learning_parent(Path(folder), self.published['accepted_learning_parent'],
                                       lambda *args: None)


if __name__ == '__main__':
    unittest.main(verbosity=2)
