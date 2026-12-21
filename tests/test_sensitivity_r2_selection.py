"""Guard against plotting old r=3 slices with new default labels."""
import itertools
import unittest
from src.experiments.sensitivity_r2_figure import point_design, DEFAULTS, GRIDS, PARAMETERS


def registered():
    return [dict(id='G%04d' % i, values=dict(zip(PARAMETERS, values)))
            for i, values in enumerate(itertools.product(*(GRIDS[k] for k in PARAMETERS)))]


class SelectionChecks(unittest.TestCase):
    def test_non_r_panels_are_actual_r2_slices(self):
        points = point_design(registered())
        self.assertEqual(len(points), 20)
        self.assertEqual(len({p['setting'] for p in points}), 17)
        for p in points:
            if p['parameter'] != 'persistence_rows':
                self.assertEqual(p['values']['persistence_rows'], 2)
            for key in PARAMETERS:
                if key != p['parameter']:
                    self.assertEqual(p['values'][key], DEFAULTS[key])

    def test_every_panel_shares_the_accepted_B_default(self):
        points = point_design(registered())
        defaults = [p for p in points if p['is_default']]
        self.assertEqual(len(defaults), 4)
        self.assertEqual({p['setting'] for p in defaults}, {'G0311'})

    def test_original_r3_default_cannot_be_used_for_new_panels(self):
        old = dict(DEFAULTS, persistence_rows=3)
        with self.assertRaises(ValueError):
            point_design(registered(), defaults=old)

    def test_duplicate_registered_setting_is_rejected(self):
        values = registered(); values[1] = values[0]
        with self.assertRaises(ValueError):
            point_design(values)


if __name__ == '__main__':
    unittest.main()
