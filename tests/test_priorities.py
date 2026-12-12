"""Policy-block priority extraction. Run: python -m unittest tests.test_priorities -v"""
import unittest

from pipeline import run

KEYS = ('curiosity', 'safety', 'comfort', 'efficiency')


def prio(src):
    return run(src, validate=False)['priorities']


class PriorityTests(unittest.TestCase):

    def test_written_value_equal_to_default_is_kept(self):
        p = prio('policy { safety = 0.6; comfort = 0.5; efficiency = 0.4; curiosity = 0.3; }\n'
                 'walk forward quickly; stop;')
        self.assertEqual(p, {'curiosity': 0.3, 'safety': 0.6, 'comfort': 0.5, 'efficiency': 0.4})

    def test_unwritten_keys_are_still_inferred(self):
        p = prio('policy { safety = 0.6; }\nwalk forward slowly; stop;')
        self.assertEqual(p['safety'], 0.6)
        self.assertNotEqual(p['comfort'], 0.5)       # inferred from 'slowly', not the default

    def test_inferred_values_stay_in_range(self):
        for src in ('walk forward quickly; stop;', 'run forward quickly; run forward quickly;',
                    'walk forward slowly; stop; stop; wait 1 sec;', 'walk forward slowly;'):
            p = prio(src)
            for k in KEYS:
                self.assertGreaterEqual(p[k], 0.0, (src, p))
                self.assertLessEqual(p[k], 1.0, (src, p))


if __name__ == '__main__':
    unittest.main()
