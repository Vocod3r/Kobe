"""The two control vocabularies map onto one training config.
Run: python -m unittest tests.test_configs -v   (the training check takes ~30 s)
"""
import unittest

import numpy as np

import configs
from pipeline import run

PROGRAM = ("hardware { target: EV3 motors: [A, B] sensors: [dist@1] }\n"
           "loop (5) { observe(dist) { dist < 20 cm then { turn right; } else { walk forward normally; } } }")


class ConfigTests(unittest.TestCase):

    def test_baseline_equivalent_gives_same_effective_config(self):
        pr = {'safety': 0.75, 'efficiency': 0.25, 'comfort': 0.5, 'curiosity': 0.3}
        self.assertEqual(configs.from_priorities(pr),
                         configs.from_baseline(configs.baseline_from_priorities(pr)))

    def test_cache_key_ignores_interface_and_policy_op(self):
        ir = run(PROGRAM, validate=False)['ir']
        pr = {'safety': 0.75, 'efficiency': 0.25, 'comfort': 0.5, 'curiosity': 0.3}
        a = configs.config_key(ir, configs.from_priorities(pr), 1, 0)
        b = configs.config_key(ir, configs.from_baseline(configs.baseline_from_priorities(pr)), 1, 0)
        self.assertEqual(a, b)
        other = configs.config_key(ir, configs.from_priorities({**pr, 'safety': 0.5}), 1, 0)
        self.assertNotEqual(a, other)

    def test_same_effective_config_trains_same_robot(self):
        import backend
        backend.TRIAL_STEPS[99] = 1500
        c = run(PROGRAM, validate=False)
        pr = {'safety': 0.75, 'efficiency': 0.25, 'comfort': 0.5, 'curiosity': 0.3}
        r1 = backend.train_policy(c['ir'], pr, 'SAC', 99, seed=3, world='arena',
                                  effective=configs.from_priorities(pr))
        r2 = backend.train_policy(c['ir'], {'safety': 0.5, 'efficiency': 0.5, 'comfort': 0.5, 'curiosity': 0.5},
                                  'SAC', 99, seed=3, world='arena',
                                  effective=configs.from_baseline(configs.baseline_from_priorities(pr)))
        r3 = backend.train_policy(c['ir'], pr, 'SAC', 99, seed=3, world='arena')     # no effective config
        self.assertEqual(r1['metrics'], r2['metrics'])
        self.assertEqual(r1['metrics'], r3['metrics'])
        self.assertEqual(r1['rollout']['frames'], r2['rollout']['frames'])


if __name__ == '__main__':
    unittest.main()
