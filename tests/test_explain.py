"""Inspector explanations match the simulator. Run: python -m unittest tests.test_explain -v"""
import unittest

import arena_env
from explain import explain
from pipeline import run

SRC = ("hardware { target: EV3 motors: [A, B] sensors: [dist@1, touch@2] }\n"
       "policy { safety = 0.9; efficiency = 0.2; comfort = 0.5; curiosity = 0.3; }\n"
       "loop (3) { observe(dist) { dist < 20 cm then { turn right; } else { walk forward quickly; } } }\n"
       "run forward slowly; wait 2 sec;")


class ExplainTests(unittest.TestCase):

    def setUp(self):
        r = run(SRC, validate=False)
        self.e = explain(r['ir'], r['priorities'])

    def test_commands_use_arena_numbers(self):
        cmds = ' | '.join(self.e['program']['commands'])
        self.assertIn(f'walk forward quickly: moves forward at {arena_env.BASE_SPEED_CM_S * 1.5:g} cm/s', cmds)
        self.assertIn(f'run forward slowly: moves forward at {arena_env.BASE_SPEED_CM_S * 1.0:g} cm/s', cmds)
        self.assertIn('turn right: turns 90°', cmds)
        self.assertIn('wait: stands still for 2 s', cmds)

    def test_strongest_priority_and_reward_wording(self):
        rows = {r['key']: r for r in self.e['priorities']['rows']}
        self.assertIn('strongest', rows['safety']['reading'])
        self.assertIn(f'{arena_env.SAFE_CLEARANCE_CM:.0f} cm', rows['safety']['rewardTerm'])
        self.assertEqual(self.e['priorities']['ranking'][0], 'Safety')

    def test_sensors_are_the_declared_ones(self):
        items = ' '.join(self.e['sensors']['items'])
        self.assertIn('Distance', items)
        self.assertIn('Touch', items)
        self.assertNotIn('Colour', items)

    def test_compile_result_carries_explanation(self):
        self.assertIn('explanation', run(SRC, validate=False))


if __name__ == '__main__':
    unittest.main()
