"""Tests for the 2D arena simulator and the arena Gymnasium environment.

Run:  python -m unittest tests.test_arena -v
"""

import math
import unittest

import numpy as np

from sim2d import ROBOT_RADIUS, SENSOR_OFFSET, Patch, Rect, Robot2D, World, random_world


def _world(**kw):
    w = World(**kw)
    w.start = kw.get('start', (25.0, 75.0, 0.0))
    return w


class SimGeometryTests(unittest.TestCase):

    def test_ultrasonic_reads_distance_to_wall(self):
        r = Robot2D(_world(), sensor_noise=False)
        self.assertAlmostEqual(r.read('dist'), 200.0 - 25.0 - SENSOR_OFFSET, places=6)

    def test_ultrasonic_sees_obstacle_and_caps_at_255(self):
        w = _world(obstacles=[Rect(100, 60, 120, 90)])
        r = Robot2D(w, sensor_noise=False)
        self.assertAlmostEqual(r.read('dist'), 100 - 25 - SENSOR_OFFSET, places=6)
        big = Robot2D(_world(width=600.0), sensor_noise=False)
        self.assertEqual(big.read('dist'), 255.0)

    def test_translation_blocked_and_collision_counted_once(self):
        w = _world(obstacles=[Rect(40, 60, 60, 90)])
        r = Robot2D(w, sensor_noise=False)
        for _ in range(40):
            r.step(30.0, 0.0)
        self.assertLessEqual(r.x + ROBOT_RADIUS, 40.0 + 1e-9)
        self.assertEqual(r.collisions, 1)
        self.assertTrue(r.read('touch'))
        r.step(-30.0, 0.0)                       # back off: contact clears
        self.assertFalse(r.read('touch'))

    def test_rotation_and_gyro(self):
        r = Robot2D(_world(), sensor_noise=False)
        for _ in range(10):
            r.step(0.0, math.radians(90))        # 90 deg/s for 1 s
        self.assertAlmostEqual(r.read('gyro'), 90.0, places=1)
        self.assertAlmostEqual(r.x, 25.0)

    def test_colour_patch_under_sensor(self):
        w = _world(patches=[Patch(28, 70, 40, 80, colour='red')])
        r = Robot2D(w, sensor_noise=False)
        self.assertEqual(r.read('colour')['name'], 'red')
        self.assertEqual(Robot2D(_world(), sensor_noise=False).read('colour')['name'], 'white')

    def test_ir_uv_sound_ranges(self):
        w = _world(obstacles=[Rect(50, 60, 70, 90)], uv_lamp=(25.0, 75.0), sound_source=(25.0, 75.0))
        r = Robot2D(w, sensor_noise=False)
        self.assertGreater(r.read('IR'), 0.0)
        self.assertLessEqual(r.read('IR'), 100.0)
        self.assertEqual(Robot2D(_world(), sensor_noise=False).read('IR'), 0.0)
        self.assertAlmostEqual(r.read('UV'), 11.0)
        self.assertAlmostEqual(r.read('sound'), 90.0)

    def test_random_world_is_seeded_and_start_is_free(self):
        a = random_world(np.random.default_rng(3)).to_dict()
        b = random_world(np.random.default_rng(3)).to_dict()
        self.assertEqual(a, b)
        for s in range(30):
            w = random_world(np.random.default_rng(s))
            self.assertFalse(Robot2D(w).collides_at(w.start[0], w.start[1]))


try:
    import gymnasium  # noqa: F401
    HAVE_GYM = True
except ImportError:
    HAVE_GYM = False


@unittest.skipUnless(HAVE_GYM, 'gymnasium not installed')
class ArenaEnvTests(unittest.TestCase):

    def _compile(self, src):
        from pipeline import run
        r = run(src, validate=False)
        self.assertFalse(r.get('blocked'), r.get('diagnostics'))
        return r['ir'], r['priorities']

    def test_gymnasium_env_checker(self):
        from gymnasium.utils.env_checker import check_env
        from arena_env import ArenaEnv
        with open('examples/smoke.kobe') as f:
            ir, pr = self._compile(f.read())
        check_env(ArenaEnv(ir, pr), skip_render_check=True)

    def test_program_drives_robot_and_halts(self):
        from arena_env import ArenaEnv
        src = ("hardware { target: EV3 motors: [A, B] sensors: [dist@1] }\n"
               "walk forward normally; turn left; walk forward normally;")
        ir, pr = self._compile(src)
        env = ArenaEnv(ir, pr, world=_world(), sensor_noise=False)
        env.reset(seed=0)
        done, n = False, 0
        while not done:
            _, _, term, trunc, _ = env.step(np.array([1.0, 0.5]))
            done = term or trunc
            n += 1
        self.assertTrue(term)
        self.assertEqual(env.ep['cmd_counts'].get('walk'), 2)
        self.assertEqual(env.ep['cmd_counts'].get('turn'), 1)
        # 1 s forward at 15 cm/s, then 90 deg left, then 1 s "up"
        self.assertAlmostEqual(env.robot.x, 40.0, delta=0.5)
        self.assertAlmostEqual(env.robot.y, 90.0, delta=0.5)

    def test_observe_stops_in_front_of_obstacle(self):
        """loop + observe(dist) is re-evaluated against live sensors."""
        from arena_env import ArenaEnv
        src = ("hardware { target: EV3 motors: [A, B] sensors: [dist@1] }\n"
               "loop (40) {\n observe(dist) {\n  dist < 20 cm then { stop; } else { walk forward normally; }\n }\n}")
        ir, pr = self._compile(src)
        w = _world(obstacles=[Rect(110, 50, 130, 100)])
        env = ArenaEnv(ir, pr, world=w, sensor_noise=False)
        env.reset(seed=0)
        for _ in range(299):
            _, _, term, trunc, _ = env.step(np.array([1.0, 0.5]))
            if term or trunc:
                break
        self.assertEqual(env.robot.collisions, 0)
        self.assertLess(env.robot.read('dist'), 20.0)
        self.assertGreater(env.robot.x, 80.0)

    def test_loop_until_uses_verified_executor(self):
        """loop_until compiles to JUMP_IF_TRUE, which the legacy backend ignores."""
        from arena_env import ArenaEnv
        src = ("hardware { target: EV3 motors: [A, B] sensors: [touch@1] }\n"
               "observe(touch) { touch pressed then { stop; } }\n"
               "loop until (touch pressed) {\n walk forward quickly;\n observe(touch) { touch pressed then { stop; } }\n}")
        ir, pr = self._compile(src)
        self.assertIn('JUMP_IF_TRUE', [i['op'] for i in ir])
        env = ArenaEnv(ir, pr, world=_world(), sensor_noise=False)
        env.reset(seed=0)
        for _ in range(299):
            _, _, term, trunc, _ = env.step(np.array([1.0, 0.5]))
            if term or trunc:
                break
        self.assertTrue(term, 'program should exit the loop once the bumper hits the wall')
        self.assertEqual(env.robot.collisions, 1)

    def test_steering_only_applies_while_walking(self):
        from arena_env import ArenaEnv
        ir, pr = self._compile("turn left;")
        env = ArenaEnv(ir, pr, world=_world(), sensor_noise=False)
        env.reset(seed=0)
        for _ in range(10):
            env.step(np.array([0.0, 1.0]))     # full steer: must be ignored during a turn
        self.assertAlmostEqual(env.robot.read('gyro'), 90.0, places=1)

    def test_priorities_change_reward_direction(self):
        from arena_env import ArenaEnv
        ir, _ = self._compile("hardware { target: EV3 motors: [A, B] sensors: [dist@1] }\nwalk forward normally;")
        fast = ArenaEnv(ir, {'efficiency': 1.0, 'safety': 0.0, 'comfort': 0.0, 'curiosity': 0.0}, world=_world())
        fast.reset(seed=0)
        _, r_fast, *_ = fast.step(np.array([1.0, 0.5]))
        fast.reset(seed=0)
        _, r_slow, *_ = fast.step(np.array([0.0, 0.5]))
        self.assertGreater(r_fast, r_slow)


if __name__ == '__main__':
    unittest.main()
