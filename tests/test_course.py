"""Tests for the obstacle-course mode and the example course program.

Run:  python -m unittest tests.test_course -v
"""

import os
import unittest

import numpy as np

from sim2d import COURSE_FINISH_X, ROBOT_RADIUS, course_world

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EXAMPLE = os.path.join(ROOT, 'examples', 'obstacle_course.kobe')

DRIVE_EAST = """algorithm SAC
hardware {
    target: EV3
    motors: [A, B]
    sensors: [colour@1]
}
observe(colour) { colour is yellow then { stop; } }
loop until (colour is yellow) {
    observe(colour) { colour is white then { walk forward normally; } }
}
stop;
"""


def _compile(src, validate=False):
    from pipeline import run
    r = run(src, validate=validate)
    assert not r.get('blocked'), r.get('diagnostics')
    return r


class CourseWorldTests(unittest.TestCase):

    def test_layout_has_finish_and_clear_start(self):
        for seed in range(100):
            w = course_world(np.random.default_rng(seed))
            self.assertIsNotNone(w.finish)
            self.assertEqual(w.finish.colour, 'yellow')
            self.assertEqual(w.finish.x0, COURSE_FINISH_X)
            x, y, _ = w.start
            for o in w.obstacles:
                self.assertFalse(o.x0 - ROBOT_RADIUS < x < o.x1 + ROBOT_RADIUS
                                 and o.y0 - ROBOT_RADIUS < y < o.y1 + ROBOT_RADIUS, seed)
                self.assertLess(o.x1, COURSE_FINISH_X)
            self.assertIn('finish', w.to_dict())

    def test_free_arena_has_no_finish(self):
        from simulate import run_episode
        r = _compile(DRIVE_EAST)
        ro = run_episode(r['ir'], r['priorities'], 2027)
        self.assertFalse(ro['course'])
        self.assertIsNone(ro['world'].get('finish'))
        self.assertNotIn('courseCompleted', ro['metrics'])


class CourseCompletionTests(unittest.TestCase):

    def test_reaching_finish_ends_episode_and_marks_frame(self):
        from simulate import run_episode
        r = _compile(DRIVE_EAST)
        # an empty course: rebuild a seed whose straight line east is clear
        for seed in range(2000, 2100):
            ro = run_episode(r['ir'], r['priorities'], seed, course=True)
            if ro['metrics']['courseCompleted']:
                break
        else:
            self.fail('driving straight east never reached the finish')
        finished = [f for f in ro['frames'] if f.get('finished')]
        self.assertEqual(len(finished), 1)
        self.assertIs(ro['frames'][-1], finished[0])
        self.assertGreater(ro['metrics']['completionTimeS'], 0)
        self.assertGreaterEqual(ro['frames'][-1]['x'] + 6.0, COURSE_FINISH_X)  # sensor point is 6 cm ahead

    def test_example_program_compiles_with_gate2_and_finishes_courses(self):
        from simulate import run_episode
        with open(EXAMPLE) as fh:
            r = _compile(fh.read(), validate=True)
        self.assertTrue(r['gate2']['passed'], r['gate2'].get('errors'))
        done = [run_episode(r['ir'], r['priorities'], s, course=True)['metrics']['courseCompleted']
                for s in range(2027, 2037)]
        self.assertTrue(done[0], 'the first course shown in the simulator should be completed')
        self.assertGreaterEqual(sum(done), 6)


class Gate2CapTests(unittest.TestCase):

    def test_loop_that_never_ends_in_scenario_is_capped_not_hung(self):
        r = _compile(DRIVE_EAST, validate=True)
        g = r['gate2']
        self.assertTrue(g['passed'], g.get('errors'))
        self.assertIn('trace_equivalence_capped', g['checks'])


if __name__ == '__main__':
    unittest.main()
