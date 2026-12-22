# arena_env.py — run a compiled Kobe program in the 2D arena, as a Gymnasium env.
#
# Division of labour
# ------------------
# * The Kobe program decides WHAT the robot does: its control flow is executed
#   by LiveIRExecutor, a thin subclass of the Gate-2-verified IRTraceExecutor,
#   so training runs exactly the semantics the equivalence check validated
#   (instead of a third, separately maintained interpreter).
# * The learned policy decides HOW: while the program commands a walk or run,
#   the policy sets a speed scale and a steering correction every tick.
#   Turns, stops and waits are executed exactly as written.
# * The four priority values shape the reward:
#     efficiency  + distance covered
#     safety      - collisions and getting close to obstacles
#     comfort     - abrupt changes in the policy's speed/steering
#     curiosity   + entering arena cells the robot has rarely visited
#
# Action space: Box([0, 0], [1, 1])  ->  speed scale 0.25..1.0, steer -1..1.
# All of [0, 1] so the existing SAC/TD3/DroQ code paths work unchanged.

from __future__ import annotations

import math

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from ir_trace_executor import IRTraceExecutor
from reference_interpreter import Scenario
from sim2d import DT, SENSOR_OFFSET, Robot2D, World, course_world, random_world

BASE_SPEED_CM_S = 15.0         # "walk forward normally"
MAX_SPEED_CM_S = 45.0          # "run forward quickly" = 15 * 1.5 * 2
STEER_MAX_RAD_S = math.radians(60)
ARC_RATE_RAD_S = math.radians(45)    # "walk left/right" curves at this rate
TURN_RATE_RAD_S = math.radians(90)   # "turn left/right" = 90 degrees in 1 s
MOVE_TICKS = 10                       # walk/run lasts 1 s
STOP_TICKS = 2
MAX_WAIT_TICKS = 100
MAX_EPISODE_TICKS = 300               # 30 s of robot time
COURSE_EPISODE_TICKS = 450            # obstacle courses get 45 s
INSTR_BUDGET = 500                    # control-flow instructions per command fetch
CELL_CM = 10.0
SAFE_CLEARANCE_CM = 25.0

ALL_SENSORS = ('dist', 'colour', 'touch', 'IR', 'UV', 'gyro', 'sound')
DEFAULT_SENSORS = ('dist', 'colour')
COMMANDS = ('walk', 'run', 'turn', 'stop', 'wait', 'idle')
COLOURS_OBS = ('white', 'red', 'green', 'blue', 'black')
OBS_DIM = 1 + 1 + 1 + 1 + 1 + 2 + (len(COLOURS_OBS) + 1) + len(COMMANDS) + 1 + 1 + 2 + 2 + 4 + 1


class LiveScenario(Scenario):
    """A Scenario whose readings come from the live robot instead of a script."""

    def __init__(self, robot: Robot2D):
        super().__init__()
        self.robot = robot

    def get_reading(self, sensor: str, step: int):
        return self.robot.read(sensor)

    @property
    def distance_readings(self):            # executor's fallback before any 'observe dist'
        return [self.robot.read('dist')]

    @distance_readings.setter
    def distance_readings(self, _):
        pass


class LiveIRExecutor(IRTraceExecutor):
    """Verified IR executor, driven one motion command at a time."""

    def next_command(self) -> dict:
        start = len(self.trace.events)
        for _ in range(INSTR_BUDGET):
            if self.halted or self.pc >= len(self.ir):
                return {'action': 'halt'}
            self._step_instruction()
            for ev in self.trace.events[start:]:
                if ev.kind == 'action':
                    return dict(ev.details)
            if len(self.trace.events) > 2000:     # keep memory bounded on long loops
                del self.trace.events[:1000]
                start = len(self.trace.events)
        return {'action': 'idle'}


def declared_sensors(ir: list[dict]) -> tuple[str, ...]:
    for instr in ir:
        if instr.get('op') == 'HARDWARE':
            types = [s.get('type') for s in instr.get('sensors', []) if s.get('type') in ALL_SENSORS]
            if types:
                return tuple(dict.fromkeys(types))
    return DEFAULT_SENSORS


class ArenaEnv(gym.Env):
    metadata = {'render_modes': []}

    def __init__(self, ir: list[dict], priorities: dict, algorithm: str = 'SAC',
                 world: World | None = None, randomize: bool = True,
                 sensor_noise: bool = True, max_ticks: int | None = None,
                 weights: dict | None = None, course: bool = False):
        super().__init__()
        self.ir_program = ir
        self.priorities = {k: float(priorities.get(k, 0.5)) for k in ('safety', 'efficiency', 'comfort', 'curiosity')}
        # Reward weights. Kobe derives them from the priority values; the study's
        # RL-controls baseline passes them directly (configs.from_baseline). The
        # same weights give the same environment whichever interface set them.
        p = self.priorities
        self.weights = {k: float(v) for k, v in (weights or {
            'speed': p['efficiency'], 'safety': p['safety'],
            'smooth': p['comfort'], 'novelty': p['curiosity']}).items()}
        self.algorithm = algorithm
        self.fixed_world = world
        self.randomize = randomize and world is None
        self.sensor_noise = sensor_noise
        # course=True: obstacle courses (sim2d.course_world) with a finish strip;
        # reaching it completes the course and ends the run.
        self.course = course
        self.max_ticks = max_ticks or (COURSE_EPISODE_TICKS if course else MAX_EPISODE_TICKS)
        self.sensors = declared_sensors(ir)
        self.action_space = spaces.Box(0.0, 1.0, shape=(2,), dtype=np.float32)
        self.observation_space = spaces.Box(-1.0, 1.0, shape=(OBS_DIM,), dtype=np.float32)
        self._np_rng = np.random.default_rng()
        self.record = False
        self.frames: list[dict] = []

    # ── gym API ──────────────────────────────────────────────────────────────

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        if seed is not None:
            self._np_rng = np.random.default_rng(seed)
        if self.fixed_world:
            world = self.fixed_world
        elif self.course:
            world = course_world(self._np_rng)
        else:
            world = random_world(self._np_rng) if self.randomize else World()
        self.world = world
        self.robot = Robot2D(world, self._np_rng, sensor_noise=self.sensor_noise)
        self.executor = LiveIRExecutor(self.ir_program, LiveScenario(self.robot))
        self.cmd = {'action': 'idle'}
        self.cmd_ticks_total = 1
        self.cmd_ticks_left = 0
        self.prev_action = np.array([0.5, 0.5], dtype=np.float32)
        self.visits: dict[tuple[int, int], int] = {}
        self._last_cell = None
        self._visit(self.robot.x, self.robot.y)
        self.ticks = 0
        self.ep = {'collisions': 0, 'distance': 0.0, 'jerk': 0.0, 'near_ticks': 0,
                   'moving_ticks': 0, 'cmd_counts': {}, 'near_speed_sum': 0.0,
                   'near_speed_n': 0, 'risk': 0.0}
        self.program_done = False
        self.course_completed = False
        self.completed_tick = None
        self.frames = []
        self._last_applied = None
        self._fetch_command()
        self._tick_cmd = self.cmd
        if self.record:
            self._record_frame(0.0, False)
        return self._obs(), {}

    def step(self, action):
        a = np.clip(np.asarray(action, dtype=np.float32).reshape(-1)[:2], 0.0, 1.0)
        if a.shape[0] < 2:
            a = np.array([a[0], 0.5], dtype=np.float32)
        w = self.weights
        kind = self.cmd['action']
        policy_active = kind in ('walk', 'run')

        v, omega = self._command_velocity()
        if policy_active:
            v *= 0.25 + 0.75 * float(a[0])
            omega += (2.0 * float(a[1]) - 1.0) * STEER_MAX_RAD_S
        self._last_applied = (round(0.25 + 0.75 * float(a[0]), 3), round(2.0 * float(a[1]) - 1.0, 3)) \
            if policy_active else None

        clearance_before = self.robot.clearance_ahead()
        res = self.robot.step(v, omega)
        self.ticks += 1
        self.cmd_ticks_left -= 1

        # reward: each term roughly in [-1, 1] per tick before weighting
        r_eff = res['moved'] / (MAX_SPEED_CM_S * DT)
        # Safety charges for SPEED near obstacles, not for time spent near them:
        # a flat per-tick charge made slowing down near an obstacle cost more
        # (more ticks in the zone), so high safety pushed the robot to rush past.
        # proximity is 0 at SAFE_CLEARANCE_CM and 1 at contact; the charge is
        # proximity^2 x forward speed relative to a normal walk.
        near = 0.0
        proximity = 0.0
        if v > 0 and clearance_before < SAFE_CLEARANCE_CM:
            proximity = (SAFE_CLEARANCE_CM - clearance_before) / SAFE_CLEARANCE_CM
            near = proximity ** 2 * (v / BASE_SPEED_CM_S)
        r_safe = 5.0 * float(res['newCollision']) + 0.5 * float(res['blocked']) + near
        jerk = float(np.sum((a - self.prev_action) ** 2)) if policy_active else 0.0
        new_cell = self._visit(self.robot.x, self.robot.y)
        r_cur = (1.0 / math.sqrt(new_cell)) if new_cell else 0.0
        reward = (w['speed'] * r_eff - w['safety'] * r_safe
                  - w['smooth'] * 2.0 * jerk + w['novelty'] * 0.5 * r_cur)

        if policy_active:
            self.prev_action = a.astype(np.float32)
            self.ep['moving_ticks'] += 1
            self.ep['jerk'] += jerk
        self.ep['collisions'] += int(res['newCollision'])
        self.ep['distance'] += res['moved']
        self.ep['near_ticks'] += int(near > 0)
        if proximity > 0:
            self.ep['near_speed_sum'] += res['moved'] / DT
            self.ep['near_speed_n'] += 1
        self.ep['risk'] += near

        self._tick_cmd = self.cmd          # the command this tick executed, for the replay
        finish = self.world.finish
        just_finished = False
        if finish is not None and not self.course_completed and self._over_finish(finish):
            self.course_completed = True
            self.completed_tick = self.ticks
            just_finished = True
        if self.cmd_ticks_left <= 0 and not self.course_completed:
            self._fetch_command()
        terminated = self.program_done or self.course_completed
        truncated = self.ticks >= self.max_ticks and not terminated
        if self.record:
            self._record_frame(reward, res['newCollision'])
            if just_finished:
                self.frames[-1]['finished'] = True
        return self._obs(), float(reward), terminated, truncated, {}

    # ── program execution ────────────────────────────────────────────────────

    def _fetch_command(self):
        cmd = self.executor.next_command()
        kind = cmd['action']
        if kind == 'halt':
            self.program_done = True
            cmd = {'action': 'stop'}
            kind = 'stop'
        self.cmd = cmd
        self.ep['cmd_counts'][kind] = self.ep['cmd_counts'].get(kind, 0) + 1
        if kind in ('walk', 'run', 'turn'):
            n = MOVE_TICKS
        elif kind == 'stop':
            n = STOP_TICKS
        elif kind == 'wait':
            n = int(min(max(round(float(cmd.get('duration', 100)) / (DT * 1000)), 1), MAX_WAIT_TICKS))
        else:
            n = 1
        self.cmd_ticks_total = self.cmd_ticks_left = n

    def _command_velocity(self) -> tuple[float, float]:
        c = self.cmd
        kind = c['action']
        if kind in ('walk', 'run'):
            speed = BASE_SPEED_CM_S * float(c.get('speedMultiplier', 1.0))
            d = c.get('direction', 'forward')
            if d == 'backward':
                return -speed, 0.0
            if d == 'left':
                return speed, ARC_RATE_RAD_S
            if d == 'right':
                return speed, -ARC_RATE_RAD_S
            return speed, 0.0
        if kind == 'turn':
            d = c.get('direction', 'left')
            if d == 'right':
                return 0.0, -TURN_RATE_RAD_S
            if d == 'backward':
                return 0.0, 2 * TURN_RATE_RAD_S
            if d == 'forward':
                return 0.0, 0.0
            return 0.0, TURN_RATE_RAD_S
        return 0.0, 0.0

    # ── observation / bookkeeping ────────────────────────────────────────────

    def _visit(self, x: float, y: float) -> int:
        """Count a visit if the robot entered a new cell; return that cell's visit count (0 if same cell)."""
        cell = (int(x // CELL_CM), int(y // CELL_CM))
        if getattr(self, '_last_cell', None) == cell:
            return 0
        self._last_cell = cell
        self.visits[cell] = self.visits.get(cell, 0) + 1
        return self.visits[cell]

    def _obs(self) -> np.ndarray:
        r, s = self.robot, self.sensors
        o = [
            r.read('dist') / 255.0 if 'dist' in s else 0.0,
            float(r.read('touch')) if 'touch' in s else 0.0,
            r.read('IR') / 100.0 if 'IR' in s else 0.0,
            r.read('UV') / 11.0 if 'UV' in s else 0.0,
            (r.read('sound') - 30.0) / 60.0 if 'sound' in s else 0.0,
        ]
        if 'gyro' in s:
            yaw = math.radians(r.read('gyro'))
            o += [math.sin(yaw), math.cos(yaw)]
        else:
            o += [0.0, 0.0]
        colour = r.read('colour')['name'] if 'colour' in s else None
        o += [1.0 if colour == c else 0.0 for c in COLOURS_OBS]
        o.append(1.0 if colour is not None and colour not in COLOURS_OBS else 0.0)
        kind = self.cmd['action']
        o += [1.0 if kind == c else 0.0 for c in COMMANDS]
        o.append(BASE_SPEED_CM_S * float(self.cmd.get('speedMultiplier', 0.0)) / MAX_SPEED_CM_S
                 if kind in ('walk', 'run') else 0.0)
        o.append(1.0 - self.cmd_ticks_left / max(self.cmd_ticks_total, 1))
        o += [r.v / MAX_SPEED_CM_S, r.omega / (2 * TURN_RATE_RAD_S)]
        o += [float(self.prev_action[0]), float(self.prev_action[1]) * 2 - 1]
        o += [self.weights[k] for k in ('speed', 'safety', 'smooth', 'novelty')]
        # Closeness from the same distance reading, 0 beyond 2 x SAFE_CLEARANCE_CM and
        # 1 at contact: dist/255 alone changes by only 0.04 across the 15-25 cm band
        # where the safety reward acts, which the network barely resolves.
        o.append(max(0.0, 1.0 - r.read('dist') / (2 * SAFE_CLEARANCE_CM)) if 'dist' in s else 0.0)
        return np.clip(np.asarray(o, dtype=np.float32), -1.0, 1.0)

    def _record_frame(self, reward: float, collision: bool):
        r = self.robot
        readings = {}
        for s in self.sensors:
            val = r.read(s, noisy=False)
            readings[s] = val['name'] if s == 'colour' else (bool(val) if s == 'touch' else round(float(val), 1))
        applied = self._last_applied
        self.frames.append({
            't': self.ticks, 'x': round(r.x, 2), 'y': round(r.y, 2), 'theta': round(r.theta, 4),
            'v': round(r.v, 2), 'cmd': self._tick_cmd['action'], 'dir': self._tick_cmd.get('direction'),
            'speed': self._tick_cmd.get('speedMultiplier'),
            'collision': bool(collision), 'contact': bool(r.in_contact),
            'dist': round(r.read('dist', noisy=False), 1), 'readings': readings,
            'policy': {'speedScale': applied[0], 'steer': applied[1]} if applied else None,
            'reward': round(float(reward), 4),
        })

    def _over_finish(self, finish) -> bool:
        """True when the robot centre or its colour-sensor point is in the finish
        zone, so a program that stops on `colour is yellow` counts as finished."""
        r = self.robot
        sx = r.x + SENSOR_OFFSET * math.cos(r.theta)
        sy = r.y + SENSOR_OFFSET * math.sin(r.theta)
        return finish.contains(r.x, r.y) or finish.contains(sx, sy)

    def episode_metrics(self) -> dict:
        e = self.ep
        cells = len(self.visits)
        return {
            'collisions': e['collisions'],
            'distanceCm': round(e['distance'], 1),
            'meanSpeedCmS': round(e['distance'] / max(self.ticks * DT, DT), 2),
            'jerk': round(e['jerk'] / max(e['moving_ticks'], 1), 4),
            'nearMissFraction': round(e['near_ticks'] / max(self.ticks, 1), 4),
            # mean speed while closer than SAFE_CLEARANCE_CM to something ahead
            'nearSpeedCmS': round(e['near_speed_sum'] / e['near_speed_n'], 2) if e['near_speed_n'] else 0.0,
            # the safety reward's speed-near-obstacle charge, summed over the episode
            'risk': round(e['risk'], 3),
            'cellsVisited': cells,
            'ticks': self.ticks,
            'programFinished': bool(self.program_done),
            **({'courseCompleted': bool(self.course_completed),
                'completionTimeS': round(self.completed_tick * DT, 1) if self.completed_tick else None}
               if self.course else {}),
        }
