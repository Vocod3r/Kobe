# sim2d.py — Kobe 2D arena simulator
#
# A top-down, differential-drive robot in a walled arena with box obstacles,
# coloured floor patches, a UV lamp and a sound source. Every Kobe sensor is
# computed from geometry, in the units the EV3 sensors report:
#
#   dist    forward ultrasonic range, cm, 0–255 (EV3 UltrasonicSensor max)
#   colour  floor colour under the sensor point, {'name', 'nm'}
#   touch   front bumper in contact this tick, bool
#   IR      obstacle signal strength in a forward cone, 0 (nothing within
#           IR_RANGE_CM) .. 100 (touching). 'IR detected' is signal > 0.
#   UV      UV index 0–11, falling off with distance from the lamp
#   gyro    yaw angle relative to the start heading, degrees, -180..180
#           (what an EV3 gyro reports when mounted flat)
#   sound   sound pressure, dB, 30 (ambient) .. 90 (at the source)
#
# The simulator knows nothing about Kobe programs or RL. arena_env.py runs a
# compiled program on top of it.

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

DT = 0.1                    # seconds per tick
ROBOT_RADIUS = 7.0          # cm (EV3 driving base is ~14–15 cm wide)
SENSOR_OFFSET = 6.0         # cm ahead of centre for colour sensor / sonar
US_MAX_CM = 255.0
IR_RANGE_CM = 70.0
IR_HALF_ANGLE = math.radians(20)

FLOOR_COLOUR = 'white'
COLOUR_NM = {
    'red': 650, 'orange': 600, 'yellow': 580, 'green': 530, 'blue': 470,
    'indigo': 440, 'violet': 410, 'white': 0, 'black': 0, 'none': 0,
}


@dataclass
class Rect:
    x0: float
    y0: float
    x1: float
    y1: float

    def contains(self, x: float, y: float) -> bool:
        return self.x0 <= x <= self.x1 and self.y0 <= y <= self.y1

    def to_dict(self) -> dict:
        return {'x0': self.x0, 'y0': self.y0, 'x1': self.x1, 'y1': self.y1}


@dataclass
class Patch(Rect):
    colour: str = 'red'

    def to_dict(self) -> dict:
        return {**super().to_dict(), 'colour': self.colour}


@dataclass
class World:
    width: float = 200.0
    height: float = 150.0
    obstacles: list[Rect] = field(default_factory=list)
    patches: list[Patch] = field(default_factory=list)
    uv_lamp: tuple[float, float] = (150.0, 120.0)
    sound_source: tuple[float, float] = (180.0, 30.0)
    start: tuple[float, float, float] = (25.0, 75.0, 0.0)   # x, y, heading (rad)
    finish: Patch | None = None      # obstacle course only: reaching it completes the course

    def to_dict(self) -> dict:
        return {
            'width': self.width, 'height': self.height,
            'obstacles': [o.to_dict() for o in self.obstacles],
            'patches': [p.to_dict() for p in self.patches],
            'uvLamp': list(self.uv_lamp), 'soundSource': list(self.sound_source),
            'start': list(self.start), 'robotRadius': ROBOT_RADIUS,
            'finish': self.finish.to_dict() if self.finish else None,
        }


def random_world(rng: np.random.Generator, n_obstacles: tuple[int, int] = (2, 4)) -> World:
    """A randomised arena. Obstacles keep clear of the start area and each other."""
    w = World()
    sx, sy, _ = w.start
    target = int(rng.integers(n_obstacles[0], n_obstacles[1] + 1))
    tries = 0
    while len(w.obstacles) < target and tries < 200:
        tries += 1
        bw, bh = rng.uniform(12, 35), rng.uniform(12, 35)
        x0 = rng.uniform(55, w.width - 10 - bw)
        y0 = rng.uniform(10, w.height - 10 - bh)
        r = Rect(x0, y0, x0 + bw, y0 + bh)
        if _rect_circle_overlap(r, sx, sy, 35):
            continue
        if any(_rects_overlap(r, o, margin=20) for o in w.obstacles):
            continue
        w.obstacles.append(r)
    for colour in ('red', 'green', 'blue'):
        for _ in range(50):
            pw, ph = rng.uniform(20, 35), rng.uniform(20, 35)
            x0 = rng.uniform(5, w.width - 5 - pw)
            y0 = rng.uniform(5, w.height - 5 - ph)
            p = Patch(x0, y0, x0 + pw, y0 + ph, colour=colour)
            if not any(_rects_overlap(p, o, margin=0) for o in w.obstacles) \
               and not any(_rects_overlap(p, q, margin=5) for q in w.patches):
                w.patches.append(p)
                break
    w.uv_lamp = (float(rng.uniform(40, w.width - 20)), float(rng.uniform(20, w.height - 20)))
    w.sound_source = (float(rng.uniform(40, w.width - 20)), float(rng.uniform(20, w.height - 20)))
    jitter = rng.uniform(-0.3, 0.3)
    w.start = (sx, sy + float(rng.uniform(-15, 15)), float(jitter))
    return w


COURSE_FINISH_X = 170.0     # the finish strip covers x >= this, full height
COURSE_GAP_CM = 24.0        # obstacles keep at least this far apart (robot is 14 cm wide)


def course_world(rng: np.random.Generator, n_obstacles: tuple[int, int] = (3, 5)) -> World:
    """An obstacle course: start on the left facing right, a yellow finish strip
    along the right wall, and 3-5 boxes in between, spaced so a gap always lets
    the robot through. The finish strip is a floor patch, so a program can detect
    it with `colour is yellow`. Separate from random_world so the free arenas
    (and everything trained or validated on them) are unchanged."""
    w = World()
    w.start = (20.0, float(rng.uniform(40, 110)), float(rng.uniform(-0.15, 0.15)))
    w.finish = Patch(COURSE_FINISH_X, 0.0, w.width, w.height, colour='yellow')
    sx, sy, _ = w.start
    target = int(rng.integers(n_obstacles[0], n_obstacles[1] + 1))
    tries = 0
    while len(w.obstacles) < target and tries < 400:
        tries += 1
        bw, bh = rng.uniform(12, 28), rng.uniform(15, 40)
        x0 = rng.uniform(50, COURSE_FINISH_X - 15 - bw)
        y0 = rng.uniform(8, w.height - 8 - bh)
        r = Rect(x0, y0, x0 + bw, y0 + bh)
        if _rect_circle_overlap(r, sx, sy, 30):
            continue
        if any(_rects_overlap(r, o, margin=COURSE_GAP_CM) for o in w.obstacles):
            continue
        w.obstacles.append(r)
    w.patches = [w.finish]
    w.uv_lamp = (float(rng.uniform(60, 150)), float(rng.uniform(20, w.height - 20)))
    w.sound_source = (float(rng.uniform(60, 150)), float(rng.uniform(20, w.height - 20)))
    return w


def _rects_overlap(a: Rect, b: Rect, margin: float = 0.0) -> bool:
    return not (a.x1 + margin < b.x0 or b.x1 + margin < a.x0 or
                a.y1 + margin < b.y0 or b.y1 + margin < a.y0)


def _rect_circle_overlap(r: Rect, cx: float, cy: float, radius: float) -> bool:
    nx = min(max(cx, r.x0), r.x1)
    ny = min(max(cy, r.y0), r.y1)
    return (cx - nx) ** 2 + (cy - ny) ** 2 < radius ** 2


def _ray_rect(ox, oy, dx, dy, r: Rect) -> float:
    """Distance along unit ray (dx, dy) from (ox, oy) to rect r, or inf (slab method)."""
    tmin, tmax = -math.inf, math.inf
    for o, d, lo, hi in ((ox, dx, r.x0, r.x1), (oy, dy, r.y0, r.y1)):
        if abs(d) < 1e-12:
            if o < lo or o > hi:
                return math.inf
        else:
            t1, t2 = (lo - o) / d, (hi - o) / d
            if t1 > t2:
                t1, t2 = t2, t1
            tmin, tmax = max(tmin, t1), min(tmax, t2)
            if tmin > tmax:
                return math.inf
    if tmax < 0:
        return math.inf
    return max(tmin, 0.0)


class Robot2D:
    """Differential-drive robot state plus geometric sensor models."""

    def __init__(self, world: World, rng: np.random.Generator | None = None,
                 sensor_noise: bool = True):
        self.world = world
        self.rng = rng or np.random.default_rng(0)
        self.sensor_noise = sensor_noise
        self.reset()

    def reset(self):
        self.x, self.y, self.theta = self.world.start
        self.theta0 = self.theta
        self.v = 0.0          # cm/s
        self.omega = 0.0      # rad/s
        self.in_contact = False
        self.collisions = 0
        self.distance_travelled = 0.0
        self.t = 0

    # ── physics ──────────────────────────────────────────────────────────────

    def collides_at(self, x: float, y: float) -> bool:
        w = self.world
        if x - ROBOT_RADIUS < 0 or y - ROBOT_RADIUS < 0 or \
           x + ROBOT_RADIUS > w.width or y + ROBOT_RADIUS > w.height:
            return True
        return any(_rect_circle_overlap(o, x, y, ROBOT_RADIUS) for o in w.obstacles)

    def step(self, v: float, omega: float) -> dict:
        """Advance one tick with commanded linear (cm/s) and angular (rad/s) velocity.

        Rotation always succeeds (a circle cannot rotate into a wall). Translation
        that would intersect a wall or obstacle is blocked; the robot stays put and
        the bumper registers contact. A collision is counted once per contact.
        """
        self.theta = (self.theta + omega * DT + math.pi) % (2 * math.pi) - math.pi
        nx = self.x + v * math.cos(self.theta) * DT
        ny = self.y + v * math.sin(self.theta) * DT
        new_collision = False
        moved = 0.0
        if self.collides_at(nx, ny):
            if not self.in_contact:
                self.collisions += 1
                new_collision = True
            self.in_contact = True
            v_eff = 0.0
        else:
            moved = math.hypot(nx - self.x, ny - self.y)
            self.x, self.y = nx, ny
            self.in_contact = False
            v_eff = v
        self.v, self.omega = v_eff, omega
        self.distance_travelled += moved
        self.t += 1
        return {'moved': moved, 'newCollision': new_collision, 'blocked': new_collision or self.in_contact}

    # ── sensors ──────────────────────────────────────────────────────────────

    def clearance_ahead(self) -> float:
        """True (noise-free) free distance in front of the robot's bumper, cm."""
        return max(0.0, self._ray(self.theta) - ROBOT_RADIUS)

    def _ray(self, angle: float) -> float:
        dx, dy = math.cos(angle), math.sin(angle)
        w = self.world
        best = math.inf
        for wall in (Rect(-1e3, -1e3, 0, w.height + 1e3), Rect(w.width, -1e3, w.width + 1e3, w.height + 1e3),
                     Rect(-1e3, -1e3, w.width + 1e3, 0), Rect(-1e3, w.height, w.width + 1e3, w.height + 1e3)):
            best = min(best, _ray_rect(self.x, self.y, dx, dy, wall))
        for o in w.obstacles:
            best = min(best, _ray_rect(self.x, self.y, dx, dy, o))
        return best

    def read(self, sensor: str, noisy: bool = True):
        """Current reading. noisy=False gives the noise-free value without
        touching the RNG (used for display, so recording a replay never changes
        what the robot experiences)."""
        if sensor == 'dist':
            d = self._ray(self.theta) - SENSOR_OFFSET
            if self.sensor_noise and noisy:
                d += float(self.rng.normal(0, 0.5))
            return float(min(max(d, 0.0), US_MAX_CM))
        if sensor == 'colour':
            sx = self.x + SENSOR_OFFSET * math.cos(self.theta)
            sy = self.y + SENSOR_OFFSET * math.sin(self.theta)
            name = FLOOR_COLOUR
            for p in self.world.patches:
                if p.contains(sx, sy):
                    name = p.colour
            return {'name': name, 'nm': COLOUR_NM.get(name, 0)}
        if sensor == 'touch':
            return bool(self.in_contact)
        if sensor == 'IR':
            near = min(self._ray(self.theta + a) for a in (-IR_HALF_ANGLE, 0.0, IR_HALF_ANGLE)) - ROBOT_RADIUS
            if near >= IR_RANGE_CM:
                return 0.0
            return float(round(100.0 * (1.0 - max(near, 0.0) / IR_RANGE_CM), 1))
        if sensor == 'UV':
            d = math.hypot(self.x - self.world.uv_lamp[0], self.y - self.world.uv_lamp[1])
            return float(round(11.0 * math.exp(-d * d / (2 * 30.0 ** 2)), 2))
        if sensor == 'gyro':
            yaw = (self.theta - self.theta0 + math.pi) % (2 * math.pi) - math.pi
            return float(round(math.degrees(yaw), 1))
        if sensor == 'sound':
            d = math.hypot(self.x - self.world.sound_source[0], self.y - self.world.sound_source[1])
            return float(round(30.0 + 60.0 * math.exp(-d / 50.0), 1))
        return None
