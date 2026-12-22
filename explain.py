# explain.py — the Kobe Inspector: a plain-language account of what a compiled
# program will do in the arena simulator and how its priority values shape
# what the robot learns.
#
# Everything here is derived from the compiled IR and from arena_env's own
# constants and reward terms, so the explanation cannot drift from what the
# simulator actually does. If you change a reward term in arena_env.py, change
# PRIORITY_TERMS below in the same commit (tests/test_explain.py checks the
# numbers that can be checked).

from __future__ import annotations

import math

from arena_env import (ARC_RATE_RAD_S, BASE_SPEED_CM_S, CELL_CM, MAX_EPISODE_TICKS,
                       MOVE_TICKS, SAFE_CLEARANCE_CM, STEER_MAX_RAD_S, TURN_RATE_RAD_S,
                       declared_sensors)
from sim2d import DT, IR_RANGE_CM, US_MAX_CM

PRIORITY_KEYS = ('safety', 'efficiency', 'comfort', 'curiosity')

SENSOR_TEXT = {
    'dist': f'Distance (ultrasonic): how far the nearest thing straight ahead is, 0–{US_MAX_CM:.0f} cm.',
    'colour': 'Colour: the colour of the floor under the front of the robot.',
    'touch': 'Touch: whether the front bumper is pressed against something.',
    'IR': f'Infrared: how close the nearest thing is in a cone in front, 0 (nothing within {IR_RANGE_CM:.0f} cm) to 100 (touching).',
    'UV': 'UV: UV index 0–11, highest next to the UV lamp.',
    'gyro': 'Gyro: how far the robot has turned since it started, in degrees.',
    'sound': 'Sound: loudness in dB, from 30 (quiet) up to 90 next to the sound source.',
}

# What each priority value does to the robot's training. 'term' describes the
# reward term in arena_env.ArenaEnv.step; 'effect' is the behaviour it pushes
# towards; 'gives_up' is what pushing harder on it usually costs.
PRIORITY_TERMS = {
    'safety': {
        'label': 'Safety',
        'term': (f'The robot loses points for speed when something is less than '
                 f'{SAFE_CLEARANCE_CM:.0f} cm ahead (more the closer it is), loses a lot for '
                 'each new bump, and loses a little for every moment it is pressed against something.'),
        'effect': 'slow down and steer away when something is close ahead',
        'gives_up': 'speed near obstacles',
    },
    'efficiency': {
        'label': 'Efficiency',
        'term': 'The robot earns points for every centimetre it actually moves.',
        'effect': 'drive faster during walks and runs',
        'gives_up': 'caution near obstacles',
    },
    'comfort': {
        'label': 'Comfort',
        'term': 'The robot loses points for sudden changes in its own speed or steering.',
        'effect': 'change speed and direction smoothly',
        'gives_up': 'quick reactions',
    },
    'curiosity': {
        'label': 'Curiosity',
        'term': (f'The robot earns points for reaching parts of the arena it has rarely been to '
                 f'(the arena is divided into {CELL_CM:.0f} cm squares; full points for a new square, '
                 'fewer each time it returns).'),
        'effect': 'steer towards ground it has not covered yet',
        'gives_up': 'staying on a familiar path',
    },
}

# Pairs of priorities that pull in opposite directions.
TENSIONS = [
    ('safety', 'efficiency', 'Safety and efficiency pull against each other: one rewards slowing near '
                             'obstacles, the other rewards speed everywhere.'),
    ('comfort', 'curiosity', 'Comfort and curiosity can pull against each other: exploring new ground '
                             'often needs sharper steering.'),
]


def _commands(ir: list[dict]) -> list[str]:
    """Distinct motion commands in the program, in first-use order, described in arena terms."""
    seconds = MOVE_TICKS * DT
    out: list[str] = []
    for ins in ir:
        op = ins.get('op')
        text = None
        if op in ('WALK', 'RUN'):
            verb = 'walk' if op == 'WALK' else 'run'
            mult = float(ins.get('speedMultiplier', 1.0))
            speed = BASE_SPEED_CM_S * mult
            word = {0.5: 'slowly', 1.0: 'normally', 1.5: 'quickly'}.get(mult / (2 if op == 'RUN' else 1), '')
            d = ins.get('direction', 'forward')
            verb = f'{verb} {d} {word}'.strip()
            if d in ('left', 'right'):
                text = (f'{verb}: moves forward at {speed:g} cm/s for {seconds:g} s while curving '
                        f'{d} at {math.degrees(ARC_RATE_RAD_S):.0f}° a second')
            else:
                text = f'{verb}: moves {d} at {speed:g} cm/s for {seconds:g} s'
        elif op == 'TURN':
            d = ins.get('direction', 'left')
            deg = 180 if d == 'backward' else (0 if d == 'forward' else math.degrees(TURN_RATE_RAD_S) * seconds)
            text = f'turn {d}: turns {deg:.0f}° on the spot in {seconds:g} s'
        elif op == 'STOP':
            text = 'stop: stands still for a moment'
        elif op == 'WAIT':
            ms = float(ins.get('durationMs', 0))
            text = f'wait: stands still for {ms / 1000:g} s'
        if text and text not in out:
            out.append(text)
    return out


def _control_flow(ir: list[dict]) -> list[str]:
    notes = []
    ops = [i.get('op') for i in ir]
    if 'SENSE' in ops:
        notes.append('It reads its sensors at each observe block and picks a branch from what they say at that moment.')
    if 'LOOP_START' in ops:
        counts = sorted({i['count'] for i in ir if i.get('op') == 'LOOP_START'})
        notes.append(f'It repeats a loop ({", ".join(str(c) for c in counts)} times).')
    if 'JUMP_IF_TRUE' in ops:
        notes.append('It repeats a loop until a condition becomes true.')
    notes.append(f'A run ends when the program finishes or after {MAX_EPISODE_TICKS * DT:.0f} seconds, '
                 'whichever comes first.')
    return notes


def _has_hardware(ir: list[dict]) -> bool:
    return any(i.get('op') == 'HARDWARE' and i.get('sensors') for i in ir)


def _level(v: float) -> str:
    if v >= 0.75:
        return 'high'
    if v >= 0.4:
        return 'medium'
    if v > 0.0:
        return 'low'
    return 'off'


def explain(ir: list[dict], priorities: dict) -> dict:
    """Plain-language explanation of a compiled program, for the Inspector panel."""
    p = {k: float(priorities.get(k, 0.5)) for k in PRIORITY_KEYS}
    ranked = sorted(PRIORITY_KEYS, key=lambda k: -p[k])
    total = sum(p.values()) or 1.0
    top = ranked[0]

    rows = []
    for k in PRIORITY_KEYS:
        t = PRIORITY_TERMS[k]
        share = p[k] / total
        if p[k] == 0:
            reading = f'At 0, this has no effect on training.'
        elif k == top and p[top] > p[ranked[1]]:
            reading = (f'Your strongest priority, so the robot will mostly learn to {t["effect"]}, '
                       f'even at the cost of {t["gives_up"]}.')
        else:
            reading = f'{_level(p[k]).capitalize()}: pushes the robot to {t["effect"]}.'
        rows.append({
            'key': k, 'label': t['label'], 'value': round(p[k], 2), 'level': _level(p[k]),
            'sharePct': round(100 * share), 'rewardTerm': t['term'], 'reading': reading,
        })

    tensions = []
    for a, b, text in TENSIONS:
        if p[a] >= 0.4 and p[b] >= 0.4:
            tensions.append(text + f' With {PRIORITY_TERMS[a]["label"].lower()} {p[a]:.2f} and '
                                   f'{PRIORITY_TERMS[b]["label"].lower()} {p[b]:.2f}, '
                            + ('expect a compromise.' if abs(p[a] - p[b]) < 0.2 else
                               f'{PRIORITY_TERMS[a if p[a] > p[b] else b]["label"].lower()} should win.'))

    sensors = list(declared_sensors(ir))
    return {
        'summary': (f'Your program decides what the robot does. Training decides how it drives during '
                    f'walks and runs, guided mostly by {PRIORITY_TERMS[top]["label"].lower()} '
                    f'({p[top]:.2f}).'),
        'program': {
            'heading': 'What your program decides',
            'commands': _commands(ir),
            'flow': _control_flow(ir),
        },
        'learning': {
            'heading': 'What the robot learns',
            'points': [
                'Only how to drive during walk and run commands: how fast (between a quarter of and the full '
                'speed your program asks for) and how much to steer (up to '
                f'{math.degrees(STEER_MAX_RAD_S):.0f}° a second either way).',
                'It never skips, adds or changes commands. Turns, stops and waits happen exactly as written.',
                'It learns by trying many runs in randomly arranged arenas and keeping what scores best '
                'under your priority values.',
            ],
        },
        'sensors': {
            'heading': 'What the robot can sense',
            'items': [SENSOR_TEXT.get(s, s) for s in sensors],
            'note': ('Only the sensors listed in your hardware block' if _has_hardware(ir) else
                     'Your program has no hardware block, so the robot gets the default sensors')
                    + '. Your program and the trained robot both use the same ones.',
        },
        'priorities': {
            'heading': 'How your priorities shape training',
            'rows': rows,
            'ranking': [PRIORITY_TERMS[k]['label'] for k in ranked],
            'tensions': tensions,
            'note': 'Priority values are compared with each other: raising one also makes the others '
                    'count for relatively less.',
        },
    }
