# configs.py — the two control vocabularies used in the study, and the single
# training configuration both of them map onto.
#
#   Kobe (semantic):     safety, efficiency, comfort, curiosity          (0..1 each)
#   Baseline (RL terms): reward weights + learning rate, discount factor,
#                        exploration (entropy target)
#
# Both produce an EffectiveConfig: the reward weights ArenaEnv uses plus the
# trainer's hyperparameters. Equal effective configs train the same robot, so
# the two interfaces can reach exactly the same set of behaviours and differ
# only in how the controls are named and explained. The policy cache is keyed
# by the effective config, not by which interface produced it.

from __future__ import annotations

import hashlib
import json
import pathlib

PRIORITY_KEYS = ('safety', 'efficiency', 'comfort', 'curiosity')

DEFAULT_LR = 3e-4
DEFAULT_GAMMA = 0.99

# Baseline controls, in RL vocabulary, with plain-language help text of the
# same length and detail as the Kobe Inspector, so neither interface is
# disadvantaged by missing information (reviewer 1). 'maps_to' says which
# effective field the control sets.
_CONTROLS = json.loads((pathlib.Path(__file__).resolve().parent / 'study' / 'controls.json')
                       .read_text(encoding='utf-8'))
# Baseline controls, in RL vocabulary, with plain-language help text of the same
# length and detail as Kobe's own controls, so neither interface is disadvantaged
# by missing information (reviewer 1). The study window reads the same file.
BASELINE_CONTROLS = _CONTROLS['baseline']
KOBE_CONTROLS = _CONTROLS['kobe']


def _round(v: float) -> float:
    return round(float(v), 4)


def from_priorities(priorities: dict, algorithm: str = 'SAC') -> dict:
    """Effective config for the Kobe interface (and every non-study use of Kobe)."""
    p = {k: float(priorities.get(k, 0.5)) for k in PRIORITY_KEYS}
    return {
        'algorithm': algorithm,
        'weights': {'speed': _round(p['efficiency']), 'safety': _round(p['safety']),
                    'smooth': _round(p['comfort']), 'novelty': _round(p['curiosity'])},
        'entropy': _round(p['curiosity']),      # Kobe's curiosity also sets the SAC entropy target
        'lr': DEFAULT_LR,
        'gamma': DEFAULT_GAMMA,
    }


def from_baseline(controls: dict, algorithm: str = 'SAC') -> dict:
    """Effective config for the baseline interface."""
    d = {c['key']: c['default'] for c in BASELINE_CONTROLS}
    d.update({k: v for k, v in controls.items() if v is not None})
    return {
        'algorithm': algorithm,
        'weights': {'speed': _round(d['w_speed']), 'safety': _round(d['w_collision']),
                    'smooth': _round(d['w_smooth']), 'novelty': _round(d['w_novelty'])},
        'entropy': _round(d['entropy']),
        'lr': float(d['lr']),
        'gamma': float(d['gamma']),
    }


def baseline_from_priorities(priorities: dict) -> dict:
    """The baseline control settings that give the same effective config as these priorities."""
    eff = from_priorities(priorities)
    return {'w_speed': eff['weights']['speed'], 'w_collision': eff['weights']['safety'],
            'w_smooth': eff['weights']['smooth'], 'w_novelty': eff['weights']['novelty'],
            'entropy': eff['entropy'], 'lr': eff['lr'], 'gamma': eff['gamma']}


def config_key(ir: list[dict], effective: dict, trial_level: int, seed: int) -> str:
    """Cache key: same program + same effective config + same training budget and seed."""
    body = {'ir': [i for i in ir if i.get('op') != 'POLICY'],   # POLICY carries the source's values only
            'cfg': effective, 'level': int(trial_level), 'seed': int(seed)}
    return hashlib.sha256(json.dumps(body, sort_keys=True).encode()).hexdigest()[:24]
