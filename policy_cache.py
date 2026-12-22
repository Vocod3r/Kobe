# policy_cache.py — trained robots stored by (program, effective config, budget, seed).
#
# The study pre-trains every configuration a participant can reach (study/pretrain.py),
# so a session never waits for training and every participant who picks the same
# setting sees the same robot. The key is the EFFECTIVE config (configs.py), so a
# Kobe setting and its baseline equivalent share one entry.
#
# Layout:  <cache dir>/<key>/policy.pt   trained actor (backend checkpoint)
#                           /eval.json   metrics over the 20 fixed evaluation arenas
#                           /meta.json   program, config, budget, seed, training time

from __future__ import annotations

import json
import os
import pathlib
import time

from configs import config_key

DEFAULT_DIR = pathlib.Path(os.environ.get('KOBE_POLICY_CACHE',
                                          pathlib.Path(__file__).resolve().parent / 'study' / 'cache'))
STUDY_SEED = 1


def entry_dir(key: str, cache_dir: pathlib.Path | None = None) -> pathlib.Path:
    return pathlib.Path(cache_dir or DEFAULT_DIR) / key


def lookup(ir, effective, trial_level, seed=STUDY_SEED, cache_dir=None) -> dict | None:
    key = config_key(ir, effective, trial_level, seed)
    d = entry_dir(key, cache_dir)
    if (d / 'policy.pt').exists() and (d / 'eval.json').exists():
        return {'key': key, 'policyPath': str(d / 'policy.pt'),
                'metrics': json.loads((d / 'eval.json').read_text()), 'cached': True}
    return None


def train_into_cache(ir, priorities, effective, trial_level, seed=STUDY_SEED, cache_dir=None,
                     progress_callback=None, should_stop=None) -> dict:
    """Train one configuration and store it. A run stopped early is not cached."""
    from backend import train_policy
    key = config_key(ir, effective, trial_level, seed)
    d = entry_dir(key, cache_dir)
    d.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    tmp = d / 'policy.pt.part'
    res = train_policy(ir, priorities, effective['algorithm'], trial_level,
                       progress_callback=progress_callback, seed=seed, world='arena',
                       save_path=str(tmp), effective=effective, should_stop=should_stop)
    if res.get('stoppedEarly'):
        tmp.unlink(missing_ok=True)
        return {'key': key, 'policyPath': None, 'metrics': res['metrics'], 'cached': False,
                'stoppedEarly': True}
    tmp.replace(d / 'policy.pt')
    (d / 'eval.json').write_text(json.dumps(res['metrics'], indent=1))
    (d / 'meta.json').write_text(json.dumps({
        'effective': effective, 'trialLevel': trial_level, 'seed': seed,
        'seconds': round(time.time() - t0, 1),
        'ir': [i for i in ir if i.get('op') != 'POLICY'],
    }, indent=1))
    return {'key': key, 'policyPath': str(d / 'policy.pt'), 'metrics': res['metrics'], 'cached': False}


def get_or_train(ir, priorities, effective, trial_level, seed=STUDY_SEED, cache_dir=None,
                 progress_callback=None, should_stop=None) -> dict:
    hit = lookup(ir, effective, trial_level, seed, cache_dir)
    if hit:
        return hit
    return train_into_cache(ir, priorities, effective, trial_level, seed, cache_dir,
                            progress_callback, should_stop)
