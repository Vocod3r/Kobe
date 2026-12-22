"""Pre-train every configuration a study participant can reach, then check the stimuli.

    python study/pretrain.py --jobs 2            # train what is missing (about an hour on 2 cores)
    python study/pretrain.py --check-only        # just report on what is cached

For each study program (practice, A, B) it trains the grid of editable values
(study/tasks.json: 'editable', 'step'; other priorities locked) into the policy
cache. Then it reports:
  * monotonicity: how often a step up in safety lowers speed near obstacles and
    collisions, and a step up in efficiency raises average speed, on the 20
    evaluation arenas. This is how predictable the controls actually are.
  * every predict/transfer item whose 'correct' answer (from the trained robots'
    real behaviour) disagrees with the answer its wording implies. Replace or
    reword those items before running participants.
"""
from __future__ import annotations

import argparse
import itertools
import json
import pathlib
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

TASKS = json.loads((ROOT / 'study' / 'tasks.json').read_text())


def grid_values(step):
    n = int(round(1.0 / step))
    return [round(i * step, 4) for i in range(n + 1)]


def config_of(values: dict) -> dict:
    return {**TASKS['locked'], **values}


def _train_one(job):
    import torch
    torch.set_num_threads(1)
    import configs
    import policy_cache
    from pipeline import run
    prog_key, cfg = job
    c = run(TASKS['programs'][prog_key], validate=False)
    pr = {**c['priorities'], **cfg}
    eff = configs.from_priorities(pr)
    res = policy_cache.get_or_train(c['ir'], pr, eff, TASKS['trialLevel'], TASKS['seed'])
    return prog_key, cfg, res['cached'], res['metrics']


def metrics_for(prog_key, cfg):
    import configs
    import policy_cache
    from pipeline import run
    c = run(TASKS['programs'][prog_key], validate=False)
    pr = {**c['priorities'], **cfg}
    hit = policy_cache.lookup(c['ir'], configs.from_priorities(pr), TASKS['trialLevel'], TASKS['seed'])
    return hit['metrics'] if hit else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--jobs', type=int, default=1)
    ap.add_argument('--check-only', action='store_true')
    ap.add_argument('--programs', nargs='+', default=list(TASKS['programs']))
    args = ap.parse_args()

    vals = grid_values(TASKS['editable']['step'])
    keys = TASKS['editable']['kobe']
    grid = [dict(zip(keys, combo)) for combo in itertools.product(vals, repeat=len(keys))]
    jobs = [(p, config_of(g)) for p in args.programs for g in grid]

    if not args.check_only:
        todo = [j for j in jobs if metrics_for(*j) is None]
        print(f'{len(jobs)} configurations, {len(todo)} to train', flush=True)
        with ProcessPoolExecutor(max_workers=args.jobs) as ex:
            futs = [ex.submit(_train_one, j) for j in todo]
            for i, f in enumerate(as_completed(futs), 1):
                p, cfg, cached, m = f.result()
                print(f'[{i}/{len(todo)}] {p} {cfg} speed {m["meanSpeedCmS"]} near {m["nearSpeedCmS"]} '
                      f'collisions {m["collisions"]}', flush=True)

    report = {'monotonicity': {}, 'items': []}
    checks = [('safety', 'nearSpeedCmS', -1), ('safety', 'collisions', -1), ('efficiency', 'meanSpeedCmS', +1)]
    for p in args.programs:
        m = {json.dumps(g, sort_keys=True): metrics_for(p, config_of(g)) for g in grid}
        for knob, metric, sign in checks:
            good = total = 0
            for g in grid:
                if g[knob] + TASKS['editable']['step'] > 1.0 + 1e-9:
                    continue
                up = {**g, knob: round(g[knob] + TASKS['editable']['step'], 4)}
                a, b = m[json.dumps(g, sort_keys=True)], m[json.dumps(up, sort_keys=True)]
                if a is None or b is None:
                    continue
                total += 1
                good += (b[metric] - a[metric]) * sign > 0
            report['monotonicity'][f'{p}: {knob} -> {metric}'] = f'{good}/{total}' if total else 'not cached'

    for set_key in ('A', 'B'):
        for t in TASKS['blockTasks']:
            if t['type'] != 'predict':
                continue
            ma, mb = metrics_for(set_key, config_of(t['a'])), metrics_for(set_key, config_of(t['b']))
            if ma is None or mb is None:
                report['items'].append({'set': set_key, 'item': t['id'], 'status': 'not cached'})
                continue
            sign = 1 if t['better'] == 'higher' else -1
            actual = 'a' if (ma[t['metric']] - mb[t['metric']]) * sign > 0 else 'b'
            # the answer the wording implies: the robot whose settings point that way
            implied = _implied(t)
            report['items'].append({'set': set_key, 'item': t['id'], 'actual': actual, 'implied': implied,
                                    'a': ma[t['metric']], 'b': mb[t['metric']],
                                    'status': 'ok' if actual == implied else 'MISMATCH: replace or reword'})
    print(json.dumps(report, indent=1))
    (ROOT / 'study' / 'pretrain_report.json').write_text(json.dumps(report, indent=1))


def _implied(t):
    a, b = t['a'], t['b']
    m = t['metric']
    if m in ('nearSpeedCmS', 'collisions'):
        # more safety -> slower near obstacles and fewer collisions
        more_safe = 'a' if a['safety'] > b['safety'] else 'b'
        wants_more_safe = (t['better'] == 'lower')
        return more_safe if wants_more_safe else ('b' if more_safe == 'a' else 'a')
    if m == 'meanSpeedCmS':
        faster = 'a' if a['efficiency'] - a['safety'] > b['efficiency'] - b['safety'] else 'b'
        return faster if t['better'] == 'higher' else ('b' if faster == 'a' else 'a')
    return None


if __name__ == '__main__':
    main()
