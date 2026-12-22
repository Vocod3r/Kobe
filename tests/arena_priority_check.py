"""Does each priority value move trained behaviour in the arena in the intended direction?

For each priority, train SAC at a low (0.1) and a high (0.9) value with the
other three held at 0.5, over several seeds, on a wander-and-avoid program,
then compare the metric that priority is meant to control:

    efficiency  -> meanSpeedCmS       (expect higher)
    safety      -> nearSpeedCmS       (expect lower: slower when close to obstacles;
                                       collisions also reported)
    comfort     -> jerk               (expect lower)
    curiosity   -> cellsVisited       (expect higher)

Usage:
    python tests/arena_priority_check.py --priority safety --seeds 1 2 3 --trial-level 2
Results are written to tests/results/arena_priority/<priority>_level<N>.json.
"""

import argparse
import json
import pathlib
import sys
import time

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import torch  # noqa: E402

from backend import train_policy  # noqa: E402
from pipeline import run  # noqa: E402

PROGRAM = """\
algorithm SAC
hardware {
    target: EV3
    motors: [A, B]
    sensors: [dist@1, touch@2]
}
loop (25) {
    observe(dist) {
        dist < 15 cm then { turn right; } else { walk forward normally; }
    }
}
"""

TARGET_METRIC = {
    'efficiency': ('meanSpeedCmS', +1),
    'safety': ('nearSpeedCmS', -1),
    'comfort': ('jerk', -1),
    'curiosity': ('cellsVisited', +1),
}
ALSO_REPORT = ['meanSpeedCmS', 'collisions', 'nearMissFraction', 'nearSpeedCmS', 'risk',
               'jerk', 'cellsVisited']


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--priority', required=True, choices=list(TARGET_METRIC))
    ap.add_argument('--seeds', type=int, nargs='+', default=[1, 2, 3])
    ap.add_argument('--trial-level', type=int, default=2)
    ap.add_argument('--low', type=float, default=0.1)
    ap.add_argument('--high', type=float, default=0.9)
    ap.add_argument('--tag', default='', help='suffix for the results file, e.g. to run seeds in parallel')
    args = ap.parse_args()
    torch.set_num_threads(1)   # small networks: extra threads only add contention

    compiled = run(PROGRAM, validate=False)
    assert not compiled.get('blocked'), compiled.get('diagnostics')
    ir = compiled['ir']

    rows = []
    for seed in args.seeds:
        for level in (args.low, args.high):
            pr = {k: 0.5 for k in TARGET_METRIC}
            pr[args.priority] = level
            t = time.time()
            res = train_policy(ir, pr, 'SAC', trial_level=args.trial_level, seed=seed, world='arena')
            m = res['metrics']
            rows.append({'seed': seed, 'value': level, **{k: m[k] for k in ALSO_REPORT},
                         'seconds': round(time.time() - t, 1)})
            print(json.dumps(rows[-1]), flush=True)

    metric, sign = TARGET_METRIC[args.priority]
    per_seed = []
    for seed in args.seeds:
        lo = next(r[metric] for r in rows if r['seed'] == seed and r['value'] == args.low)
        hi = next(r[metric] for r in rows if r['seed'] == seed and r['value'] == args.high)
        per_seed.append({'seed': seed, 'low': lo, 'high': hi, 'correctDirection': (hi - lo) * sign > 0})
    summary = {
        'priority': args.priority, 'metric': metric,
        'expected': 'higher' if sign > 0 else 'lower',
        'seedsCorrect': sum(p['correctDirection'] for p in per_seed),
        'seeds': len(per_seed), 'perSeed': per_seed,
        'trialLevel': args.trial_level, 'program': PROGRAM, 'runs': rows,
    }
    out = ROOT / 'tests' / 'results' / 'arena_priority'
    out.mkdir(parents=True, exist_ok=True)
    (out / f'{args.priority}_level{args.trial_level}{args.tag}.json').write_text(json.dumps(summary, indent=2))
    print(json.dumps({k: summary[k] for k in ('priority', 'metric', 'expected', 'seedsCorrect', 'seeds')}))


if __name__ == '__main__':
    main()
