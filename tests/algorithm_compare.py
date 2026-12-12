"""Algorithm-comparison harness: SAC vs. DroQ vs. TD3, all three pairwise.

Runs the exact production IPC path (ipc/train_ipc.py, as the Electron IDE
calls it) for each of SAC / DroQ / TD3 across the same seeds, on the same
program and the same neutral (0.5-everywhere) priorities, so any measured
difference between algorithms is attributable to algorithm choice alone,
not to the program or the reward weights.

Since backend.py's stochastic-actor fix, SAC and DroQ share the same
actor/entropy objective and differ only in critic dropout + UTD ratio; TD3
keeps its own deterministic-actor / twin-critic / no-entropy architecture.
The literature-motivated expectation is SAC ~ DroQ, with TD3 the outlier --
but this script reports all THREE pairs (SAC-DroQ, SAC-TD3, DroQ-TD3)
without assuming that going in. The data decides it, not the prior.

Uses the same "ORIGINAL failed-sweep" program and seed convention as
tests/sac_verify.py / tests/sac_slider_sweep.py, so results sit directly
alongside the existing slider sweeps.

Usage:
  python tests/algorithm_compare.py run --seeds 42 123 999
  python tests/algorithm_compare.py report
"""
from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from pathlib import Path

import numpy as np
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / 'tests' / 'results'
OUT_DIR = RESULTS / 'algorithm_compare'
sys.path.insert(0, str(ROOT))

from tests.sac_verify import run_training, neutral_priorities, build_sweep_ir  # noqa: E402

ALGORITHMS = ['SAC', 'DroQ', 'TD3']
SEEDS = [42, 123, 999]
METRICS = ['speed', 'safety', 'convenience']


def _run_path(algorithm, seed) -> Path:
    return OUT_DIR / ('%s_seed_%s.json' % (algorithm, seed))


def cmd_run(args) -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    ir = build_sweep_ir()  # same program as the slider sweeps
    prio = neutral_priorities()  # 0.5 everywhere -- isolate algorithm choice only

    for algorithm in args.algorithms:
        for seed in args.seeds:
            out = _run_path(algorithm, seed)
            if out.exists() and not args.force:
                print('%-5s seed=%s: cached' % (algorithm, seed))
                continue
            start = time.time()
            res = run_training(ir, prio, seed=seed, algorithm=algorithm,
                               trial_level=args.trial_level)
            res['elapsed_s'] = round(time.time() - start, 2)
            out.write_text(json.dumps(res, indent=2))
            m = res['metrics']
            extra = ''
            if res.get('final_alpha') is not None:
                extra = ' alpha=%.4f' % res['final_alpha']
            print('%-5s seed=%s: %ss speed=%8.1f safety=%6.1f comfort=%6.1f%s'
                  % (algorithm, seed, res['elapsed_s'], m['speed'], m['safety'],
                     m['convenience'], extra))


def _load_runs() -> dict:
    """Return {algorithm: [run_dict, ...]}."""
    runs = {a: [] for a in ALGORITHMS}
    for algorithm in ALGORITHMS:
        for seed in SEEDS:
            p = _run_path(algorithm, seed)
            if p.exists():
                runs[algorithm].append(json.loads(p.read_text()))
    return runs


def _cohens_d(x, y) -> float:
    x, y = np.asarray(x, float), np.asarray(y, float)
    nx, ny = len(x), len(y)
    if nx < 2 or ny < 2:
        return float('nan')
    pooled_sd = np.sqrt(((nx - 1) * np.var(x, ddof=1) + (ny - 1) * np.var(y, ddof=1))
                        / (nx + ny - 2))
    if pooled_sd == 0:
        return float('nan')
    return float((np.mean(x) - np.mean(y)) / pooled_sd)


def _welch_t(x, y):
    x, y = np.asarray(x, float), np.asarray(y, float)
    if len(x) < 2 or len(y) < 2:
        return float('nan'), float('nan')
    t, p = stats.ttest_ind(x, y, equal_var=False)
    return float(t), float(p)


def _pairwise(runs: dict, metric: str) -> dict:
    out = {}
    pairs = [('SAC', 'DroQ'), ('SAC', 'TD3'), ('DroQ', 'TD3')]
    for a, b in pairs:
        xa = [r['metrics'][metric] for r in runs[a]]
        xb = [r['metrics'][metric] for r in runs[b]]
        d = _cohens_d(xa, xb)
        t, p = _welch_t(xa, xb)
        out['%s-%s' % (a, b)] = {
            'mean_%s' % a: round(statistics.mean(xa), 3) if xa else None,
            'mean_%s' % b: round(statistics.mean(xb), 3) if xb else None,
            'cohens_d': round(d, 4) if d == d else None,
            't': round(t, 4) if t == t else None,
            'p': round(p, 4) if p == p else None,
        }
    return out


def cmd_report(args) -> None:
    runs = _load_runs()
    n_total = sum(len(v) for v in runs.values())
    expected = len(ALGORITHMS) * len(SEEDS)
    if n_total < expected:
        print('only %d/%d runs cached (%s) - run `python tests/algorithm_compare.py run` first'
              % (n_total, expected, {a: len(v) for a, v in runs.items()}))
        return

    print('=' * 96)
    print('ALGORITHM COMPARISON: SAC vs DroQ vs TD3 (all three pairwise)')
    print('same program, same priorities (0.5 everywhere), %d seeds each, %d steps/run'
          % (len(SEEDS), runs['SAC'][0].get('trainingSteps', 0)))
    print('=' * 96)
    print('%-6s %6s %10s %8s %9s' % ('alg', 'seed', 'speed', 'safety%', 'comfort%'))
    for algorithm in ALGORITHMS:
        for r in sorted(runs[algorithm], key=lambda r: r['seed']):
            m = r['metrics']
            print('%-6s %6d %10.1f %8.1f %9.1f'
                  % (algorithm, r['seed'], m['speed'], m['safety'], m['convenience']))
    print('-' * 96)

    stats_out = {}
    for metric in METRICS:
        print('metric: %s' % metric)
        print('  %-6s %10s %10s   (within-algorithm noise floor = between-seed sd)'
              % ('alg', 'mean', 'sd (n=%d)' % len(SEEDS)))
        per_alg = {}
        for algorithm in ALGORITHMS:
            vals = [r['metrics'][metric] for r in runs[algorithm]]
            mean, sd = statistics.mean(vals), statistics.pstdev(vals)
            per_alg[algorithm] = {'mean': round(mean, 3), 'sd': round(sd, 3), 'values': vals}
            print('  %-6s %10.3f %10.3f' % (algorithm, mean, sd))

        pair_stats = _pairwise(runs, metric)
        print('  pairwise (Cohen\'s d, Welch\'s t-test p — N=%d/group, low power, report honestly):'
              % len(SEEDS))
        for pair, s in pair_stats.items():
            print('    %-10s d=%+7.4f  t=%7s  p=%7s'
                  % (pair, s['cohens_d'] if s['cohens_d'] is not None else float('nan'),
                     s['t'], s['p']))

        # one-way ANOVA across all three groups
        groups = [[r['metrics'][metric] for r in runs[a]] for a in ALGORITHMS]
        try:
            f_stat, anova_p = stats.f_oneway(*groups)
            f_stat, anova_p = float(f_stat), float(anova_p)
        except Exception:
            f_stat, anova_p = float('nan'), float('nan')
        print('  one-way ANOVA across SAC/DroQ/TD3: F=%.4f  p=%.4f' % (f_stat, anova_p))
        print('-' * 96)

        stats_out[metric] = {'per_algorithm': per_alg, 'pairwise': pair_stats,
                             'anova_F': f_stat, 'anova_p': anova_p}

    out = RESULTS / 'algorithm_comparison.json'
    out.write_text(json.dumps({
        'metadata': {
            'algorithms': ALGORITHMS,
            'seeds': SEEDS,
            'priorities': neutral_priorities(),
            'steps_per_run': runs['SAC'][0].get('trainingSteps'),
            'eval_episodes': 50,
            'program': 'ORIGINAL failed-TD3-sweep multi-sensor program (loop(50)), same as sac_verify.py',
            'note': ('SAC and DroQ share backend.py\'s stochastic SACActor + autotuned '
                     'entropy since the architecture-parity fix; DroQ differs only in '
                     'critic dropout + UTD=4. TD3 keeps its own deterministic actor, twin '
                     'critics, target-policy smoothing, delayed updates, no entropy term.'),
        },
        'stats': stats_out,
    }, indent=2))
    print('saved %s' % out)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='command', required=True)

    p_run = sub.add_parser('run')
    p_run.add_argument('--algorithms', nargs='*', default=ALGORITHMS, choices=ALGORITHMS)
    p_run.add_argument('--seeds', nargs='*', type=int, default=SEEDS)
    p_run.add_argument('--trial-level', type=int, default=1)
    p_run.add_argument('--force', action='store_true')
    p_run.set_defaults(func=cmd_run)

    p_rep = sub.add_parser('report')
    p_rep.set_defaults(func=cmd_report)

    args = ap.parse_args()
    return args.func(args)


if __name__ == '__main__':
    raise SystemExit(main())