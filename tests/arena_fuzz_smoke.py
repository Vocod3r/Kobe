"""Run every program in the Gate 2 fuzz corpus through the arena with random actions.

Checks that the arena can execute any program the compiler accepts: no crash,
observations stay finite and in bounds, and every episode ends (by program halt
or the 30 s time limit).

Usage: python tests/arena_fuzz_smoke.py [--n 200] [--seed 42]
"""
import argparse
import pathlib
import sys

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from arena_env import ArenaEnv  # noqa: E402
from compiler import compile as kcompile  # noqa: E402
from parser import parse  # noqa: E402
from priorities import extract_priorities  # noqa: E402
from tests.fuzz.program_generator import generate_corpus  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--n', type=int, default=200)
    ap.add_argument('--seed', type=int, default=42)
    args = ap.parse_args()
    rng = np.random.default_rng(0)
    failures, halted, truncated = [], 0, 0
    for i, (src, _meta) in enumerate(generate_corpus(args.n, args.seed)):
        try:
            ast = parse(src)
            ir = kcompile(ast, extract_priorities(ast))
            env = ArenaEnv(ir, extract_priorities(ast))
            obs, _ = env.reset(seed=i)
            for _ in range(400):
                obs, rew, term, trunc, _ = env.step(rng.uniform(0, 1, 2))
                assert env.observation_space.contains(obs), 'obs out of bounds'
                assert np.isfinite(rew), 'non-finite reward'
                if term or trunc:
                    halted += term
                    truncated += trunc
                    break
            else:
                raise AssertionError('episode did not end within 400 steps')
        except Exception as exc:  # noqa: BLE001
            failures.append((i, repr(exc)))
    print(f'{args.n} programs: {halted} halted, {truncated} hit the time limit, {len(failures)} failures')
    for i, e in failures[:10]:
        print('  program', i, e)
    return 1 if failures else 0


if __name__ == '__main__':
    raise SystemExit(main())
