#!/usr/bin/env python3
"""stdin/stdout JSON bridge for study mode: show the robot for one configuration.

Request:  {program: source text, config: {safety, efficiency, ...} (priority terms),
           worldSeed, trialLevel, seed, stopFile?}
Output:   JSON lines: {"type": "progress", ...} while training on a cache miss,
          then {"type": "done", key, cached, metrics (20 evaluation arenas),
                rollout (recorded on worldSeed)} or {"type": "error", ...}.
Configurations are always given in priority terms; the baseline interface
translates its controls before calling (configs.from_baseline gives the same
effective config).
"""
from __future__ import annotations

import json
import os
import sys
import traceback

sys.path.insert(0, str(__import__('pathlib').Path(__file__).resolve().parents[1]))

import configs  # noqa: E402
import policy_cache  # noqa: E402
from pipeline import run as compile_program  # noqa: E402
from simulate import load_actor, run_episode  # noqa: E402


def emit(obj):
    sys.stdout.write(json.dumps(obj) + '\n')
    sys.stdout.flush()


def main() -> int:
    try:
        req = json.loads(sys.stdin.read() or '{}')
        compiled = compile_program(req['program'], validate=False)
        if compiled.get('blocked'):
            raise ValueError('Study program does not compile: '
                             + '; '.join(d['message'] for d in compiled['diagnostics']))
        ir = compiled['ir']
        pr = {**compiled['priorities'], **req['config']}
        eff = configs.from_priorities(pr)
        stop_file = req.get('stopFile')
        entry = policy_cache.get_or_train(
            ir, pr, eff, int(req.get('trialLevel', 2)), int(req.get('seed', policy_cache.STUDY_SEED)),
            progress_callback=emit,
            should_stop=(lambda: bool(stop_file) and os.path.exists(stop_file)))
        if not entry.get('policyPath'):
            emit({'type': 'error', 'error': 'Training was stopped before it finished.'})
            return 1
        rollout = run_episode(ir, pr, int(req.get('worldSeed', 2027)), load_actor(entry['policyPath']),
                              eff['algorithm'], weights=eff['weights'])
        emit({'type': 'done', 'key': entry['key'], 'cached': entry['cached'],
              'metrics': entry['metrics'], 'rollout': rollout, 'effective': eff})
        return 0
    except Exception as exc:  # noqa: BLE001
        emit({'type': 'error', 'error': str(exc), 'traceback': traceback.format_exc()})
        return 1


if __name__ == '__main__':
    raise SystemExit(main())
