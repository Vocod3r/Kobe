#!/usr/bin/env python3
"""stdin/stdout JSON bridge: train a Kobe policy for the Electron IDE."""
from __future__ import annotations

import json
import logging
import os
import sys
import tempfile
import traceback

sys.path.insert(0, str(__import__('pathlib').Path(__file__).resolve().parents[1]))

from backend import train_policy

# PyTorch logs to stderr so stdout stays clean JSON lines.
logging.basicConfig(stream=sys.stderr, level=logging.WARNING)


def emit(obj: dict) -> None:
    sys.stdout.write(json.dumps(obj) + '\n')
    sys.stdout.flush()


def main() -> int:
    try:
        raw = sys.stdin.read()
        req = json.loads(raw) if raw.strip() else {}
        ir = req['ir']
        priorities = req['priorities']
        algorithm = req.get('algorithm', 'SAC')
        trial_level = req.get('trialLevel', 2)
        seed = req.get('seed')

        def on_progress(msg: dict) -> None:
            emit(msg)

        # The simulator window cancels training by creating this file; the
        # trainer polls for it and evaluates whatever it has learned so far.
        stop_file = req.get('stopFile')

        def should_stop() -> bool:
            return bool(stop_file) and os.path.exists(stop_file)

        world = req.get('world', 'arena')
        save_path = None
        if world in ('arena', 'course'):
            policy_dir = os.path.join(tempfile.gettempdir(), 'kobe-policies')
            os.makedirs(policy_dir, exist_ok=True)
            fd, save_path = tempfile.mkstemp(suffix='.pt', dir=policy_dir)
            os.close(fd)

        result = train_policy(
            ir=ir,
            priorities=priorities,
            algorithm=algorithm,
            trial_level=trial_level,
            progress_callback=on_progress,
            seed=seed,
            world=world,
            save_path=save_path,
            replay_seed=req.get('worldSeed'),
            should_stop=should_stop,
            effective=req.get('effective'),
        )
        emit({'type': 'done', **result})
        return 0
    except Exception as exc:
        emit({'type': 'error', 'error': str(exc), 'traceback': traceback.format_exc()})
        return 1


if __name__ == '__main__':
    raise SystemExit(main())
