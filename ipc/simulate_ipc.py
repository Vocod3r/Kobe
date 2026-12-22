#!/usr/bin/env python3
"""stdin/stdout JSON bridge: run a compiled program once in the arena for the simulator window.

Request:  {ir, priorities, algorithm?, worldSeed, policyPath?, effective?, course?}
          course=true uses the obstacle-course layout with a finish zone.
          Without policyPath the program runs as written (no learning).
Response: one JSON object, the recorded rollout (see simulate.run_episode),
          or {"error": ...}.
"""
from __future__ import annotations

import json
import sys
import traceback

sys.path.insert(0, str(__import__('pathlib').Path(__file__).resolve().parents[1]))

from simulate import load_actor, run_episode  # noqa: E402


def main() -> int:
    try:
        raw = sys.stdin.read()
        req = json.loads(raw) if raw.strip() else {}
        actor = load_actor(req['policyPath']) if req.get('policyPath') else None
        eff = req.get('effective')
        rollout = run_episode(req['ir'], req['priorities'], int(req.get('worldSeed', 2027)),
                              actor, req.get('algorithm', 'SAC'),
                              weights=eff['weights'] if eff else None,
                              course=bool(req.get('course')))
        sys.stdout.write(json.dumps(rollout))
        sys.stdout.flush()
        return 0
    except Exception as exc:  # noqa: BLE001
        sys.stdout.write(json.dumps({'error': str(exc), 'traceback': traceback.format_exc()}))
        sys.stdout.flush()
        return 1


if __name__ == '__main__':
    raise SystemExit(main())
