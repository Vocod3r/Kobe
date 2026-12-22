#!/usr/bin/env python3
"""stdin/stdout JSON bridge: Inspector explanation for {ir, priorities} or {program, config}.

The simulator window calls this when the priority values change there
without recompiling the program.
"""
from __future__ import annotations

import json
import sys
import traceback

sys.path.insert(0, str(__import__('pathlib').Path(__file__).resolve().parents[1]))

from explain import explain  # noqa: E402


def main() -> int:
    try:
        req = json.loads(sys.stdin.read() or '{}')
        if 'program' in req:                      # study mode sends source text + a config
            from pipeline import run
            c = run(req['program'], validate=False)
            ir, pr = c['ir'], {**c['priorities'], **req.get('config', {})}
        else:
            ir, pr = req['ir'], req['priorities']
        sys.stdout.write(json.dumps(explain(ir, pr)))
        return 0
    except Exception as exc:  # noqa: BLE001
        sys.stdout.write(json.dumps({'error': str(exc), 'traceback': traceback.format_exc()}))
        return 1


if __name__ == '__main__':
    raise SystemExit(main())
