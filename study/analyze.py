"""Turn participant logs (study/data/*.jsonl) into analysis tables.

    python study/analyze.py                     # writes study/results/*.csv
    python study/analyze.py --raters r1.csv r2.csv   # also inter-rater agreement

Outputs (study/results/):
  tasks.csv         one row per participant x interface x configure task:
                    success, time, runs, setting changes, Inspector shown
  predictions.csv   one row per prediction: correct, confidence, decision time,
                    transfer item or not, whether the preceding debug task showed
                    the Inspector (for the understanding-vs-access test)
  participants.csv  one row per participant x interface: SUS, the four custom
                    items, prediction accuracy (main and transfer), pre-test score
  explanations_for_rating.csv
                    every explanation with interface, condition and participant
                    removed and rows shuffled with a fixed seed, plus a blank
                    column per rubric dimension. Give a copy to each rater.
  explanations_key.csv
                    maps rating ids back to participant, interface and Inspector
                    condition. Keep it away from the raters until rating is done.

Rubric (study/STUDY.md): four dimensions scored 0-2. With --raters, prints
quadratic-weighted Cohen's kappa per dimension for two raters' filled-in copies.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import pathlib
import random
from collections import defaultdict

ROOT = pathlib.Path(__file__).resolve().parents[1]
DATA = pathlib.Path(os.environ.get('KOBE_STUDY_DATA', ROOT / 'study' / 'data'))
OUT = pathlib.Path(os.environ.get('KOBE_STUDY_RESULTS', ROOT / 'study' / 'results'))
RUBRIC = ['priority', 'direction', 'mechanism', 'misconception']


def load(path: pathlib.Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def write(name, rows, fields):
    OUT.mkdir(parents=True, exist_ok=True)
    with open(OUT / name, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction='ignore')
        w.writeheader()
        w.writerows(rows)
    print(f'wrote {OUT / name} ({len(rows)} rows)')


def analyse(files):
    tasks, preds, parts, expl = [], [], [], []
    for f in files:
        ev = load(f)
        start = next((e for e in ev if e['type'] == 'session_start'), {})
        pre = next((e for e in ev if e['type'] == 'pretest'), {})
        pid = start.get('participant', f.stem)
        cb = start.get('counterbalance', {})
        inspector_task = {}                    # (block) -> {task_id: inspector shown}
        last_debug = {}                        # block -> inspector shown on the debug task just before
        per_iface = defaultdict(lambda: {'pred': [], 'transfer': []})
        for e in ev:
            b = e.get('block')
            if e['type'] == 'task_start':
                inspector_task.setdefault(b, {})[e['task']] = e.get('inspector')
            elif e['type'] == 'submit':
                shown = inspector_task.get(b, {}).get(e['task'])
                if e['task'] in ('fault_a', 'fault_b'):
                    last_debug[b] = shown
                tasks.append({'participant': pid, 'block': b, 'iface': e['iface'], 'set': e['set'],
                              'task': e['task'], 'success': e.get('success'), 'timeS': round(e['timeMs'] / 1000, 1),
                              'runs': e['runs'], 'changes': e['changes'], 'inspector': shown,
                              'final': json.dumps(e['config'])})
            elif e['type'] == 'prediction':
                row = {'participant': pid, 'block': b, 'iface': e['iface'], 'set': e['set'], 'task': e['task'],
                       'transfer': e.get('transfer', False), 'correct': e['correct'],
                       'confidence': e['confidence'], 'decisionS': round(e['decisionMs'] / 1000, 1),
                       'afterInspector': last_debug.get(b) if e.get('transfer') else None,
                       'metric': e['metric'], 'valueA': e['valueA'], 'valueB': e['valueB']}
                preds.append(row)
                per_iface[e['iface']]['transfer' if row['transfer'] else 'pred'].append(e['correct'])
            elif e['type'] == 'questionnaire':
                a = e['answers']
                per_iface[e['iface']].update({'sus': e['sus'], **{k: v for k, v in a.items() if k.startswith('c')},
                                              'block': b, 'set': e['set']})
            elif e['type'] == 'explanation':
                expl.append({'participant': pid, 'iface': e['iface'], 'block': b, 'set': e['set'],
                             'inspector': e.get('inspector'), 'text': e['text']})
        for iface, d in per_iface.items():
            parts.append({'participant': pid, 'iface': iface, 'block': d.get('block'), 'set': d.get('set'),
                          'kobeFirst': cb.get('kobeFirst'), 'inspectorOnFault': cb.get('inspectorOnFault'),
                          'pretest': pre.get('score'), 'sus': d.get('sus'),
                          **{f'c{i}': d.get(f'c{i}') for i in range(1, 5)},
                          'predAcc': round(sum(d['pred']) / len(d['pred']), 3) if d['pred'] else None,
                          'transferAcc': round(sum(d['transfer']) / len(d['transfer']), 3) if d['transfer'] else None})

    write('tasks.csv', tasks, ['participant', 'block', 'iface', 'set', 'task', 'success', 'timeS', 'runs',
                               'changes', 'inspector', 'final'])
    write('predictions.csv', preds, ['participant', 'block', 'iface', 'set', 'task', 'transfer', 'correct',
                                     'confidence', 'decisionS', 'afterInspector', 'metric', 'valueA', 'valueB'])
    write('participants.csv', parts, ['participant', 'iface', 'block', 'set', 'kobeFirst', 'inspectorOnFault',
                                      'pretest', 'sus', 'c1', 'c2', 'c3', 'c4', 'predAcc', 'transferAcc'])
    rng = random.Random(2027)
    rng.shuffle(expl)
    blind, key = [], []
    for i, e in enumerate(expl, 1):
        rid = f'E{i:03d}'
        blind.append({'id': rid, 'text': e['text'], **{d: '' for d in RUBRIC}, 'notes': ''})
        key.append({'id': rid, **{k: e[k] for k in ('participant', 'iface', 'block', 'set', 'inspector')}})
    write('explanations_for_rating.csv', blind, ['id', 'text', *RUBRIC, 'notes'])
    write('explanations_key.csv', key, ['id', 'participant', 'iface', 'block', 'set', 'inspector'])


def weighted_kappa(a, b, k=3):
    """Quadratic-weighted Cohen's kappa for two raters' scores in 0..k-1."""
    n = len(a)
    if n == 0:
        return None
    obs = [[0] * k for _ in range(k)]
    for x, y in zip(a, b):
        obs[x][y] += 1
    ra = [sum(obs[i]) for i in range(k)]
    rb = [sum(obs[i][j] for i in range(k)) for j in range(k)]
    w = [[(i - j) ** 2 / (k - 1) ** 2 for j in range(k)] for i in range(k)]
    num = sum(w[i][j] * obs[i][j] for i in range(k) for j in range(k))
    den = sum(w[i][j] * ra[i] * rb[j] / n for i in range(k) for j in range(k))
    return 1.0 if den == 0 else round(1 - num / den, 3)


def agreement(f1, f2):
    r1 = {r['id']: r for r in csv.DictReader(open(f1))}
    r2 = {r['id']: r for r in csv.DictReader(open(f2))}
    ids = sorted(set(r1) & set(r2))
    print(f'{len(ids)} explanations rated by both raters')
    for d in RUBRIC:
        pairs = [(int(r1[i][d]), int(r2[i][d])) for i in ids if r1[i][d] != '' and r2[i][d] != '']
        kappa = weighted_kappa([p[0] for p in pairs], [p[1] for p in pairs])
        print(f'  {d:<14} weighted kappa = {kappa}  (n = {len(pairs)})')


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--raters', nargs=2, metavar=('RATER1_CSV', 'RATER2_CSV'))
    args = ap.parse_args()
    files = sorted(DATA.glob('*.jsonl'))
    if files:
        analyse(files)
    else:
        print(f'no participant logs in {DATA}')
    if args.raters:
        agreement(*args.raters)
