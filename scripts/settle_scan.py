"""E153: one-factor sensitivity of the rest window to the settle-limiting groups (fixed E146 best configuration, nothing trained).

E152 showed that at 48 s the stopped network still has a slow tail in ASER, RMDR and the mid/posterior B- and D-type motor neurons, with muscles 1-2 s behind and joints settling with
the muscles. E149-E151 trained none of these. Here every channel density of each neuron class (ASE, VB, DB, DD, VD, RMD, SMD) is shifted in turn by +-0.15 in log scale on the E146 best
configuration (a=1020, later-edge scales [3, 3.75], gain 320, SHK1 -0.04), one run (H1.2 nominal protocol) each, plus the unperturbed base. The audit ranks groups by the rest range
in the 48-58 s window relative to the base (and the settle latency, pre-cue gait gate and frequency), i.e. which levers move the residual and in which direction; large changes can
lose the gait or the stop, which the table shows. Diagnostic only: no training, no restart, H1.2 or biological claim. Sub-commands: run, task, report, reaudit.
"""
import argparse
import json
from pathlib import Path
import sys

import numpy as np

from scripts import behavior_scoreboard as sb
from scripts import evoked_drive as ed
from scripts import gait_hops as gp
from scripts import gait_sensitivity as gs
from scripts import replay_gait_restart as rr
from scripts import stop_fit as sf

MODULE = 'scripts.settle_scan'
CLASSES = ('ASE', 'VB', 'DB', 'DD', 'VD', 'RMD', 'SMD')
DELTA = .15


def scan_groups(masks, classes=CLASSES, delta=DELTA):
    """[dict(label, offsets)] shifting every density of one channel across one neuron class by +-delta (joint-fit channel indices)."""
    ids, chan = list(masks['ids']), np.asarray(masks['channels'], bool)
    ci = np.nonzero(chan)
    index = {(int(n), int(c)): k for k, (n, c) in enumerate(zip(*ci))}
    names = getattr(gs, 'CHANNEL_NAMES', None)
    out = []
    for cls in classes:
        members = [i for i, name in enumerate(ids) if name.startswith(cls)]
        for c in range(chan.shape[1]):
            idx = [index[(n, c)] for n in members if (n, c) in index]
            if not idx:
                continue
            channel = names[c] if names else str(c)
            for sign in (1, -1):
                out.append(dict(label=f'{cls}:{channel}{sign*delta:+.2f}', cls=cls, channel=channel, sign=sign, members=len(idx),
                                offsets=[[int(i), round(sign*delta, 4)] for i in idx]))
    return out


def scan_rows(routes, masks):
    rows = []
    for g in [dict(label='base', cls=None, channel=None, sign=0, members=0, offsets=[])] + scan_groups(masks):
        row = sf.fit_row(g['offsets'], 'nominal', routes)
        row.update(kind='settle-scan', label=g['label'], group=dict(cls=g['cls'], channel=g['channel'], sign=g['sign'], members=g['members']))
        rows.append(row)
    return rows


def audit(root, check=True):
    root = Path(root)
    if check:
        (check if callable(check) else rr.verify)(root)
    tasks = [ed.read(p) for p in sorted((root/'tasks').glob('*.json'))]
    records, problems, hashes = [], [], {}
    for task in tasks:
        p = root/'results'/(task['id']+'.json')
        if not p.exists():
            problems.append('Missing '+task['id'])
            continue
        hashes[str(p)] = sb.digest(p)
        r = ed.read(p)
        if r.get('status') != 'ok' or ed.changed_fields(task, r):
            problems.append(f"Task/result mismatch or worker error {task['id']}: status {r.get('status')}, error {r.get('error')}, changed fields {ed.changed_fields(task, r)}")
            continue
        records.append(r)
    base = next((r for r in records if r['label'] == 'base'), None)
    rows = []
    for r in records:
        m = r['metrics']
        first = m['on'][0]
        freq = [f for f in first['frequency_hz'] if f]
        rest = m['off'][0]['maximum_raw_joint_range_rad']
        rows.append(dict(label=r['label'], cls=r['group']['cls'], channel=r['group']['channel'], sign=r['group']['sign'], members=r['group']['members'], rest_range_rad=rest,
                         ratio=None if not base else rest/base['metrics']['off'][0]['maximum_raw_joint_range_rad'], settle_latency_s=m['transition_latencies'][0]['settled_stop_latency_s'],
                         pre_gait_passed=bool(first['passed']), pre_hz=float(np.median(freq)) if freq else None, stop_present=bool(rest < 5e-3)))
    gait = [x for x in rows if x['pre_gait_passed'] and x['stop_present'] and x['label'] != 'base']
    gait.sort(key=lambda x: (x['ratio'] if x['ratio'] is not None else 9e9, x['label']))
    by_class = {}
    for x in gait:
        cur = by_class.setdefault(x['cls'], x)
    return dict(experiment='E153', audit_complete=True, execution_complete=not any(p.startswith('Missing') for p in problems), integrity_passed=not problems, problems=problems, tasks=len(tasks),
                base=next((x for x in rows if x['label'] == 'base'), None), usable=len(gait), lost_gait_or_stop=len([x for x in rows if x['label'] != 'base']) - len(gait),
                best=gait[:20], worst=gait[-10:], best_by_class=by_class, rows=rows, result_sha256=hashes, trained_parameters=False, behavior_qualified=False,
                unavailable=['Single +-0.15 shifts only; interactions and larger steps untested', 'One configuration, one run per group (deterministic)', 'No restart, H1.2 or biological claim'])


def markdown(result):
    line = lambda x: (f"{x['label']}: rest {x['rest_range_rad']:.2e} (x{x['ratio']:.3f}), latency {x['settle_latency_s']}, pre {x['pre_hz']} Hz, members {x['members']}")
    lines = ['# E153 digest', '', f"tasks {result['tasks']}, execution complete {result['execution_complete']}, integrity {result['integrity_passed']}, problems {len(result['problems'])}: {result['problems'][:3]}", '']
    b = result['base']
    if b:
        lines.append(f"base: rest {b['rest_range_rad']:.3e}, latency {b['settle_latency_s']}, pre {b['pre_hz']} Hz")
    lines += [f"groups with the gait and a stop kept: {result['usable']}; lost the gait or the stop: {result['lost_gait_or_stop']}", '', '## Largest reductions of the rest range (ratio to base)', '']
    lines += [f"- {line(x)}" for x in result['best']]
    lines += ['', '## Best per class', ''] + [f"- {k}: {line(x)}" for k, x in result['best_by_class'].items()]
    lines += ['', '## Largest increases', ''] + [f"- {line(x)}" for x in result['worst']]
    return '\n'.join(lines) + '\n'


def run(args):
    root = Path(args.output_dir).resolve()

    def build(template, routes, ids):
        masks = ed.ga.prepare(root, Path('/unused-no-vault-resolution'))
        return scan_rows(routes, masks)
    return ed.run(args, MODULE, build, audit, markdown, 'E153-settle-scan')


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('command', choices=['run', 'task', 'report', 'reaudit'])
    p.add_argument('--output-dir', '--run-dir', dest='output_dir', type=Path, required=True)
    p.add_argument('--source', type=Path, default=ed.SOURCE)
    p.add_argument('--workers', type=int, default=32)
    p.add_argument('--task-id')
    a = p.parse_args()
    if a.command == 'task':
        rr.verify(a.output_dir)
        a.run_dir = a.output_dir
        return gp.run_one(a)
    if a.command == 'reaudit':
        return ed.reaudit(a.output_dir, audit, markdown, ('scripts/settle_scan.py', 'scripts/evoked_drive.py'))
    if a.command == 'report':
        versions = ed.audit_versions(a.output_dir)
        name = f'audit_v{versions[-1]}.json' if versions else 'audit.json'
        print('audit file:', name)
        if (a.output_dir/name).exists():
            print(markdown(ed.read(a.output_dir/name)))
        for name in ['receipt.json'] + [f'receipt_v{v}.json' for v in versions]:
            if (a.output_dir/name).exists():
                print(name, json.dumps(ed.read(a.output_dir/name)))
        return 0
    return run(a)


if __name__ == '__main__':
    sys.exit(main())
