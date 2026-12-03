"""E152: settle map. Where does the motion that is still present at 48 s live (neurons, muscles or joints)?

E148-E151: the H1.2 rest window (48-58 s) holds about 2.6e-4 rad on the E146 best configuration (criterion 1e-4) and no coordinate of the joint-fit vector near it moves that by
more than about 4%. Two deterministic 90 s runs of that configuration, nominal (stop cue 40-42 s) and no-cue, save all 302 neuron voltages, the 11 joint angles and the 95 muscle
activations at 0.05 s. The audit measures, per neuron, muscle and joint, the last time after 40 s at which the signal still differs from its late value (mean of 56-58 s) by more than a
threshold (1% of its own pre-cue 30-40 s peak-to-peak, with floors: 0.01 mV, 1e-4 rad for joints), lists what is still moving at 48 s, and compares the cue run with the no-cue run
(identical before 40 s). Fixed model, nothing trained, diagnostic only. Sub-commands: run, task, report, reaudit.
"""
import argparse
import json
from pathlib import Path
import sys

import numpy as np

from scripts import behavior_scoreboard as sb
from scripts import evoked_drive as ed
from scripts import gait_hops as gp
from scripts import replay_gait_restart as rr
from scripts import stop_fit as sf

MODULE = 'scripts.settle_map'
CUE_ON = 40.
LATE = (56., 58.)
PRE = (30., 40.)
WINDOW = (48., 58.)
JOINT_FLOOR, NEURON_FLOOR = 1e-4, .01


def settle_times(t, x, floor, relative=.01, start=CUE_ON, late=LATE, pre=PRE):
    """Seconds after `start` until each column of x stays within max(relative*pre-peak-to-peak, floor) of its late mean; 0 if it never leaves."""
    t, x = np.asarray(t, float), np.asarray(x, float)
    ref = x[(t >= late[0]) & (t < late[1])].mean(axis=0)
    amp = np.ptp(x[(t >= pre[0]) & (t < pre[1])], axis=0)
    eps = np.maximum(relative*amp, floor)
    span = (t >= start) & (t < late[1])
    dev = np.abs(x[span] - ref) > eps
    out = np.zeros(x.shape[1])
    ts = t[span]
    for k in range(x.shape[1]):
        idx = np.flatnonzero(dev[:, k])
        out[k] = ts[idx[-1]] - start if idx.size else 0.
    return out


def top(values, names, count=10):
    order = np.argsort(-np.asarray(values), kind='stable')[:count]
    return [dict(name=names[i], value=float(values[i])) for i in order]


def settle_map(t, v, q, muscle, ids, nocue_v=None):
    """Settling times and residual motion in the rest window for neurons, joints and muscles (arrays [T, K])."""
    t = np.asarray(t, float)
    window = (t >= WINDOW[0]) & (t < WINDOW[1])
    neuron_time = settle_times(t, v, NEURON_FLOOR)
    joint_time = settle_times(t, q, JOINT_FLOOR, relative=0.)
    out = dict(
        neurons=dict(count=len(ids), still_moving_at_48s=int((neuron_time > WINDOW[0] - CUE_ON).sum()), settle_time_median_s=float(np.median(neuron_time)), settle_time_max_s=float(neuron_time.max()),
                     slowest=top(neuron_time, ids, 15), largest_residual_mV=top(np.ptp(np.asarray(v)[window], axis=0), ids, 15)),
        joints=dict(settle_time_s=joint_time.tolist(), residual_rad=np.ptp(np.asarray(q)[window], axis=0).tolist(), max_residual_rad=float(np.ptp(np.asarray(q)[window], axis=0).max())))
    if muscle is not None:
        names = [f'muscle{i}' for i in range(muscle.shape[1])]
        mt = settle_times(t, muscle, 0., relative=.01)
        out['muscles'] = dict(count=muscle.shape[1], settle_time_max_s=float(mt.max()), settle_time_median_s=float(np.median(mt)), slowest=top(mt, names, 10),
                              largest_residual=top(np.ptp(np.asarray(muscle)[window], axis=0), names, 10))
    if nocue_v is not None:
        before = t < CUE_ON
        out['pre_cue_identical'] = bool(np.max(np.abs(np.asarray(v)[before] - np.asarray(nocue_v)[before])) <= 1e-9)
        k = int(np.argmin(np.abs(t - WINDOW[0])))
        out['cue_effect_at_48s_mV'] = top(np.abs(np.asarray(v)[k] - np.asarray(nocue_v)[k]), ids, 10)
    return out


def settle_rows(routes, n_neurons):
    probe = dict(targets=[n for n, _ in ed.SITES], polarity=dict(ed.SITES), nodes=list(range(n_neurons)), step_s=ed.STEP_S, route_target='all', levels=[], joints=True)
    rows = []
    for protocol in ('nominal', 'no-cue'):
        row = gp.make_row('E152', protocol, sf.BASE, routes)
        row.update(kind='settle-map', drive_probe=probe)
        rows.append(row)
    return rows


def audit(root, check=True):
    root = Path(root)
    if check:
        (check if callable(check) else rr.verify)(root)
    tasks = [ed.read(p) for p in sorted((root/'tasks').glob('*.json'))]
    records, problems, hashes = {}, [], {}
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
        records[r['protocol']] = r
    ids = ed.read(root/'neurons.json') if (root/'neurons.json').exists() else []
    result = dict(experiment='E152', audit_complete=True, integrity_passed=not problems, problems=problems, execution_complete=len(records) == len(tasks), tasks=len(tasks), result_sha256=hashes,
                  trained_parameters=False, behavior_qualified=False, metrics={p: dict(rest_range_rad=r['metrics']['off'][0]['maximum_raw_joint_range_rad'],
                                                                                           settle_latency_s=r['metrics']['transition_latencies'][0]['settled_stop_latency_s']) for p, r in records.items()},
                  unavailable=['Raw simulation state beyond the 0.05 s reductions', 'One configuration, one seed', 'No restart, H1.2 or biological claim'])
    if 'nominal' in records:
        loaded = {}
        for protocol, r in records.items():
            info = r.get('drive') or {}
            path = Path(info.get('path', ''))
            if not path.exists() or sb.digest(path) != info.get('sha256'):
                problems.append('Drive file missing or changed for '+r['id'])
                continue
            with np.load(path) as z:
                loaded[protocol] = {k: z[k] for k in z.files}
        result['integrity_passed'] = not problems
        if 'nominal' in loaded:
            d = loaded['nominal']
            result['map'] = settle_map(d['t'], d['v_nodes'], d['q'], d.get('muscle'), ids or [f'n{i}' for i in range(d['v_nodes'].shape[1])],
                                       loaded['no-cue']['v_nodes'] if 'no-cue' in loaded else None)
    return result


def markdown(result):
    lines = ['# E152 digest', '', f"tasks {result['tasks']}, execution complete {result['execution_complete']}, integrity {result['integrity_passed']}, problems {len(result['problems'])}: {result['problems'][:3]}", '',
             f"H1.2 metrics: {result['metrics']}", '']
    m = result.get('map')
    if not m:
        return '\n'.join(lines) + '\n'
    n, j = m['neurons'], m['joints']
    lines += ['## Joints', '', f"max residual in 48-58 s {j['max_residual_rad']:.2e} rad; settle times after 40 s {[round(x, 2) for x in j['settle_time_s']]}; residual per joint {['%.1e' % x for x in j['residual_rad']]}", '',
              '## Neurons', '', f"{n['still_moving_at_48s']} of {n['count']} still above their threshold at 48 s; settle time median {n['settle_time_median_s']:.2f} s, max {n['settle_time_max_s']:.2f} s",
              'slowest: ' + ', '.join(f"{x['name']} {x['value']:.1f}s" for x in n['slowest']),
              'largest 48-58 s residual (mV): ' + ', '.join(f"{x['name']} {x['value']:.3f}" for x in n['largest_residual_mV'])]
    if 'muscles' in m:
        mu = m['muscles']
        lines += ['', '## Muscles', '', f"settle time median {mu['settle_time_median_s']:.2f} s, max {mu['settle_time_max_s']:.2f} s", 'slowest: ' + ', '.join(f"{x['name']} {x['value']:.1f}s" for x in mu['slowest']),
                  'largest residual: ' + ', '.join(f"{x['name']} {x['value']:.2e}" for x in mu['largest_residual'])]
    if 'cue_effect_at_48s_mV' in m:
        lines += ['', '## Cue run minus no-cue at 48 s', '', f"pre-cue identical {m['pre_cue_identical']}; largest differences (mV): " + ', '.join(f"{x['name']} {x['value']:.3f}" for x in m['cue_effect_at_48s_mV'])]
    return '\n'.join(lines) + '\n'


def run(args):
    def build_and_record(template, routes, ids):
        sb.write_json(Path(args.output_dir).resolve()/'neurons.json', list(ids))
        return settle_rows(routes, len(ids))
    return ed.run(args, MODULE, build_and_record, audit, markdown, 'E152-settle-map')


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('command', choices=['run', 'task', 'report', 'reaudit'])
    p.add_argument('--output-dir', '--run-dir', dest='output_dir', type=Path, required=True)
    p.add_argument('--source', type=Path, default=ed.SOURCE)
    p.add_argument('--workers', type=int, default=2)
    p.add_argument('--task-id')
    a = p.parse_args()
    if a.command == 'task':
        rr.verify(a.output_dir)
        a.run_dir = a.output_dir
        return gp.run_one(a)
    if a.command == 'reaudit':
        return ed.reaudit(a.output_dir, audit, markdown, ('scripts/settle_map.py', 'scripts/evoked_drive.py'))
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
