"""E145: why the stop is neither deep nor specific on the verified E141 recipe (fixed model, nothing trained).

E144 showed that with the E141 stop recipe the H1.2 rest window (48-58 s) holds about 3e-4 rad (criterion 1e-4), the pre-cue gait runs at
1.976 Hz (0.004 Hz under the 1.98 Hz gate), and with only the diacetyl start cue (stop cue blocked) the gait is lost after 58 s although the
no-cue run keeps it. Per configuration, this run measures the four H1.2 protocols that isolate the stop:
  nominal        stop cue 40-42 s and start cue 58-60 s (rest depth, stop latency, pre-cue gait)
  start-blocked  stop cue only
  stop-blocked   start (diacetyl) cue only: does diacetyl alone silence the gait?
  no-cue         no cue: does the configuration keep the gait by itself?
One-factor-at-a-time variants around the recipe (route scales a and b, gain, channel knobs) plus the unmodified base (a=1, b=1, no knobs)
show which parameter creates the diacetyl-triggered collapse, the rest residual and the frequency shift. For the recipe, the stop-blocked and
no-cue runs also save per-node voltage/release along the stop route and drive at RIS/RIVR/RMDL/RMDR (cue-only difference by hop level).
Stop-specific = pre-cue gait in band, rest <= 1e-4 rad, no-cue and stop-blocked keep the gait in every active window, identical pre-cue hashes.
Diagnostic only: no fitting, no restart, H1.2 or biological claim. Sub-commands: run, task, report, reaudit.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

from scripts import behavior_scoreboard as sb
from scripts import evoked_drive as ed
from scripts import gait_hops as gp
from scripts import replay_gait_restart as rr

MODULE = 'scripts.stop_diagnostic'
PROTOCOLS = ('nominal', 'start-blocked', 'stop-blocked', 'no-cue')
REST_LIMIT = 1e-4
RECIPE = dict(a=256., b=6., gain=1000., knobs={'SHK1': -.04})
KNOB_SETS = {'none': {}, 'SHK1-.02': {'SHK1': -.02}, 'KCNL-.02,SHK1-.02': {'KCNL': -.02, 'SHK1': -.02}, 'NCA+.02,SHK1-.02': {'NCA': .02, 'SHK1': -.02}}
DIACETYL_ONSET = 58.


def variants():
    out = [('base', dict(a=1., b=1., gain=1000., knobs={})), ('recipe', RECIPE)]
    out += [(f'a{a:g}', dict(RECIPE, a=a)) for a in (1., 16., 64.)]
    out += [(f'b{b:g}', dict(RECIPE, b=b)) for b in (1., 3., 5.)]
    out += [(f'gain{g:g}', dict(RECIPE, gain=g)) for g in (100., 300., 3000.)]
    out += [(f'knobs[{name}]', dict(RECIPE, knobs=knobs)) for name, knobs in KNOB_SETS.items()]
    return out


def stop_tasks(routes):
    rows = []
    for label, spec in variants():
        cfg = gp.mk_cfg(spec['a'], spec['b'], spec['gain'], spec['knobs'])
        for protocol in PROTOCOLS:
            row = gp.make_row('E145', protocol, cfg, routes)
            row.update(kind='stop-diag', label=label)
            if label == 'recipe' and protocol in ('stop-blocked', 'no-cue'):
                row['drive_probe'] = ed.make_probe(routes['stop'], 'stop')
            rows.append(row)
    return rows


def active_windows(metrics):
    out = []
    for i, w in enumerate(metrics['on']):
        g = ed.gait_row(metrics, i)
        out.append(dict(window=w['window'], passed=bool(w['passed']), hz=g['hz'], range_rad=w['maximum_raw_joint_range_rad'], cycle_ratio=g['cycle_ratio']))
    return out


def config_row(label, recs):
    nominal, start_blocked, blocked, no_cue = (recs[p] for p in PROTOCOLS)
    m = nominal['metrics']
    pre = ed.gait_row(m, 0)
    rest, rest_stop_only = m['off'][0]['maximum_raw_joint_range_rad'], start_blocked['metrics']['off'][0]['maximum_raw_joint_range_rad']
    no_cue_windows, blocked_windows = active_windows(no_cue['metrics']), active_windows(blocked['metrics'])
    no_cue_ok, blocked_ok = all(w['passed'] for w in no_cue_windows), all(w['passed'] for w in blocked_windows)
    same_pre = len({r.get('pre_cue_joints_sha256') for r in recs.values()}) == 1
    return dict(label=label, cfg=nominal['cfg'], pre_hz=pre['hz'], pre_headroom_hz=pre['hz_headroom_to_gate'], pre_cycle_ratio=pre['cycle_ratio'], pre_passed=pre['passed'],
                rest_range_rad=rest, rest_range_stop_only_rad=rest_stop_only, rest_ok=bool(rest <= REST_LIMIT),
                stop_latency_s=m['transition_latencies'][0]['settled_stop_latency_s'], nominal_windows=active_windows(m),
                no_cue_windows=no_cue_windows, no_cue_keeps_gait=no_cue_ok, stop_blocked_windows=blocked_windows, stop_blocked_keeps_gait=blocked_ok,
                diacetyl_alone_silences_gait=bool(no_cue_ok and not blocked_ok), same_pre_cue_trajectory=same_pre,
                stop_specific=bool(pre['passed'] and rest <= REST_LIMIT and no_cue_ok and blocked_ok and same_pre))


def load_drive(rec, problems):
    info = rec.get('drive') or {}
    path = Path(info.get('path', ''))
    if not path.exists() or sb.digest(path) != info.get('sha256'):
        problems.append('Drive file missing or changed for '+rec['id'])
        return None
    with np.load(path) as z:
        return {k: z[k] for k in z.files}


def route_report(records, problems):
    """Cue-only (stop-blocked minus no-cue) response at the four sites and along the stop route for the recipe."""
    pair = [r for r in records.values() if r.get('label') == 'recipe' and r['protocol'] in ('stop-blocked', 'no-cue')]
    if len(pair) != 2:
        return None
    blocked = next(r for r in pair if r['protocol'] == 'stop-blocked')
    quiet = next(r for r in pair if r['protocol'] == 'no-cue')
    a, b = load_drive(blocked, problems), load_drive(quiet, problems)
    if a is None or b is None:
        return None
    probe = blocked['drive_probe']
    return dict(onset_s=DIACETYL_ONSET, evoked=ed.evoked_pair(a, b, probe['targets'], probe['polarity'], onset=DIACETYL_ONSET),
                attenuation=ed.attenuation_by_level(a, b, probe['levels'], probe['nodes'], onset=DIACETYL_ONSET),
                attenuation_to_30s=ed.attenuation_by_level(a, b, probe['levels'], probe['nodes'], onset=DIACETYL_ONSET, window=30.))


def audit(root, check=True):
    root = Path(root)
    if check:
        (check if callable(check) else rr.verify)(root)
    tasks = ed.read(root/'tasks.json')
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
        records[task['id']] = r
    by_label = {}
    for r in records.values():
        by_label.setdefault(r['label'], {})[r['protocol']] = r
    rows = [config_row(label, recs) for label, recs in by_label.items() if set(recs) == set(PROTOCOLS)]
    route = route_report(records, problems)
    return dict(experiment='E145', audit_complete=True, execution_complete=len(records) == len(tasks), integrity_passed=not problems, problems=problems,
                tasks=len(tasks), configs=rows, stop_specific=[r['label'] for r in rows if r['stop_specific']],
                diacetyl_silences=[r['label'] for r in rows if r['diacetyl_alone_silences_gait']], recipe_route=route, result_sha256=hashes,
                parameter_changes=0, behavior_qualified=False,
                unavailable=['Raw trajectories (only the recipe stop-blocked/no-cue 0.05 s reductions are saved)', 'One-factor-at-a-time variants only; interactions untested',
                             'No sensory restart, H1.2 or biological claim'])


def markdown(result):
    lines = ['# E145 digest', '', f"tasks {result['tasks']}, execution complete {result['execution_complete']}, integrity {result['integrity_passed']}, problems {len(result['problems'])}: {result['problems'][:3]}", '']
    lines.append(f"stop-specific configurations: {result['stop_specific']}; diacetyl alone silences the gait in: {result['diacetyl_silences']}")
    lines += ['', '## Per configuration (rest = H1.2 48-58 s range, criterion 1e-4 rad; pre = 30-40 s window; keeps = every active window passes the gait gate)', '']
    for r in result['configs']:
        w = r['stop_blocked_windows']
        lines.append(f"- {r['label']}: rest {r['rest_range_rad']:.2e} (stop-only {r['rest_range_stop_only_rad']:.2e}), latency {r['stop_latency_s']}, pre {r['pre_hz']} Hz (headroom {r['pre_headroom_hz']}), "
                     f"pre gate {r['pre_passed']}; no-cue keeps {r['no_cue_keeps_gait']}; stop-blocked keeps {r['stop_blocked_keeps_gait']} "
                     f"(ranges {['%.1e' % x['range_rad'] for x in w]}, hz {[x['hz'] for x in w]}); nominal windows passed {[x['passed'] for x in r['nominal_windows']]}; "
                     f"same pre-cue {r['same_pre_cue_trajectory']}; specific {r['stop_specific']}")
    route = result.get('recipe_route')
    if route:
        lines += ['', '## Recipe: diacetyl-only response (stop-blocked minus no-cue) along the stop route', '']
        for name, windows in route['evoked'].items():
            w = windows['12s']
            lines.append(f"- {name}: dV {w['peak_dv_mV']:+.3f} mV, dose exc {w['dose_exc_nS_s']:+.2e} / inh {w['dose_inh_nS_s']:+.2e} nS s, charge chem {w['charge_chem_pC']:+.2e} pC")
        lines.append('  12 s hop levels: ' + ', '.join(f"L{x['level']} ({x['nodes']} nodes) dV {x['peak_abs_dv_mV']:.3f} mV dR {x['peak_abs_drelease']:.2e}" for x in route['attenuation']))
        lines.append('  30 s hop levels: ' + ', '.join(f"L{x['level']} dV {x['peak_abs_dv_mV']:.3f} mV dR {x['peak_abs_drelease']:.2e}" for x in route['attenuation_to_30s']))
    return '\n'.join(lines) + '\n'


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('command', choices=['run', 'task', 'report', 'reaudit'])
    p.add_argument('--output-dir', '--run-dir', dest='output_dir', type=Path, required=True)
    p.add_argument('--source', type=Path, default=ed.SOURCE)
    p.add_argument('--workers', type=int, default=12)
    p.add_argument('--task-id')
    a = p.parse_args()
    if a.command == 'task':
        rr.verify(a.output_dir)
        a.run_dir = a.output_dir
        return gp.run_one(a)
    if a.command == 'reaudit':
        return ed.reaudit(a.output_dir, audit, markdown, ('scripts/stop_diagnostic.py', 'scripts/evoked_drive.py'))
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
    return ed.run(a, MODULE, lambda template, routes, ids: stop_tasks(routes), audit, markdown, 'E145-stop-diagnostic')


if __name__ == '__main__':
    sys.exit(main())
