"""E144: imposed-dose map and sensory-evoked drive on the verified E141/E142 stopped network (fixed model, nothing trained).

Question (E143 follow-up): the 8 h paired search found no sensory restart although E142 restarted the gait with imposed 1 nS x 4 s
conductance on RMDL/RIS/RIVR (excitatory) or RMDR (inhibitory). How large is the drive a diacetyl cue actually delivers to those cells,
and how large is the smallest imposed drive that restarts?
  D  dose map: on the E141 stop recipe, imposed conductance pulses (0.1/0.3/1 nS x 1/2/4/8 s, onset 36 s, 80 s runs) at the four verified
     sites; restart = pre/settled/late gait gates pass and late/pre range >= 0.8 with valid controls; threshold = smallest strength x duration.
  V  evoked drive: the real 90 s H1.2 protocol on the same stop recipe with a diacetyl start route (target x hop-1 scale a x later scale b)
     and the same weights with the start cue blocked; the worker saves per-target synaptic conductance/current and per-route-node
     voltage/release on a 0.05 s grid; the audit differences cue minus blocked (exact paired control) and reports evoked dose (nS s) against
     the D threshold, plus the peak response by hop level.
  E  baseline entanglement: the stop recipe with no cue and with the stop cue blocked, against the E134 base gait.
Evoked/threshold comparisons are first-order: evoked charge is spread over seconds while imposed pulses are square, and the dose map covers
one stop recipe. No sensory restart, H1.2 or biological claim.
Sub-commands: run, task, report.
"""
import argparse
from copy import deepcopy
import fcntl
import json
from pathlib import Path
import shutil
import sys
import time

import numpy as np

from scripts import behavior_scoreboard as sb
from scripts import gait_access as ga
from scripts import gait_ensemble as ge
from scripts import gait_hops as gp
from scripts import gait_sensitivity as gs
from scripts import replay_gait_restart as rr
from scripts.experiment_records import capture_run_record

REPO = sb.REPO
MODULE = 'scripts.evoked_drive'
SOURCE = rr.SOURCE
SITES = (('RIS', 'excite'), ('RIVR', 'excite'), ('RMDL', 'excite'), ('RMDR', 'inhibit'))
STRENGTHS = (.1, .3, 1.)
DURATIONS = (1., 2., 4., 8.)
ONSET = 36.
START_A = (1., 64., 256.)
START_B = (1., 8.)
START_ON = 58.                       # nominal H1.2 start cue onset (s)
EVOKED_WINDOWS = (2., 4., 8., 12.)
STEP_S = .05
EXC_MV, INH_MV = -40., -60.         # reversal classes as in the data-adherence audit
RESTART_FRACTION = .8
GATE_HZ = (1.62, 1.98)
E134_BASE = dict(hz=1.90114068441066, cycles=(0.003460094060906166, 0.040163488270761535, 0.012907699978786227))
DOSE_GATED = ['pre', 'settled', 'late']


def read(path):
    return json.loads(Path(path).read_text())


def changed_fields(task, record):
    """Task fields the saved record does not reproduce; H1.2 rows carry a duration placeholder that the worker replaces by the protocol length."""
    skip = {'duration'} if task.get('kind') in ('drive', 'entangle', 'stop-diag', 'stop-search', 'stop-fit', 'settle-map', 'settle-scan') else set()
    return sorted(k for k, v in task.items() if k not in skip and record.get(k) != v)


# ---------------------------------------------------------------- pure numpy: drive reductions

def release(voltage, threshold, slope):
    return 1. / (1. + np.exp(-(np.asarray(voltage, float) - np.asarray(threshold, float)) / np.asarray(slope, float)))


def synaptic_drive(voltage, chemical, gap, reversal, threshold, slope, targets):
    """Per target cell and time: voltage, excitatory/inhibitory chemical conductance (nS), chemical and gap current (pA, positive depolarizing).

    voltage [T, N]; chemical/gap [N, N] as [post, pre]; reversal [N, N] or [N] (per presynaptic cell); release = sigmoid((V - threshold) / slope)."""
    v = np.asarray(voltage, float)
    n = v.shape[1]
    rel = release(v, threshold, slope)
    chemical, gap = np.asarray(chemical, float), np.asarray(gap, float)
    rev = np.asarray(reversal, float)
    if rev.ndim == 1:
        rev = np.broadcast_to(rev[None, :], (n, n))
    out = {k: [] for k in ('v', 'g_exc', 'g_inh', 'i_chem', 'i_gap')}
    for r in targets:
        w, e = chemical[r], rev[r]
        out['v'].append(v[:, r])
        out['g_exc'].append(rel @ (w * (e > EXC_MV)))
        out['g_inh'].append(rel @ (w * (e < INH_MV)))
        out['i_chem'].append(rel @ (w * e) - v[:, r] * (rel @ w))
        out['i_gap'].append((v - v[:, r][:, None]) @ gap[r])
    return {k: np.stack(x, axis=1) for k, x in out.items()}


def grid_index(time_s, step_s=STEP_S):
    t = np.asarray(time_s, float)
    grid = np.arange(0., t[-1] + 1e-9, step_s)
    return np.unique(np.clip(np.searchsorted(t, grid - 1e-9), 0, len(t) - 1))


def reduce_trace(time_s, voltage, chemical, gap, reversal, threshold, slope, targets, nodes, step_s=STEP_S):
    """Decimate to a fixed grid and reduce: target drive, node voltage and node release."""
    t = np.asarray(time_s, float)
    index = grid_index(t, step_s)
    v = np.asarray(voltage, float)[index]
    out = synaptic_drive(v, chemical, gap, reversal, threshold, slope, targets)
    nodes = [int(i) for i in nodes]
    out['t'] = t[index]
    out['v_nodes'] = v[:, nodes] if nodes else np.zeros((len(index), 0))
    out['r_nodes'] = release(v[:, nodes], np.asarray(threshold, float)[nodes], np.asarray(slope, float)[nodes]) if nodes else np.zeros((len(index), 0))
    return out


def levels_of(route):
    """Route nodes by hop level: level 0 = the presynaptic (AWA) cells of hop 1, then the postsynaptic cells reached at each later hop."""
    edges = [tuple(e) for e in list(route['hop1']) + list(route['later'])]
    frontier = sorted({pre for _, pre in route['hop1']})
    seen, levels = set(frontier), [frontier]
    while True:
        nxt = sorted({post for post, pre in edges if pre in set(frontier)} - seen)
        if not nxt:
            return levels
        levels.append(nxt)
        seen.update(nxt)
        frontier = nxt


def integral(t, y, a, b):
    """Trapezoid integral of y(t) on [a, b] (clipped to the grid)."""
    t, y = np.asarray(t, float), np.asarray(y, float)
    keep = (t >= a - 1e-9) & (t <= b + 1e-9)
    if keep.sum() < 2:
        return 0.
    tt, yy = t[keep], y[keep]
    return float(np.sum(.5 * (yy[1:] + yy[:-1]) * np.diff(tt)))


def evoked_pair(cue, blocked, targets, polarity, onset=START_ON, windows=EVOKED_WINDOWS):
    """Cue minus blocked at each target: peak voltage change, mean conductances and charges (same grid required)."""
    t = np.asarray(cue['t'])
    if not np.array_equal(t, np.asarray(blocked['t'])):
        raise ValueError('Cue and blocked time grids differ')
    out = {}
    for k, name in enumerate(targets):
        row = {}
        for w in windows:
            keep = (t >= onset - 1e-9) & (t < onset + w - 1e-9)
            dv = (np.asarray(cue['v'])[:, k] - np.asarray(blocked['v'])[:, k])[keep]
            d = {q: np.asarray(cue[q])[:, k] - np.asarray(blocked[q])[:, k] for q in ('g_exc', 'g_inh', 'i_chem', 'i_gap')}
            dose = {q: integral(t, d[q], onset, onset + w) for q in ('g_exc', 'g_inh')}
            effective = 'g_inh' if polarity[name] == 'inhibit' else 'g_exc'
            row[f'{w:g}s'] = dict(
                peak_dv_mV=float(dv[np.argmax(np.abs(dv))]) if dv.size else 0.,
                mean_dg_exc_nS=float(d['g_exc'][keep].mean()) if keep.any() else 0., mean_dg_inh_nS=float(d['g_inh'][keep].mean()) if keep.any() else 0.,
                dose_exc_nS_s=dose['g_exc'], dose_inh_nS_s=dose['g_inh'], effective_dose_nS_s=dose[effective],
                charge_chem_pC=integral(t, d['i_chem'], onset, onset + w), charge_gap_pC=integral(t, d['i_gap'], onset, onset + w))
        out[name] = row
    return out


def attenuation_by_level(cue, blocked, levels, nodes, onset=START_ON, window=12.):
    """Largest cue-minus-blocked voltage and release change among the nodes of each hop level."""
    t = np.asarray(cue['t'])
    keep = (t >= onset - 1e-9) & (t < onset + window - 1e-9)
    column = {int(n): i for i, n in enumerate(nodes)}
    out = []
    for level, members in enumerate(levels):
        cols = [column[int(m)] for m in members if int(m) in column]
        if not cols:
            continue
        dv = (np.asarray(cue['v_nodes'])[:, cols] - np.asarray(blocked['v_nodes'])[:, cols])[keep]
        dr = (np.asarray(cue['r_nodes'])[:, cols] - np.asarray(blocked['r_nodes'])[:, cols])[keep]
        out.append(dict(level=level, nodes=len(cols), peak_abs_dv_mV=float(np.abs(dv).max()), peak_abs_drelease=float(np.abs(dr).max())))
    return out


def imposed_dose(strength, duration):
    return float(strength) * float(duration)


def dose_threshold(cells):
    """Smallest strength x duration (nS s) among restarting cells, and the cell; None when none restarts."""
    passing = [c for c in cells if c['restart_ok']]
    if not passing:
        return None
    best = min(passing, key=lambda c: (imposed_dose(c['strength_nS'], c['duration_s']), c['strength_nS']))
    return dict(dose_nS_s=imposed_dose(best['strength_nS'], best['duration_s']), strength_nS=best['strength_nS'], duration_s=best['duration_s'],
                min_strength_nS=min(c['strength_nS'] for c in passing), min_duration_s=min(c['duration_s'] for c in passing))


def gait_row(metrics, index=0):
    """Active-window frequency and regional cycle amplitudes of an H1.2 protocol result, relative to the E134 base."""
    first = metrics['on'][index]
    f = [x for x in first['frequency_hz'] if x is not None]
    hz = float(np.median(f)) if f else None
    return dict(window=first.get('window'), hz=hz, hz_ratio=None if hz is None else hz / E134_BASE['hz'], hz_headroom_to_gate=None if hz is None else GATE_HZ[1] - hz,
                cycles=first['amplitudes'], cycle_ratio=[a / b for a, b in zip(first['amplitudes'], E134_BASE['cycles'])], passed=bool(first['passed']),
                max_range_rad=first.get('maximum_raw_joint_range_rad'))


def evoked_summary(pairs):
    """Best 12 s evoked/threshold margin per target over all routes, and the largest responses at the target level and at intermediate hops."""
    best = {}
    for p in pairs:
        for name, windows in p['evoked'].items():
            w = windows['12s']
            if w['dose_margin'] is not None and (name not in best or w['dose_margin'] > best[name]['margin']):
                best[name] = dict(margin=w['dose_margin'], cfg_tag=p['cfg_tag'], dose_nS_s=w['effective_dose_nS_s'], threshold_nS_s=w['threshold_dose_nS_s'],
                                  scale_up_to_threshold=None if w['dose_margin'] <= 0 else 1. / w['dose_margin'])
    last = [p['attenuation'][-1] for p in pairs if p['attenuation']]
    return dict(best_margin_by_target=best, target_level_peak_dv_mV=max((x['peak_abs_dv_mV'] for x in last), default=None),
                target_level_peak_drelease=max((x['peak_abs_drelease'] for x in last), default=None),
                intermediate_peak_drelease=max((x['peak_abs_drelease'] for p in pairs for x in p['attenuation'][1:-1]), default=None))


# ---------------------------------------------------------------- tasks

def dose_tasks(template, ids):
    tasks = []
    for name, polarity in SITES:
        index = ids.index(name)
        for strength in STRENGTHS:
            for duration in DURATIONS:
                task = deepcopy(template)
                task.update(id=f'D__{polarity}_{name}__s{strength:g}_d{duration:g}', kind='dose-map', stage='E144', source_id=None,
                            pulses=[ga.pulse(index, name, polarity, strength, ONSET, ONSET + duration)], gated=list(DOSE_GATED))
                tasks.append(task)
    stop_only = deepcopy(template)
    stop_only.update(id='C__stop-only', kind='dose-map', stage='E144', source_id=None, pulses=[], gated=list(DOSE_GATED))
    no_stop = deepcopy(template)
    no_stop.update(id='C__no-stop', kind='dose-map', stage='E144', source_id=None, pulses=[], diagnostic_cue=None, gated=list(DOSE_GATED))
    return tasks + [stop_only, no_stop]


def make_probe(route, route_target):
    levels = levels_of(route) if route else []
    return dict(targets=[n for n, _ in SITES], polarity=dict(SITES), nodes=sorted({n for level in levels for n in level}), step_s=STEP_S,
                route_target=route_target, levels=levels)


def drive_tasks(stop_cfg, routes, ids):
    """Stop recipe alone, plus every start route (target x a x b), each as nominal and start-blocked; and the two entanglement controls."""
    targets = [n for n, _ in SITES]
    rows = []

    def add(cfg, route_target):
        probe = make_probe(routes.get(route_target) if route_target else None, route_target)
        for protocol in ('nominal', 'start-blocked'):
            row = gp.make_row('E144', protocol, cfg, routes)
            row.update(kind='drive', drive_probe=probe, route_target=route_target)
            rows.append(row)
    add(gp.mk_cfg(stop_cfg['a'], stop_cfg['b'], stop_cfg['gain'], stop_cfg['knobs']), None)
    for target in targets:
        if not routes.get(target):
            continue
        for a in START_A:
            for b in START_B:
                add(gp.start_cfg(gp.mk_cfg(stop_cfg['a'], stop_cfg['b'], stop_cfg['gain'], stop_cfg['knobs']), target, a, b), target)
    base = gp.mk_cfg(stop_cfg['a'], stop_cfg['b'], stop_cfg['gain'], stop_cfg['knobs'])
    for protocol in ('no-cue', 'stop-blocked'):
        row = gp.make_row('E144', protocol, base, routes)
        row.update(kind='entangle')
        rows.append(row)
    return rows


# ---------------------------------------------------------------- worker hook (called from gait_hops.run_task)

def save_reduction(run_dir, row, trace, run_ctx, params, masks):
    from r_elegans.brain.conductance_network import network_synapses
    fixed, config = run_ctx['fixed'], run_ctx['config']
    chemical, gap = network_synapses(params, fixed, config)[:2]
    probe = row['drive_probe']
    targets = [masks['ids'].index(n) for n in probe['targets']]
    arrays = reduce_trace(np.asarray(trace['dense_time_s']), np.asarray(trace['dense_voltage_mV']), np.asarray(chemical), np.asarray(gap),
                          np.asarray(fixed.synapse_reversal_mV), np.asarray(fixed.release_threshold_mV), np.asarray(fixed.release_slope_mV),
                          targets, probe['nodes'], probe.get('step_s', STEP_S))
    path = Path(run_dir)/'drive'/f"{row['id']}.npz"
    if probe.get('joints'):
        index = grid_index(trace['dense_time_s'], probe.get('step_s', STEP_S))
        arrays['q'] = np.asarray(trace['dense_joints'])[index]
        if 'dense_muscles' in trace:
            arrays['muscle'] = np.asarray(trace['dense_muscles'])[index]
    path.parent.mkdir(exist_ok=True)
    np.savez_compressed(path, **arrays)
    return dict(path=str(path), sha256=sb.digest(path), targets=probe['targets'], nodes=probe['nodes'], step_s=probe.get('step_s', STEP_S))


# ---------------------------------------------------------------- preparation and audit

def prepare(root, source, build=None):
    base_tasks, hashes = rr.tasks_from_source(source)
    for name in ('restart.json', 'inputs.json', 'models.json', 'budget_receipt.json'):
        hashes[str(source/name)] = sb.digest(source/name)
    if read(source/'budget_receipt.json')['status'] != 'finished':
        raise ValueError('Source run not finished')
    model = read(source/'models.json')[gs.MODEL]
    path = Path(model['path'])
    if model['status'] != 'ok' or sb.digest(path) != model['network_sha256']:
        raise ValueError('Source E071 model identity mismatch')
    hashes[str(path)] = sb.digest(path)
    target = root/'parent-model.npz'
    shutil.copy2(path, target)
    sb.write_json(root/'models.json', {gs.MODEL: dict(model, path=str(target))})
    shutil.copy2(source/'inputs.json', root/'inputs.json')
    masks = ga.prepare(root, Path('/unused-no-vault-resolution'))
    ge.polarity_arrays(root)
    template = next(t for t in base_tasks if t['id'] == 'stop-only')
    routes = gp.build_routes(masks)
    routes['RMDL'] = gp.path_by_hop(masks, 'AWA', 'RMDL')
    tasks = build(template, routes, masks['ids']) if build else dose_tasks(template, masks['ids']) + drive_tasks(template['cfg'], routes, masks['ids'])
    ge.write_tasks(root, tasks)
    sb.write_json(root/'tasks.json', tasks)
    code = {str(p): sb.digest(p) for parent in ('scripts', 'r_elegans') for p in (REPO/parent).rglob('*.py')}
    paths = [target, root/'models.json', root/'inputs.json', root/'tasks.json', gp.gc.BASE_RECORD,
             REPO/'r_elegans/assets/mac_rhythm_v1/parent_actor.npz', REPO/'r_elegans/assets/edge_polarity_v1.npz']
    paths += list((root/'tasks').glob('*.json'))
    sb.write_json(root/'manifest.json', dict(source=str(source), source_hashes=hashes, code_hashes=code, input_hashes={str(p): sb.digest(p) for p in paths}))


def dose_report(records):
    stop, base = records.get('C__stop-only'), records.get('C__no-stop')
    baseline_passed = bool(base and all(base['metrics'].get('gait_'+k, {}).get('passed') for k in DOSE_GATED))
    stop_holds = bool(stop and all(stop['metrics']['ranges_rad'][k] <= 1e-4 for k in ('settled', 'late')))
    pre_hash = base.get('diagnostic_pre_cue_sha256') if base else None
    controls_ok = bool(baseline_passed and stop_holds and pre_hash and stop and stop.get('diagnostic_pre_cue_sha256') == pre_hash)
    sites = {}
    for task_id, r in sorted(records.items()):
        if not task_id.startswith('D__'):
            continue
        pulse = r['pulses'][0]
        m = r['metrics']
        ratio = m['ranges_rad']['late'] / max(m['ranges_rad']['pre'], 1e-12)
        gates = {k: bool(m.get('gait_'+k, {}).get('passed')) for k in DOSE_GATED}
        same_pre = r.get('diagnostic_pre_cue_sha256') == pre_hash
        sites.setdefault(pulse['name'], dict(polarity=pulse['polarity'], cells=[]))['cells'].append(dict(
            id=task_id, strength_nS=pulse['strength_nS'], duration_s=pulse['offset_s']-pulse['onset_s'], late_pre_ratio=ratio, gates=gates,
            late_hz=(m.get('gait_late') or {}).get('median_hz'), restart_ok=bool(controls_ok and same_pre and all(gates.values()) and ratio >= RESTART_FRACTION and m['finite'])))
    for info in sites.values():
        info['threshold'] = dose_threshold(info['cells'])
    return dict(controls_ok=controls_ok, no_stop_gait_passed=baseline_passed, stop_only_holds=stop_holds, sites=sites)


def drive_report(root, records, dose):
    pairs, problems = [], []
    for task_id, r in sorted(records.items()):
        if r.get('kind') != 'drive' or r['protocol'] != 'nominal':
            continue
        partner = records.get(task_id.rsplit('__', 1)[0] + '__start-blocked')
        if partner is None:
            problems.append('No start-blocked partner for '+task_id)
            continue
        loaded = []
        for rec in (r, partner):
            info = rec.get('drive') or {}
            path = Path(info.get('path', ''))
            if not path.exists() or sb.digest(path) != info.get('sha256'):
                problems.append('Drive file missing or changed for '+rec['id'])
                break
            with np.load(path) as z:
                loaded.append({k: z[k] for k in z.files})
        if len(loaded) != 2:
            continue
        same = r.get('pre_cue_joints_sha256') == partner.get('pre_cue_joints_sha256') and r.get('pre_start_joints_sha256') == partner.get('pre_start_joints_sha256')
        if not same:
            problems.append('Pre-start trajectories differ between cue and blocked: '+task_id)
        probe = r['drive_probe']
        evoked = evoked_pair(loaded[0], loaded[1], probe['targets'], probe['polarity'])
        for name, row in evoked.items():
            threshold = (dose['sites'].get(name) or {}).get('threshold')
            for window in row.values():
                window['threshold_dose_nS_s'] = None if threshold is None else threshold['dose_nS_s']
                window['dose_margin'] = None if threshold is None else window['effective_dose_nS_s'] / threshold['dose_nS_s']
        m, b = r['metrics'], partner['metrics']
        pairs.append(dict(id=task_id, cfg_tag=gp.cfg_tag(r['cfg']), route_target=r.get('route_target'), a=(r['cfg'].get('start') or {}).get('a'),
                          b=(r['cfg'].get('start') or {}).get('b'), pre_start_identical=bool(same), evoked=evoked,
                          attenuation=attenuation_by_level(loaded[0], loaded[1], probe['levels'], probe['nodes']) if probe['levels'] else [],
                          nominal_control_passed=bool(m['control_passed']), blocked_control_passed=bool(b['control_passed']),
                          late_windows_passed=[bool(w['passed']) for w in m['on'][1:]], late_ranges_rad=[w['maximum_raw_joint_range_rad'] for w in m['on'][1:]],
                          blocked_late_ranges_rad=[w['maximum_raw_joint_range_rad'] for w in b['on'][1:]],
                          rest_ranges_rad=[w['maximum_raw_joint_range_rad'] for w in m['off']]))
    return pairs, problems


def entanglement_report(records):
    out = {}
    for protocol in ('no-cue', 'stop-blocked'):
        for task_id, r in records.items():
            if r.get('kind') == 'entangle' and r['protocol'] == protocol:
                m = r['metrics']
                out[protocol] = dict(gait_row(m), windows=[gait_row(m, i) for i in range(len(m['on']))], control_passed=bool(m['control_passed']),
                                     rest_ranges_rad=[w['maximum_raw_joint_range_rad'] for w in m['off']])
    return dict(reference_E134_base=E134_BASE, gate_hz=list(GATE_HZ), rows=out)


def verify_for_reaudit(root, audit_files=('scripts/evoked_drive.py',)):
    """Source/input hashes must match; code hashes must match except the audit module itself (workers ran the recorded code)."""
    m = read(Path(root)/'manifest.json')
    for group in ('source_hashes', 'input_hashes'):
        for p, sha in m[group].items():
            if sb.digest(Path(p)) != sha:
                raise ValueError(f'{group} mismatch: {p}')
    for p, sha in m['code_hashes'].items():
        if sb.digest(Path(p)) != sha and not p.endswith(audit_files):
            raise ValueError(f'code_hashes mismatch: {p}')
    return sorted(p for p, sha in m['code_hashes'].items() if sb.digest(Path(p)) != sha)


def audit(root, check=True):
    root = Path(root)
    if check:
        (check if callable(check) else rr.verify)(root)
    tasks = read(root/'tasks.json')
    records, problems, hashes = {}, [], {}
    for task in tasks:
        p = root/'results'/(task['id']+'.json')
        if not p.exists():
            problems.append('Missing '+task['id'])
            continue
        hashes[str(p)] = sb.digest(p)
        r = read(p)
        if r.get('status') != 'ok' or changed_fields(task, r):
            problems.append(f"Task/result mismatch or worker error {task['id']}: status {r.get('status')}, error {r.get('error')}, changed fields {changed_fields(task, r)}")
            continue
        records[task['id']] = r
    dose = dose_report(records)
    pairs, drive_problems = drive_report(root, records, dose)
    problems += drive_problems
    return dict(experiment='E144', audit_complete=True, execution_complete=len(records) == len(tasks), integrity_passed=not problems, problems=problems,
                tasks=len(tasks), dose=dose, drive=pairs, evoked_summary=evoked_summary(pairs), entanglement=entanglement_report(records), result_sha256=hashes,
                parameter_changes=0, sensory_start_stop_qualified=False, behavior_qualified=False,
                unavailable=['Raw neural/body/current trajectories (only 0.05 s per-target and per-node reductions are saved)',
                             'Dose map covers one stop recipe; evoked/threshold margins are first-order (square imposed pulses versus spread evoked drive)',
                             'No sensory restart, H1.2 or biological claim'])


# ---------------------------------------------------------------- report

def markdown(result):
    lines = ['# E144 digest', '', f"tasks {result['tasks']}, execution complete {result['execution_complete']}, integrity {result['integrity_passed']}, problems {len(result['problems'])}: {result['problems'][:3]}", '']
    lines += ['## Dose map (restart = pre/settled/late gait and late/pre >= 0.8; cells: strength nS x duration s -> ratio, R = restart)', '']
    lines.append(f"controls ok {result['dose']['controls_ok']} (no-stop gait {result['dose']['no_stop_gait_passed']}, stop-only holds {result['dose']['stop_only_holds']})")
    for name, info in result['dose']['sites'].items():
        lines.append(f"- {name} ({info['polarity']}): threshold {info['threshold']}")
        lines.append('  ' + '; '.join(f"{c['strength_nS']:g}x{c['duration_s']:g}: {c['late_pre_ratio']:.2f}{' R' if c['restart_ok'] else ''}" for c in info['cells']))
    lines += ['', '## Evoked drive per start route (12 s window after the 58 s start cue; margin = evoked dose / smallest restarting imposed dose)', '']
    summary = result.get('evoked_summary') or {}
    for name, b in (summary.get('best_margin_by_target') or {}).items():
        lines.append(f"best {name}: margin {b['margin']:.2e} ({b['cfg_tag']}), dose {b['dose_nS_s']:.2e} vs {b['threshold_nS_s']} nS s, linear scale-up to threshold {b['scale_up_to_threshold']}")
    lines.append(f"peak response: target level dV {summary.get('target_level_peak_dv_mV')} mV, dR {summary.get('target_level_peak_drelease')}; intermediate-level dR {summary.get('intermediate_peak_drelease')}")
    for p in result['drive']:
        if not p['evoked']:
            continue
        parts = []
        for name, windows in p['evoked'].items():
            w = windows['12s']
            parts.append(f"{name}: dV {w['peak_dv_mV']:+.3f} mV, dose {w['effective_dose_nS_s']:.2e} nS s, margin {'n/a' if w['dose_margin'] is None else format(w['dose_margin'], '.2e')}")
        lines.append(f"- {p['cfg_tag']} (route {p['route_target']}, a {p['a']}, b {p['b']}): control {p['nominal_control_passed']}, late ranges {['%.1e' % x for x in p['late_ranges_rad']]} vs blocked {['%.1e' % x for x in p['blocked_late_ranges_rad']]}, rest {['%.1e' % x for x in p['rest_ranges_rad']]}; " + '; '.join(parts))
        if p['attenuation']:
            lines.append('  hop levels: ' + ', '.join(f"L{x['level']} dV {x['peak_abs_dv_mV']:.3f} mV dR {x['peak_abs_drelease']:.2e}" for x in p['attenuation']))
    lines += ['', f"## Baseline entanglement (every active window against the E134 base {E134_BASE['hz']:.3f} Hz; gate {GATE_HZ[0]}-{GATE_HZ[1]} Hz)", '']
    for protocol, row in result['entanglement']['rows'].items():
        lines.append(f"- {protocol}: control {row.get('control_passed')}, rest ranges {['%.1e' % x for x in row.get('rest_ranges_rad', [])]}")
        for w in row.get('windows', [row]):
            lines.append(f"  window {w.get('window')}: {w['hz']} Hz (x{w['hz_ratio']}, headroom {w.get('hz_headroom_to_gate')}), cycle ratios {[round(x, 3) for x in w['cycle_ratio']]}, range {w.get('max_range_rad')}, gate {w['passed']}")
    return '\n'.join(lines) + '\n'


# ---------------------------------------------------------------- run

def run(args, module=MODULE, build=None, audit_fn=None, markdown_fn=None, phase='E144-evoked-drive'):
    audit_fn, markdown_fn = audit_fn or audit, markdown_fn or markdown
    root, source = args.output_dir.resolve(), args.source.resolve()
    if root == source or source in root.parents or root in source.parents:
        raise ValueError('A separate output directory is required')
    root.mkdir(parents=True, exist_ok=True)
    with (root/'.lock').open('a+') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if (root/'receipt.json').exists() and read(root/'receipt.json').get('all_steps_finished'):
            print('Already complete; use report. Nothing started.')
            return 0
        started = time.monotonic()
        if not (root/'manifest.json').exists():
            prepare(root, source, build)
        if read(root/'manifest.json')['source'] != str(source):
            raise ValueError('Continuation source mismatch')
        rr.verify(root)
        capture_run_record(root, REPO, vars(args), phase=phase)
        tasks = read(root/'tasks.json')
        for task in tasks:
            path = root/'results'/(task['id']+'.json')
            if path.exists():
                row = read(path)
                if row.get('status') != 'ok' or changed_fields(task, row):
                    raise ValueError('Existing failed/changed result; inspect without overwriting '+task['id'])
        sb.write_json(root/'receipt.json', dict(status='running', all_steps_finished=False, audit_complete=False, tasks_planned=len(tasks)))
        state = gs.execute(root, tasks, module, sb.cpu_groups(args.workers), float('inf'), False, started)
        result = audit_fn(root)
        sb.write_json(root/'audit.json', result)
        (root/'digest.md').write_text(markdown_fn(result))
        receipt = dict(status='finished', elapsed_minutes=(time.monotonic()-started)/60, all_steps_finished=result['execution_complete'] and result['integrity_passed'],
                       audit_complete=True, abort_reason=state['abort_reason'], behavior_qualified=False)
        sb.write_json(root/'receipt.json', receipt)
        print(json.dumps(receipt))
        return 0 if receipt['all_steps_finished'] else 2


def audit_versions(root):
    return sorted(int(p.stem.split('_v')[1]) for p in Path(root).glob('audit_v*.json'))


def reaudit(root, audit_fn=None, markdown_fn=None, audit_files=('scripts/evoked_drive.py',)):
    """Further audit of finished results; earlier audit/receipt files are kept and a new numbered version is written."""
    root = Path(root)
    version = (audit_versions(root) or [1])[-1] + 1
    changed = verify_for_reaudit(root, audit_files)
    result = (audit_fn or audit)(root, check=lambda r: None)
    result['reaudit'] = dict(version=version, code_files_changed_since_run=changed,
                             reason='audit logic changed after the run; results, inputs and worker code unchanged (v2 of E144: first audit rejected the worker-replaced duration placeholder)')
    sb.write_json(root/f'audit_v{version}.json', result)
    (root/f'digest_v{version}.md').write_text((markdown_fn or markdown)(result))
    first = read(root/'receipt.json')
    receipt = dict(status='finished', all_steps_finished=result['execution_complete'] and result['integrity_passed'], audit_complete=True, behavior_qualified=False,
                   first_receipt_elapsed_minutes=first.get('elapsed_minutes'), audit_version=version)
    sb.write_json(root/f'receipt_v{version}.json', receipt)
    print(json.dumps(receipt))
    return 0 if receipt['all_steps_finished'] else 2


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('command', choices=['run', 'task', 'report', 'reaudit'])
    p.add_argument('--output-dir', '--run-dir', dest='output_dir', type=Path, required=True)
    p.add_argument('--source', type=Path, default=SOURCE)
    p.add_argument('--workers', type=int, default=12)
    p.add_argument('--task-id')
    a = p.parse_args()
    if a.command == 'task':
        rr.verify(a.output_dir)
        a.run_dir = a.output_dir
        return gp.run_one(a)
    if a.command == 'reaudit':
        return reaudit(a.output_dir)
    if a.command == 'report':
        versions = audit_versions(a.output_dir)
        name = f'audit_v{versions[-1]}.json' if versions else 'audit.json'
        print('audit file:', name)
        if (a.output_dir/name).exists():
            print(markdown(read(a.output_dir/name)))
        for name in ['receipt.json'] + [f'receipt_v{v}.json' for v in versions]:
            if (a.output_dir/name).exists():
                print(name, json.dumps(read(a.output_dir/name)))
        return 0
    return run(a)


if __name__ == '__main__':
    sys.exit(main())
