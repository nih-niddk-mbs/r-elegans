"""E139: hop-separated route strengthening plus frequency knobs, then the real H1.2 start/stop and its validation.

Question (H1.2): E137 found that scaling the NaCl-to-RMDR chemical path x16 latches a stop after a 2 s cue; E138 found that this raises the baseline frequency
to 2.1-2.2 Hz (outside 1.62-1.98 Hz) and that CCA1 cannot recentre it (about 0.013 Hz per 0.01 of log shift instead of the assumed 0.08). Hypothesis (not
measured): scaling the relay-to-RMDR edges changes RMDR's tonic drive, so the sensory-to-relay edges (hop 1) and the later hops are scaled separately.
  1  stop screen: hop-1 scale a (1, 4, 16, 64) x later-hop scale b (1, 2, 4, 8, 16) x chemical gain (100, 300, 1000, 3000); stop_ok = pre-cue gait gate passed,
     post-cue range suppressed >= 90% and the 40-50 s range <= 1e-4 rad; latched = the same without the gait gate
  1k frequency knobs (only if nothing is stop_ok): for the latched runs closest to 1.82 Hz scan the global channel balances CCA1, EGL19, EGL36, IRK, KCNL, NCA, SHK1,
     SHL1 by +-0.02, solve for the log shift that brings the frequency to 1.82 Hz with the most effective channels (measured slope), then a secant refinement
  2  start route (real H1.2 90 s protocol): diacetyl-to-RIVR / RIS paths with separate hop scales; 2b refines the best; 2c widens it if nothing passes
  3  battery: repeat, long-rest, onset-shift, dose-low/high, redundant, neural-half, body-half, no-cue, chemical-blocked, stop-blocked, start-blocked, held-voltage
     (the controller-group causal tests are NOT run: no qualification is claimed)
  4  ensemble: sloppy-subspace noise (E134 levels), 16 seeds each
Nothing is trained. Gains and route strengths are measurements of the drive needed, not physiological values.
Sub-commands: preflight, run, task, smoke-worker, report.
"""
import argparse
import hashlib
import json
import math
from pathlib import Path
import sys
import time
import traceback

import numpy as np

from scripts import behavior_scoreboard as sb
from scripts import gait_access as ga
from scripts import gait_control as gc
from scripts import gait_ensemble as ge
from scripts import gait_h12 as gh
from scripts import gait_route as gr
from scripts import gait_sensitivity as gs

REPO = sb.REPO
REST = gc.REST_RANGE_RAD
HOP1_SCALES = (1., 4., 16., 64.)
LATER_SCALES = (1., 2., 4., 8., 16.)
GAINS = (100., 300., 1000., 3000.)
KNOBS = ('CCA1', 'EGL19', 'EGL36', 'IRK', 'KCNL', 'NCA', 'SHK1', 'SHL1')
SCAN_DELTA = .02
MAX_SCAN_BASES = 4
MIN_SLOPE = 5.                           # Hz per unit of log shift (0.05 Hz per 0.01)
MAX_KNOB_SHIFT = .08
CORRECT_FACTORS = (.5, .75, 1., 1.25, 1.5)
SECANT_FACTORS = (.9, 1., 1.1)
TOP_CHANNELS = 2
TARGET_HZ = gh.TARGET_HZ
START_TARGETS = ('RIVR', 'RIS')
START_A = (4., 16., 64.)
START_B = (1., 4., 16.)
WIDE_TARGETS = ('RIVR', 'RIS', 'RIAL', 'RMDR')
WIDE_A = (2., 8., 32., 128.)
WIDE_B = (1., 8.)
WIDE_GAIN_MULTS = (1., 3.)
TOP_STOPS = 4
TOP_START_REFINE = 3
TOP_CANDIDATES = 4
TOP_ENSEMBLE = 3
NOISE_LEVELS = gh.NOISE_LEVELS
NOISE_SEEDS = 16
BATTERY = gh.BATTERY


# ---------------------------------------------------------------- pure helpers: routes, configurations, ids

def path_by_hop(masks, source_prefix, target_name, max_hops=gr.MAX_PATH_HOPS):
    """Shortest chemical path edges (post, pre) from the neurons named source_prefix* to the target, split into hop 1 and the later hops."""
    ids = masks['ids']
    chem = np.asarray(masks['chemical'], bool)
    n = len(ids)
    forward = [set(np.nonzero(chem[:, u])[0].tolist()) for u in range(n)]
    backward = [set(np.nonzero(chem[v, :])[0].tolist()) for v in range(n)]
    sources = [i for i, name in enumerate(ids) if name.startswith(source_prefix)]
    target = ids.index(target_name)
    d_s = gr.bfs(forward, sources)
    if target not in d_s or d_s[target] > max_hops or d_s[target] == 0:
        return None
    d_t = gr.bfs(backward, [target])
    total = d_s[target]
    edges = sorted({(v, u) for u in d_s for v in forward[u] if v in d_t and d_s[u] + 1 + d_t[v] == total})
    first = [e for e in edges if d_s[e[1]] == 0]
    later = [e for e in edges if d_s[e[1]] > 0]
    return dict(hops=total, hop1=first, later=later)


def build_routes(masks):
    routes = dict(stop=path_by_hop(masks, 'ASE', 'RMDR'))
    for target in WIDE_TARGETS:
        routes[target] = path_by_hop(masks, 'AWA', target)
    if routes['stop'] is None:
        raise ValueError('No chemical path from ASE to RMDR')
    return routes


def knob_text(knobs):
    return ''.join('_%s%+.4f' % (k, v) for k, v in sorted(knobs.items()) if abs(v) > 1e-9)


def cfg_tag(cfg):
    tag = 'a%gb%gg%g%s' % (cfg['a'], cfg['b'], cfg['gain'], knob_text(cfg.get('knobs') or {}))
    if cfg.get('start'):
        tag += '__%sa%gb%g' % (cfg['start']['target'], cfg['start']['a'], cfg['start']['b'])
    if cfg.get('noise'):
        tag += '__n%g_%g_%d' % (cfg['noise']['sigma_edges'], cfg['noise']['sigma_dens'], cfg['noise']['seed'])
    return tag


def mk_cfg(a, b, gain, knobs=None, start=None, noise=None):
    clean = {k: r for k, r in ((k, round(float(v), 4)) for k, v in sorted((knobs or {}).items())) if r != 0.}
    return dict(a=float(a), b=float(b), gain=float(gain), knobs=clean, start=start, noise=noise)


def groups_of(route, a, b):
    out = []
    if route['hop1'] and a != 1.:
        out.append(dict(edges=[list(e) for e in route['hop1']], scale=float(a)))
    if route['later'] and b != 1.:
        out.append(dict(edges=[list(e) for e in route['later']], scale=float(b)))
    return out


def make_row(stage, protocol, cfg, routes, save=False):
    groups = groups_of(routes['stop'], cfg['a'], cfg['b'])
    if cfg.get('start'):
        groups += groups_of(routes[cfg['start']['target']], cfg['start']['a'], cfg['start']['b'])
    task_id = ('P__' if protocol == 'probe' else 'H__') + cfg_tag(cfg) + ('' if protocol == 'probe' else '__' + protocol)
    return dict(id=task_id, kind='access', stage=stage, protocol=protocol, cfg=cfg, groups=groups, save=save, duration=0., windows={})


def stage1_rows(routes):
    return [make_row('1', 'probe', mk_cfg(a, b, g), routes) for a in HOP1_SCALES for b in LATER_SCALES for g in GAINS]


def results_of(records, prefix='P__'):
    return [dict(id=i, cfg=r['cfg'], metrics=ga.metrics_of(r)) for i, r in records.items() if i.startswith(prefix) and ga.metrics_of(r)]


def latched(m):
    return bool(m and m['suppression_post'] >= .9 and m['late_range_rad'] <= REST and m['pre_range_rad'] >= .03)


def hz_of(m):
    return (m.get('gait_pre') or {}).get('median_hz') if m else None


def closest(rows, limit):
    """Latched runs with a measured frequency, closest to the target first."""
    pool = [r for r in rows if latched(r['metrics']) and hz_of(r['metrics'])]
    return sorted(pool, key=lambda r: (abs(hz_of(r['metrics']) - TARGET_HZ), r['id']))[:limit]


def lineage(cfg):
    return (cfg['a'], cfg['b'], cfg['gain'])


def scan_rows(bases, routes):
    out, seen = [], set()
    for r in bases:
        c = r['cfg']
        for name in KNOBS:
            for sign in (1, -1):
                knobs = dict(c['knobs'])
                knobs[name] = knobs.get(name, 0.) + sign * SCAN_DELTA
                row = make_row('1k', 'probe', mk_cfg(c['a'], c['b'], c['gain'], knobs), routes)
                if row['id'] not in seen:
                    seen.add(row['id'])
                    out.append(row)
    return out


def slopes_for(rows_by_id, base):
    """Measured dHz/d(log shift) of each knob around a base run; only where both signs kept the stop and gave a frequency."""
    c = base['cfg']
    out = {}
    for name in KNOBS:
        pair = []
        for sign in (1, -1):
            knobs = dict(c['knobs'])
            knobs[name] = knobs.get(name, 0.) + sign * SCAN_DELTA
            r = rows_by_id.get('P__' + cfg_tag(mk_cfg(c['a'], c['b'], c['gain'], knobs)))
            pair.append(r)
        if all(r and latched(r['metrics']) and hz_of(r['metrics']) for r in pair):
            out[name] = (hz_of(pair[0]['metrics']) - hz_of(pair[1]['metrics'])) / (2 * SCAN_DELTA)
    return out


def correction_rows(base, slopes, routes):
    """Rows at the log shift predicted to bring the base frequency to the target, using the most effective knobs."""
    hz = hz_of(base['metrics'])
    c = base['cfg']
    best = sorted((n for n, s in slopes.items() if abs(s) >= MIN_SLOPE), key=lambda n: (-abs(slopes[n]), n))[:TOP_CHANNELS]
    out, seen = [], set()
    for name in best:
        delta = max(-MAX_KNOB_SHIFT, min(MAX_KNOB_SHIFT, (TARGET_HZ - hz) / slopes[name]))
        for f in CORRECT_FACTORS:
            knobs = dict(c['knobs'])
            knobs[name] = knobs.get(name, 0.) + delta * f
            row = make_row('1k', 'probe', mk_cfg(c['a'], c['b'], c['gain'], knobs), routes)
            if row['id'] not in seen:
                seen.add(row['id'])
                out.append(row)
    return out


def secant_rows(rows, origin_slopes, routes, limit=4):
    """Second correction from the closest latched runs of each lineage, along the knob that was moved (local slope from the run and its parent)."""
    out, seen = [], set()
    for r in closest(rows, limit):
        c = r['cfg']
        hz = hz_of(r['metrics'])
        moved = [k for k, v in c['knobs'].items() if abs(v) > SCAN_DELTA]
        slopes = origin_slopes.get(lineage(c), {})
        for name in moved:
            if abs(slopes.get(name, 0.)) >= MIN_SLOPE:
                delta = max(-MAX_KNOB_SHIFT, min(MAX_KNOB_SHIFT, (TARGET_HZ - hz) / slopes[name]))
                for f in SECANT_FACTORS:
                    knobs = dict(c['knobs'])
                    knobs[name] = knobs[name] + delta * f
                    row = make_row('1k', 'probe', mk_cfg(c['a'], c['b'], c['gain'], knobs), routes)
                    if row['id'] not in seen:
                        seen.add(row['id'])
                        out.append(row)
    return out


def select_stops(rows, count=TOP_STOPS):
    good = sorted((r for r in rows if gh.stop_ok(r['metrics'])), key=lambda r: (-gh.gait_margin(r['metrics']), r['cfg']['gain'], len(r['cfg']['knobs']), r['id']))
    return [r['cfg'] for r in good[:count]]


def start_cfg(stop, target, a, b):
    return dict(stop, start=dict(target=target, a=float(a), b=float(b)))


def stage2_rows(stops, routes):
    out = []
    for stop in stops:
        out.append(make_row('2', 'nominal', stop, routes, save=True))
        for target in START_TARGETS:
            if routes.get(target):
                out += [make_row('2', 'nominal', start_cfg(stop, target, a, b), routes, save=True) for a in START_A for b in START_B]
    return out


def refine_start_rows(candidates, routes, count=TOP_START_REFINE):
    out, seen = [], {r['id'] for r in candidates}
    for r in candidates[:count]:
        c = r['cfg']
        s = c['start']
        neighbours = [dict(c, start=dict(s, a=round(s['a'] * f, 3))) for f in (.5, .71, 1.41, 2.)] + [dict(c, start=dict(s, b=round(s['b'] * f, 3))) for f in (.5, 2.)] + \
                     [dict(c, gain=c['gain'] * f) for f in (.5, 2.)]
        for cfg in neighbours:
            row = make_row('2b', 'nominal', cfg, routes, save=True)
            if row['id'] not in seen:
                seen.add(row['id'])
                out.append(row)
    return out


def wide_rows(stops, routes):
    out = []
    for stop in stops[:2]:
        for target in WIDE_TARGETS:
            if routes.get(target):
                for a in WIDE_A:
                    for b in WIDE_B:
                        for mult in WIDE_GAIN_MULTS:
                            out.append(make_row('2c', 'nominal', start_cfg(dict(stop, gain=stop['gain'] * mult), target, a, b), routes, save=True))
    return out


def h12_candidates(records, require_start=True):
    rows = []
    for task_id, r in records.items():
        if task_id.startswith('H__') and task_id.endswith('__nominal') and ga.metrics_of(r) and not r['cfg'].get('noise') and (r['cfg'].get('start') or not require_start):
            rows.append((gh.h12_key(r), r))
    rows.sort(key=lambda x: (x[0], x[1]['id']), reverse=True)
    return [r for _, r in rows]


def passing(records):
    return [r for r in h12_candidates(records) if ga.metrics_of(r)['control_passed']]


def battery_rows(candidates, routes):
    return [make_row('3', case, r['cfg'], routes) for r in candidates for case in BATTERY]


def ensemble_rows(candidates, routes):
    return [make_row('4', 'nominal', dict(r['cfg'], noise=dict(sigma_edges=se, sigma_dens=sd, seed=seed)), routes)
            for r in candidates for se, sd in NOISE_LEVELS for seed in range(101, 101 + NOISE_SEEDS)]


# ---------------------------------------------------------------- worker (JAX)

def run_task(run_dir, row):
    started = time.monotonic()
    from r_elegans import behavior_control as bc
    from r_elegans.brain.joint_autonomous_fit import apply_joint_offsets
    cfg = row['cfg']
    ctx, jspec, masks = gs.worker_context(run_dir)
    _, sign, reversal, contra, determined = ge.polarity_arrays(run_dir)
    spec = dict(gc.load_base_spec())
    if cfg.get('noise'):
        spec['noise'] = cfg['noise']
    run_ctx, params, flip = ge.build_spec_context(ctx, dict(spec=spec), masks, sign, reversal, contra, jspec)
    parts = [gr.edge_offsets(masks, [tuple(e) for e in g['edges']], math.log(g['scale'])) for g in row['groups']]
    parts += [gs.group_offsets(masks, 'channel', name, delta) for name, delta in (cfg.get('knobs') or {}).items()]
    if parts:
        params = apply_joint_offsets(params, np.sum(parts, axis=0), jspec)
    settings = gh.CASE_SETTINGS.get(row['protocol'], {})
    gains = np.array(ctx['gains'], dtype=float)
    gains[0] = cfg['gain'] * settings.get('gain_mult', 1.)
    if row['protocol'] == 'probe':
        world, duration, protocol = gc.make_world(dict(protocol='probe', channel='NaCl'))
    else:
        protocol = bc.case_protocol(row['protocol'])
        world, duration = bc.bath_schedule(protocol), protocol.duration
    run_ctx = dict(run_ctx, world=world)
    trace = sb.make_run(run_ctx, settings.get('dt', .002), settings.get('brain', .1), 0., settings.get('held', False))(params, np.linspace(0, duration, 121), gains)
    record = dict(row, edges_flipped=int(flip.sum()), duration=duration)
    if row.get('save'):
        (Path(run_dir)/'trajectories').mkdir(exist_ok=True)
        np.savez_compressed(Path(run_dir)/'trajectories'/f"{row['id']}.npz", dense_time_s=np.asarray(trace['dense_time_s']), dense_joints=np.asarray(trace['dense_joints']))
    if row['protocol'] == 'probe':
        metrics = gc.probe_metrics(trace, ga.make_gait_fn(run_ctx))
        metrics['suppression_transient'] = gr.transient_suppression(trace, metrics['pre_range_rad'])
        record['metrics'] = metrics
    else:
        record['metrics'] = bc.metrics(trace, protocol)
        q, t = np.asarray(trace['dense_joints']), np.asarray(trace['dense_time_s'])
        digest = lambda end: hashlib.sha256(np.ascontiguousarray(q[t < end]).tobytes()).hexdigest()
        record['pre_cue_joints_sha256'] = digest(40. + protocol.shift)
        record['pre_start_joints_sha256'] = digest(58. + protocol.shift + protocol.rest_extension)
    record.update(wall_seconds=time.monotonic() - started, status='ok')
    return record


def run_one(args):
    run_dir = Path(args.run_dir)
    row = json.loads((run_dir/'tasks'/f'{args.task_id}.json').read_text())
    try:
        record = run_task(run_dir, row)
    except Exception as error:
        record = dict(row, status='error', error=f'{type(error).__name__}: {error}', traceback=traceback.format_exc()[-3000:])
    sb.write_json(run_dir/'results'/f"{row['id']}.json", record)
    return 0 if record['status'] == 'ok' else 1


# ---------------------------------------------------------------- coordinator

def batch(run_dir, rows, cpu, allowance_end, retry_errors, started):
    ge.write_tasks(run_dir, rows)
    return gs.execute(run_dir, rows, 'scripts.gait_hops', cpu, allowance_end, retry_errors, started)


def run_stages(run_dir, masks, cpu, allowance_end, started, retry_errors):
    run_dir = Path(run_dir)
    routes = build_routes(masks)
    summary = {k: (v and dict(hops=v['hops'], hop1=len(v['hop1']), later=len(v['later']))) for k, v in routes.items()}
    decisions = dict(stages={}, errors=[], routes=summary)

    def finish(stage, **info):
        decisions['stages'][stage] = info
        sb.write_json(run_dir/'decisions.json', decisions)

    def run(stage, rows):
        state = batch(run_dir, rows, cpu, allowance_end, retry_errors, started)
        if state['abort_reason']:
            raise RuntimeError(f'aborted in stage {stage}: {state["abort_reason"]}')
        return state

    def probes():
        return results_of(ge.load_records(run_dir))
    try:
        run('1', stage1_rows(routes))
        rows = probes()
        knob_log = dict(rounds=0, scan_runs=0, slopes={})
        if not select_stops(rows):
            bases = closest(rows, MAX_SCAN_BASES)
            if bases:
                run('1k-scan', scan_rows(bases, routes))
                by_id = {r['id']: r for r in probes()}
                origin = {lineage(b['cfg']): slopes_for(by_id, b) for b in bases}
                knob_log.update(rounds=1, slopes={str(k): {n: round(s, 2) for n, s in v.items()} for k, v in origin.items()})
                extra = [row for b in bases for row in correction_rows(b, origin[lineage(b['cfg'])], routes)]
                if extra:
                    run('1k-correct', extra)
                rows = probes()
                if not select_stops(rows):
                    extra = secant_rows(rows, origin, routes)
                    if extra:
                        run('1k-secant', extra)
                        knob_log['rounds'] = 2
                        rows = probes()
        stops = select_stops(rows)
        finish('1', runs=len(rows), latched=sum(latched(r['metrics']) for r in rows), stop_ok=sum(gh.stop_ok(r['metrics']) for r in rows), knobs=knob_log, selected=[cfg_tag(c) for c in stops],
               closest=[(cfg_tag(r['cfg']), round(hz_of(r['metrics']), 3)) for r in closest(rows, 5)])
        if not stops:
            decisions['errors'].append('no stop configuration passed stage 1; later stages not run')
            return decisions
        run('2', stage2_rows(stops, routes))
        records = ge.load_records(run_dir)
        cands = h12_candidates(records)
        if cands:
            extra = refine_start_rows(cands, routes)
            if extra:
                run('2b', extra)
                records = ge.load_records(run_dir)
        if not passing(records):
            run('2c', wide_rows(stops, routes))
            records = ge.load_records(run_dir)
        cands, winners = h12_candidates(records), passing(records)
        finish('2', candidates=len(cands), control_passed=[cfg_tag(r['cfg']) for r in winners], best=[(cfg_tag(r['cfg']), list(gh.h12_key(r))) for r in cands[:5]])
        if not winners:
            decisions['errors'].append('no start/stop candidate passed the nominal H1.2 protocol; stages 3-4 not run')
            return decisions
        chosen = winners[:TOP_CANDIDATES]
        run('3', battery_rows(chosen, routes))
        records = ge.load_records(run_dir)
        verdicts = {cfg_tag(r['cfg']): gh.battery_verdict(records, r['cfg'], cfg_tag(r['cfg'])) for r in chosen}
        finish('3', verdicts={k: dict(complete=v.get('complete'), battery_passed=v.get('battery_passed'), missing=v.get('missing')) for k, v in verdicts.items()})
        good = [r for r in chosen if verdicts[cfg_tag(r['cfg'])].get('battery_passed')] or chosen
        run('4', ensemble_rows(good[:TOP_ENSEMBLE], routes))
        records = ge.load_records(run_dir)
        finish('4', ensembles={cfg_tag(r['cfg']): gh.ensemble_summary(records, r['cfg'], cfg_tag(r['cfg'])) for r in good[:TOP_ENSEMBLE]})
    except Exception as error:
        decisions['errors'].append(f'{type(error).__name__}: {error}')
        decisions['traceback'] = traceback.format_exc()[-1500:]
        sb.write_json(run_dir/'decisions.json', decisions)
    return decisions


# ---------------------------------------------------------------- report (pure)

def build_board(run_dir):
    run_dir = Path(run_dir)
    records = ge.load_records(run_dir)
    decisions = json.loads((run_dir/'decisions.json').read_text()) if (run_dir/'decisions.json').exists() else {}
    rows = results_of(records)
    board = dict(experiment='E139', decisions=decisions)
    board['stage1'] = [dict(tag=cfg_tag(r['cfg']), stage=records[r['id']]['stage'], stop_ok=gh.stop_ok(r['metrics']), latched=latched(r['metrics']), pre_gait=r['metrics']['gait_pre_passed'], hz=hz_of(r['metrics']),
                            pre_range=r['metrics']['pre_range_rad'], S_post=r['metrics']['suppression_post'], late_range=r['metrics']['late_range_rad'], margin=gh.gait_margin(r['metrics']))
                       for r in sorted(rows, key=lambda r: (not gh.stop_ok(r['metrics']), not latched(r['metrics']), r['id']))]
    board['h12'] = []
    for r in h12_candidates(records, require_start=False):
        m = ga.metrics_of(r)
        board['h12'].append(dict(tag=cfg_tag(r['cfg']), stage=r['stage'], control_passed=m['control_passed'], on_passed=[w['passed'] for w in m['on']], off_ranges=[w['maximum_raw_joint_range_rad'] for w in m['off']],
                                 on_hz=[w['frequency_hz'] for w in m['on']], total=m['total'], latencies=m['transition_latencies'], swimming_passed=m['swimming_passed']))
    winners = passing(records)
    board['batteries'] = {cfg_tag(r['cfg']): gh.battery_verdict(records, r['cfg'], cfg_tag(r['cfg'])) for r in winners[:TOP_CANDIDATES]}
    board['ensembles'] = {cfg_tag(r['cfg']): gh.ensemble_summary(records, r['cfg'], cfg_tag(r['cfg'])) for r in winners[:TOP_CANDIDATES]}
    board['errors'] = [dict(id=r['id'], error=str(r.get('error'))[:200]) for r in (json.loads(p.read_text()) for p in sorted((run_dir/'results').glob('*.json'))) if r.get('status') != 'ok']
    return board


def board_markdown(board):
    s = board['stage1']
    lines = ['## 1. stop screen (hop-1 scale a, later-hop scale b, chemical gain g, knob shifts; stop_ok = pre-cue gait gate passed, S post >= 0.9, 40-50 s range <= 1e-4 rad)', '',
             'runs %d; latched %d; stop_ok %d' % (len(s), sum(r['latched'] for r in s), sum(r['stop_ok'] for r in s)), '',
             '| run | stage | stop_ok | latched | pre-cue Hz | pre range | S post | late range | margin |', '|---|---|---|---|---|---|---|---|---|']
    for r in s[:120]:
        lines.append('| %s | %s | %s | %s | %s | %.2e | %.3f | %.1e | %.2f |' % (r['tag'], r['stage'], r['stop_ok'], r['latched'], '%.3f' % r['hz'] if r['hz'] else None, r['pre_range'], r['S_post'], r['late_range'], r['margin']))
    lines += ['', '## 2. real H1.2 90 s protocol (nominal): best first', '', '| config | stage | control passed | on windows | rest range(s) | on Hz | loss |', '|---|---|---|---|---|---|---|']
    for r in board['h12'][:50]:
        lines.append('| %s | %s | %s | %s | %s | %s | %.2f |' % (r['tag'], r['stage'], r['control_passed'], r['on_passed'], ['%.1e' % x for x in r['off_ranges']], r['on_hz'], r['total']))
    lines += ['', '## 3. validation battery (controller-group causal tests not run)', '']
    lines += ['- %s: %s' % (tag, json.dumps(v)) for tag, v in board['batteries'].items()]
    lines += ['', '## 4. sloppy-subspace ensembles (nominal H1.2)', '']
    lines += ['- %s: %s' % (tag, json.dumps(v)) for tag, v in board['ensembles'].items()]
    if board['decisions'].get('errors'):
        lines += ['', 'stage errors: ' + '; '.join(board['decisions']['errors'])]
    lines += ['', 'decisions: %s' % json.dumps(board['decisions'].get('stages', {})), '', 'task errors: %d' % len(board['errors'])]
    return '\n'.join(lines) + '\n'


def report(run_dir):
    board = build_board(run_dir)
    sb.write_json(Path(run_dir)/'hops.json', board)
    (Path(run_dir)/'hops.md').write_text(board_markdown(board))
    return board


def run_coordinator(args):
    import fcntl
    run_dir = Path(args.output_dir).resolve()
    run_dir.mkdir(parents=True, exist_ok=True)
    lock = open(run_dir/'.lock', 'a+')
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        print('Another coordinator holds this run directory; nothing started.', flush=True)
        return 3
    from scripts.experiment_records import capture_run_record
    if not (run_dir/'run_record_captured').exists():
        capture_run_record(run_dir, REPO, args)
        (run_dir/'run_record_captured').write_text(sb.now_utc() + '\n')
    masks = ga.prepare(run_dir, Path(args.vault))
    ge.polarity_arrays(run_dir)
    cpu = sb.cpu_groups(args.workers)
    started = time.monotonic()
    allowance_end = started + 60. * args.allowance_minutes
    print(json.dumps(dict(neurons=len(masks['ids']), workers=len(cpu), admission_allowance_minutes=args.allowance_minutes)), flush=True)
    decisions = run_stages(run_dir, masks, cpu, allowance_end, started, args.retry_errors)
    board = report(run_dir)
    sb.write_json(run_dir/'budget_receipt.json', dict(status='finished', elapsed_minutes=(time.monotonic() - started) / 60, allowance_minutes=args.allowance_minutes,
                                                      task_errors=len(board['errors']), stage_errors=decisions.get('errors')))
    print(board_markdown(board), flush=True)
    print(json.dumps(dict(finished=True, report=str(run_dir/'hops.md'))), flush=True)
    return 0


def smoke(run_dir):
    from r_elegans import behavior_control as bc
    from r_elegans.brain.joint_autonomous_fit import apply_joint_offsets
    ctx, jspec, masks = gs.worker_context(run_dir)
    routes = build_routes(masks)
    cfg = mk_cfg(16., 4., 1000., knobs=dict(NCA=.02, CCA1=-.02), start=dict(target='RIVR', a=16., b=4.))
    row = make_row('smoke', 'nominal', cfg, routes)
    _, sign, reversal, contra, determined = ge.polarity_arrays(run_dir)
    run_ctx, params, flip = ge.build_spec_context(ctx, dict(spec=gc.load_base_spec()), masks, sign, reversal, contra, jspec)
    parts = [gr.edge_offsets(masks, [tuple(e) for e in g['edges']], math.log(g['scale'])) for g in row['groups']]
    parts += [gs.group_offsets(masks, 'channel', name, delta) for name, delta in cfg['knobs'].items()]
    params = apply_joint_offsets(params, np.sum(parts, axis=0), jspec)
    run_ctx = dict(run_ctx, world=bc.bath_schedule(bc.case_protocol('nominal')))
    gains = np.array(ctx['gains'], dtype=float)
    gains[0] = 1000.
    timings = []
    for seconds in (3., 6.):
        t0 = time.monotonic()
        trace = sb.make_run(run_ctx, .002, .1, 0., False)(params, np.linspace(0, seconds, 121), gains)
        timings.append(dict(seconds=seconds, wall_seconds=time.monotonic() - t0, finite=bool(np.isfinite(np.asarray(trace['dense_joints'])).all())))
    return dict(routes={k: v and dict(hops=v['hops'], hop1=len(v['hop1']), later=len(v['later'])) for k, v in routes.items()}, groups=len(row['groups']), timings=timings,
                stage1_runs=len(stage1_rows(routes)))


def preflight(args):
    import subprocess
    run_dir = Path(args.output_dir).resolve()
    run_dir.mkdir(parents=True, exist_ok=True)
    print('PREFLIGHT', run_dir, flush=True)
    try:
        ga.prepare(run_dir, Path(args.vault))
    except Exception as error:
        print(f'FAIL inputs: {type(error).__name__}: {error}')
        return 1
    result = subprocess.run([sys.executable, '-u', '-m', 'scripts.gait_hops', 'smoke-worker', '--run-dir', str(run_dir)], cwd=REPO, env=sb.worker_environment(), capture_output=True, text=True)
    if result.returncode != 0:
        print('FAIL smoke:', (result.stdout + result.stderr)[-1500:])
        return 1
    record = json.loads(result.stdout.strip().splitlines()[-1])
    timed = record['timings'][-1]
    rate = timed['wall_seconds'] / timed['seconds']
    workers = len(sb.cpu_groups(args.workers))
    per = lambda runs, seconds: runs * seconds * rate / 60 / workers
    print('  chemical paths (hops, hop-1 edges, later edges):', json.dumps(record['routes']))
    print(f"  smoke: 3 s run {record['timings'][0]['wall_seconds']:.0f} s, 6 s run {timed['wall_seconds']:.0f} s, finite {all(t['finite'] for t in record['timings'])}")
    print(f"  steady rate {rate:.2f} s per simulated second; estimates on {workers} workers: stage 1 about {per(record['stage1_runs'], 50):.0f} min, knob scan up to {per(MAX_SCAN_BASES * len(KNOBS) * 2, 50) + per(40, 50):.0f} min, "
          f"stage 2 up to {per(TOP_STOPS * (1 + len(START_TARGETS) * len(START_A) * len(START_B)), 90):.0f} min (plus refinement), stage 3 up to {per(TOP_CANDIDATES * len(BATTERY), 130):.0f} min, "
          f"stage 4 up to {per(TOP_ENSEMBLE * len(NOISE_LEVELS) * NOISE_SEEDS, 90):.0f} min")
    print('PREFLIGHT OK')
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest='command', required=True)
    for name in ('preflight', 'run'):
        p = sub.add_parser(name)
        p.add_argument('--output-dir', type=Path, required=True)
        p.add_argument('--vault', type=Path, default=sb.VAULT)
        p.add_argument('--workers', type=int, default=12)
        if name == 'run':
            p.add_argument('--allowance-minutes', type=float, default=230.)
            p.add_argument('--retry-errors', action='store_true')
    t = sub.add_parser('task')
    t.add_argument('--run-dir', type=Path, required=True)
    t.add_argument('--task-id', required=True)
    w = sub.add_parser('smoke-worker')
    w.add_argument('--run-dir', type=Path, required=True)
    r = sub.add_parser('report')
    r.add_argument('--run-dir', type=Path, required=True)
    args = parser.parse_args(argv)
    if args.command == 'preflight':
        return preflight(args)
    if args.command == 'run':
        return run_coordinator(args)
    if args.command == 'task':
        return run_one(args)
    if args.command == 'smoke-worker':
        print(json.dumps(sb.to_jsonable(smoke(args.run_dir))))
        return 0
    print(board_markdown(report(args.run_dir)))
    return 0


if __name__ == '__main__':
    sys.exit(main())
