"""E138: build and validate a cue-controlled stop/start on the polarity-compliant E071 gait platform (E134 base) by route strengthening.

Question (H1.2, the hard behavior gate): E137 showed that scaling the two-hop chemical path from NaCl to RMDR x16 makes a 2 s NaCl cue latch a stop, but
the baseline frequency rose to 2.1-2.2 Hz (outside the 1.62-1.98 Hz gate) and no start cue exists. Can the frequency be recentred with CCA1, can a
diacetyl route to RIVR, RIS, RIAL or RMDR restart the worm, and does the result pass the real H1.2 protocol and its validation battery?
  1  stop screen: NaCl-to-RMDR path scaled x6..x32 at chemical gains 100/300/1000 and CCA1 +0.02..-0.03 (2 s NaCl cue at 20 s, 50 s runs); stop_ok =
     pre-cue gait gate passed, post-cue range suppressed >= 90% and the 40-50 s range <= 1e-4 rad; near misses (stop latched, baseline amplitude intact, gait
     gate failed) get a frequency-corrected CCA1 refinement (round 1b)
  2  start route: for the best stops, scaling the diacetyl path to RIVR or RIS by x4/x16/x64 (and a stop-only reference), real H1.2 90 s protocol;
     2b refines the best start routes (scale and gain neighbours); 2c (only if nothing passed) widens the start search (RIAL, RMDR, more scales and gains)
  3  battery: the best H1.2 candidates on repeat, long-rest, onset-shift, dose-low/high, redundant, neural-half, body-half, and the negative controls
     (no-cue, chemical-blocked, stop-blocked, start-blocked, held-voltage); the controller-group causal tests are NOT run, so no qualification is claimed
  4  ensemble: the best candidates on sloppy-subspace perturbations (E134 noise levels) in the nominal H1.2 protocol
Nothing is trained. Gains of 100-1000 times the E071 value and x4-x64 route strengths are measurements of the drive needed, not physiological values.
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
from scripts import gait_route as gr
from scripts import gait_sensitivity as gs

REPO = sb.REPO
REST = gc.REST_RANGE_RAD
STOP_SCALES = (6., 8., 12., 16., 24., 32.)
STOP_GAINS = (100., 300., 1000.)
CCA1_GRID = (.02, .01, 0., -.01, -.02, -.03)
START_TARGETS = ('RIVR', 'RIS')
START_SCALES = (4., 16., 64.)
WIDE_TARGETS = ('RIVR', 'RIS', 'RIAL', 'RMDR')
WIDE_SCALES = (2., 8., 32., 128.)
WIDE_GAIN_MULTS = (1., 3.)
TOP_STOPS = 6
TOP_START_REFINE = 3
TOP_CANDIDATES = 4
TOP_ENSEMBLE = 2
NEAR_MISS_LIMIT = 10
NOISE_LEVELS = ((.02, .05), (.05, .10))
NOISE_SEEDS = 12
HZ_PER_CCA1_UNIT = 8.                  # about 0.08 Hz per 0.01 of CCA1 log shift (E134 line search, 1.63 -> 1.79 Hz over 0 -> +0.02)
TARGET_HZ = 1.82
POSITIVE = ('nominal', 'repeat', 'long-rest', 'onset-shift', 'dose-low', 'dose-high', 'redundant', 'neural-half', 'body-half')
NEGATIVE = ('no-cue', 'chemical-blocked', 'stop-blocked', 'start-blocked', 'held-voltage')
BATTERY = POSITIVE[1:] + NEGATIVE
CASE_SETTINGS = {'neural-half': dict(brain=.05), 'body-half': dict(dt=.001), 'held-voltage': dict(held=True), 'chemical-blocked': dict(gain_mult=0.)}


# ---------------------------------------------------------------- pure helpers: configurations and ids

def cfg_tag(cfg):
    tag = 's%gg%gc%+.4f' % (cfg['stop_scale'], cfg['gain'], cfg['cca1'])
    if cfg.get('start'):
        tag += '__%sx%g' % (cfg['start']['target'], cfg['start']['scale'])
    if cfg.get('noise'):
        tag += '__n%g_%g_%d' % (cfg['noise']['sigma_edges'], cfg['noise']['sigma_dens'], cfg['noise']['seed'])
    return tag


def make_row(stage, protocol, cfg, routes, save=False):
    start_edges = routes[cfg['start']['target']]['edges'] if cfg.get('start') else []
    task_id = ('P__' if protocol == 'probe' else 'H__') + cfg_tag(cfg) + ('' if protocol == 'probe' else '__' + protocol)
    return dict(id=task_id, kind='access', stage=stage, protocol=protocol, cfg=cfg, stop_edges=[list(e) for e in routes['stop']['edges']],
                start_edges=[list(e) for e in start_edges], save=save, duration=0., windows={})


def stop_cfg(scale, gain, cca1, start=None, noise=None):
    return dict(stop_scale=float(scale), gain=float(gain), cca1=round(float(cca1), 4), start=start, noise=noise)


def stage1_rows(routes):
    return [make_row('1', 'probe', stop_cfg(s, g, c), routes) for s in STOP_SCALES for g in STOP_GAINS for c in CCA1_GRID]


def probe_metrics_of(record):
    return ga.metrics_of(record)


def stop_ok(m):
    return bool(m and m.get('gait_pre_passed') and m['suppression_post'] >= .9 and m['late_range_rad'] <= REST)


def near_miss(m):
    hz = (m.get('gait_pre') or {}).get('median_hz') if m else None
    return bool(m and not m.get('gait_pre_passed') and hz and m['late_range_rad'] <= REST and m['suppression_post'] >= .9 and m['pre_range_rad'] >= .03)


def gait_margin(m):
    g = m['gait_pre']
    hz = g.get('median_hz')
    cycles = g.get('min_cycles_rad') or [0.]
    if not hz:
        return -9.
    return min((hz - 1.62) / .10, (1.98 - hz) / .10, (min(cycles) - .003) / .0015, 2.)


def stage1_results(records):
    rows = []
    for task_id, r in records.items():
        m = probe_metrics_of(r)
        if task_id.startswith('P__') and m:
            rows.append(dict(id=task_id, cfg=r['cfg'], metrics=m))
    return rows


def refinement_rows(rows, routes, limit=NEAR_MISS_LIMIT):
    """Frequency-corrected CCA1 values for stop runs that latched with intact amplitude but failed the gait gate on frequency."""
    misses = sorted((r for r in rows if near_miss(r['metrics'])), key=lambda r: abs(r['metrics']['gait_pre']['median_hz'] - TARGET_HZ))[:limit]
    seen = {r['id'] for r in rows}
    out = []
    for r in misses:
        c = r['cfg']
        estimate = c['cca1'] + (TARGET_HZ - r['metrics']['gait_pre']['median_hz']) / HZ_PER_CCA1_UNIT
        for delta in (0., -.005, .005):
            cfg = stop_cfg(c['stop_scale'], c['gain'], round(estimate / .0025) * .0025 + delta)
            row = make_row('1b', 'probe', cfg, routes)
            if row['id'] not in seen:
                seen.add(row['id'])
                out.append(row)
    return out


def select_stops(rows, count=TOP_STOPS):
    good = sorted((r for r in rows if stop_ok(r['metrics'])), key=lambda r: (-gait_margin(r['metrics']), r['cfg']['gain'], r['cfg']['stop_scale'], r['id']))
    return [r['cfg'] for r in good[:count]]


def stage2_rows(stops, routes):
    out = []
    for cfg in stops:
        out.append(make_row('2', 'nominal', cfg, routes, save=True))
        for target in START_TARGETS:
            if target in routes and routes[target]:
                for scale in START_SCALES:
                    out.append(make_row('2', 'nominal', dict(cfg, start=dict(target=target, scale=scale)), routes, save=True))
    return out


def h12_metrics(record):
    return ga.metrics_of(record)


def h12_key(record):
    m = h12_metrics(record)
    windows = sum(w['passed'] for w in m['on']) + sum(w['passed'] for w in m['off'])
    return (bool(m['control_passed']), int(windows), -float(m['total']))


def h12_candidates(records, require_start=True):
    """Nominal H1.2 runs, best first (control passed, then windows passed, then loss); optionally only configurations with a start route."""
    rows = []
    for task_id, r in records.items():
        if task_id.startswith('H__') and task_id.endswith('__nominal') and h12_metrics(r) and not r['cfg'].get('noise') and (r['cfg'].get('start') or not require_start):
            rows.append((h12_key(r), r))
    rows.sort(key=lambda x: (x[0], x[1]['id']), reverse=True)
    return [r for _, r in rows]


def refine_start_rows(candidates, routes, count=TOP_START_REFINE):
    out, seen = [], set()
    for r in candidates[:count]:
        c = r['cfg']
        s = c['start']
        neighbours = [dict(c, start=dict(s, scale=round(s['scale'] * f, 3))) for f in (.5, .71, 1.41, 2.)] + [dict(c, gain=c['gain'] * f) for f in (.5, 2.)]
        for cfg in neighbours:
            row = make_row('2b', 'nominal', cfg, routes, save=True)
            if row['id'] not in seen and not any(row['id'] == x['id'] for x in candidates):
                seen.add(row['id'])
                out.append(row)
    return out


def wide_rows(stops, routes):
    out = []
    for cfg in stops[:2]:
        for target in WIDE_TARGETS:
            if routes.get(target):
                for scale in WIDE_SCALES:
                    for mult in WIDE_GAIN_MULTS:
                        out.append(make_row('2c', 'nominal', dict(cfg, gain=cfg['gain'] * mult, start=dict(target=target, scale=scale)), routes, save=True))
    return out


def passing(records):
    return [r for r in h12_candidates(records) if h12_metrics(r)['control_passed']]


def battery_rows(candidates, routes):
    return [make_row('3', case, r['cfg'], routes, save=False) for r in candidates for case in BATTERY]


def ensemble_rows(candidates, routes):
    out = []
    for r in candidates:
        for sigma_edges, sigma_dens in NOISE_LEVELS:
            for seed in range(101, 101 + NOISE_SEEDS):
                out.append(make_row('4', 'nominal', dict(r['cfg'], noise=dict(sigma_edges=sigma_edges, sigma_dens=sigma_dens, seed=seed)), routes))
    return out


def battery_verdict(records, cfg, tag=None):
    """Positive cases pass, negative controls fail, cue specificity by pre-cue identity; controller-group causal tests are not run."""
    tag = tag or cfg_tag(cfg)
    get = lambda case: records.get(f'H__{tag}__{case}')
    missing = [c for c in POSITIVE + NEGATIVE if not h12_metrics(get(c))]
    if missing:
        return dict(complete=False, missing=missing)
    nominal = get('nominal')
    positives = {c: bool(h12_metrics(get(c))['control_passed']) for c in POSITIVE}
    negatives = {c: not h12_metrics(get(c))['control_passed'] for c in NEGATIVE}
    specificity = {}
    for case in ('no-cue', 'stop-blocked'):
        r = get(case)
        m = h12_metrics(r)
        specificity[case] = bool(m['initial_movement_passed'] and r.get('pre_cue_joints_sha256') == nominal.get('pre_cue_joints_sha256') and all(w['maximum_raw_joint_range_rad'] >= .003 for w in m['off']))
    m = h12_metrics(get('chemical-blocked'))
    specificity['chemical-blocked'] = bool(m['initial_movement_passed'] and all(w['maximum_raw_joint_range_rad'] >= .003 for w in m['off']))
    r = get('start-blocked')
    m = h12_metrics(r)
    specificity['start-blocked'] = bool(m['initial_movement_passed'] and r.get('pre_start_joints_sha256') == nominal.get('pre_start_joints_sha256')
                                        and all(w['passed'] for w in m['off']) and all(w['maximum_raw_joint_range_rad'] <= REST for w in m['on'][1:]))
    return dict(complete=True, positives=positives, negatives=negatives, specificity=specificity, all_positive=all(positives.values()), all_negative=all(negatives.values()),
                all_specific=all(specificity.values()), battery_passed=bool(all(positives.values()) and all(negatives.values()) and all(specificity.values())),
                not_run='controller-group causal tests (CONTROL_GROUPS), so this is not a qualification')


def ensemble_summary(records, cfg, tag=None):
    tag = tag or cfg_tag(cfg)
    out = {}
    for sigma_edges, sigma_dens in NOISE_LEVELS:
        runs = [r for i, r in records.items() if i.startswith(f'H__{tag}__n{sigma_edges:g}_{sigma_dens:g}_') and i.endswith('__nominal') and h12_metrics(r)]
        out[f'{sigma_edges:g}/{sigma_dens:g}'] = dict(runs=len(runs), control_passed=sum(bool(h12_metrics(r)['control_passed']) for r in runs),
                                                      rest_passed=sum(all(w['passed'] for w in h12_metrics(r)['off']) for r in runs))
    return out


# ---------------------------------------------------------------- worker (JAX)

def run_task(run_dir, row):
    started = time.monotonic()
    from r_elegans import behavior_control as bc
    from r_elegans.brain.joint_autonomous_fit import apply_joint_offsets
    cfg = row['cfg']
    ctx, jspec, masks = gs.worker_context(run_dir)
    _, sign, reversal, contra, determined = ge.polarity_arrays(run_dir)
    spec = dict(gc.load_base_spec(), cca1=cfg['cca1'])
    if cfg.get('noise'):
        spec['noise'] = cfg['noise']
    run_ctx, params, flip = ge.build_spec_context(ctx, dict(spec=spec), masks, sign, reversal, contra, jspec)
    offsets = gr.edge_offsets(masks, row['stop_edges'], math.log(cfg['stop_scale'])) if row['stop_edges'] else 0.
    if row['start_edges']:
        offsets = offsets + gr.edge_offsets(masks, row['start_edges'], math.log(cfg['start']['scale']))
    if np.ndim(offsets):
        params = apply_joint_offsets(params, offsets, jspec)
    settings = CASE_SETTINGS.get(row['protocol'], {})
    gains = np.array(ctx['gains'], dtype=float)
    gains[0] = cfg['gain'] * settings.get('gain_mult', 1.)
    record = dict(row, edges_flipped=int(flip.sum()))
    if row['protocol'] == 'probe':
        world, duration, protocol = gc.make_world(dict(protocol='probe', channel='NaCl'))
    else:
        protocol = bc.case_protocol(row['protocol'])
        world, duration = bc.bath_schedule(protocol), protocol.duration
    run_ctx = dict(run_ctx, world=world)
    trace = sb.make_run(run_ctx, settings.get('dt', .002), settings.get('brain', .1), 0., settings.get('held', False))(params, np.linspace(0, duration, 121), gains)
    record['duration'] = duration
    if row.get('save'):
        (Path(run_dir)/'trajectories').mkdir(exist_ok=True)
        np.savez_compressed(Path(run_dir)/'trajectories'/f"{row['id']}.npz", dense_time_s=np.asarray(trace['dense_time_s']), dense_joints=np.asarray(trace['dense_joints']))
    if protocol is None or row['protocol'] == 'probe':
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

def build_routes(masks):
    routes = dict(stop=gr.path_edges(masks, 'ASE', 'RMDR'))
    for target in WIDE_TARGETS:
        routes[target] = gr.path_edges(masks, 'AWA', target)
    if routes['stop'] is None:
        raise ValueError('No chemical path from ASE to RMDR')
    return routes


def batch(run_dir, rows, cpu, allowance_end, retry_errors, started):
    ge.write_tasks(run_dir, rows)
    return gs.execute(run_dir, rows, 'scripts.gait_h12', cpu, allowance_end, retry_errors, started)


def run_stages(run_dir, masks, cpu, allowance_end, started, retry_errors):
    run_dir = Path(run_dir)
    routes = build_routes(masks)
    decisions = dict(stages={}, errors=[], routes={k: (v and dict(hops=v['hops'], edges=len(v['edges']))) for k, v in routes.items()})

    def finish(stage, **info):
        decisions['stages'][stage] = info
        sb.write_json(run_dir/'decisions.json', decisions)

    def run(stage, rows):
        state = batch(run_dir, rows, cpu, allowance_end, retry_errors, started)
        if state['abort_reason']:
            raise RuntimeError(f'aborted in stage {stage}: {state["abort_reason"]}')
        return state
    try:
        run('1', stage1_rows(routes))
        rows = stage1_results(ge.load_records(run_dir))
        extra = refinement_rows(rows, routes)
        if extra:
            run('1b', extra)
            rows = stage1_results(ge.load_records(run_dir))
        stops = select_stops(rows)
        finish('1', runs=len(rows), stop_ok=sum(stop_ok(r['metrics']) for r in rows), near_miss=sum(near_miss(r['metrics']) for r in rows), selected=[cfg_tag(c) for c in stops])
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
        cands = h12_candidates(records)
        winners = passing(records)
        finish('2', candidates=len(cands), control_passed=[cfg_tag(r['cfg']) for r in winners], best=[(cfg_tag(r['cfg']), list(h12_key(r))) for r in cands[:5]])
        if not winners:
            decisions['errors'].append('no start/stop candidate passed the nominal H1.2 protocol; stages 3-4 not run')
            return decisions
        chosen = winners[:TOP_CANDIDATES]
        run('3', battery_rows(chosen, routes))
        records = ge.load_records(run_dir)
        verdicts = {cfg_tag(r['cfg']): battery_verdict(records, r['cfg']) for r in chosen}
        finish('3', verdicts={k: dict(complete=v.get('complete'), battery_passed=v.get('battery_passed'), missing=v.get('missing')) for k, v in verdicts.items()})
        good = [r for r in chosen if verdicts[cfg_tag(r['cfg'])].get('battery_passed')] or chosen
        run('4', ensemble_rows(good[:TOP_ENSEMBLE], routes))
        records = ge.load_records(run_dir)
        finish('4', ensembles={cfg_tag(r['cfg']): ensemble_summary(records, r['cfg']) for r in good[:TOP_ENSEMBLE]})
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
    rows = stage1_results(records)
    board = dict(experiment='E138', decisions=decisions)
    board['stage1'] = [dict(tag=cfg_tag(r['cfg']), stop_ok=stop_ok(r['metrics']), near_miss=near_miss(r['metrics']), pre_gait=r['metrics']['gait_pre_passed'], hz=(r['metrics']['gait_pre'] or {}).get('median_hz'),
                            pre_range=r['metrics']['pre_range_rad'], S_post=r['metrics']['suppression_post'], late_range=r['metrics']['late_range_rad'], margin=gait_margin(r['metrics']))
                       for r in sorted(rows, key=lambda r: (not stop_ok(r['metrics']), not near_miss(r['metrics']), r['id']))]
    cands = h12_candidates(records, require_start=False)
    board['h12'] = []
    for r in cands:
        m = h12_metrics(r)
        board['h12'].append(dict(tag=cfg_tag(r['cfg']), stage=r['stage'], control_passed=m['control_passed'], on_passed=[w['passed'] for w in m['on']], off_ranges=[w['maximum_raw_joint_range_rad'] for w in m['off']],
                                 on_hz=[w['frequency_hz'] for w in m['on']], total=m['total'], latencies=m['transition_latencies'], swimming_passed=m['swimming_passed']))
    winners = passing(records)
    board['batteries'] = {cfg_tag(r['cfg']): battery_verdict(records, r['cfg']) for r in winners[:TOP_CANDIDATES]}
    board['ensembles'] = {cfg_tag(r['cfg']): ensemble_summary(records, r['cfg']) for r in winners[:TOP_CANDIDATES]}
    board['errors'] = [dict(id=r['id'], error=str(r.get('error'))[:200]) for r in (json.loads(p.read_text()) for p in sorted((run_dir/'results').glob('*.json'))) if r.get('status') != 'ok']
    return board


def board_markdown(board):
    s = board['stage1']
    lines = ['## 1. stop screen (NaCl-to-RMDR path scaling; stop_ok = pre-cue gait gate passed, S post >= 0.9, 40-50 s range <= 1e-4 rad)', '',
             'runs %d; stop_ok %d; near misses (latched but gait gate failed) %d' % (len(s), sum(r['stop_ok'] for r in s), sum(r['near_miss'] for r in s)), '',
             '| run | stop_ok | near miss | pre-cue Hz | pre range | S post | late range | margin |', '|---|---|---|---|---|---|---|---|']
    for r in s[:40]:
        lines.append('| %s | %s | %s | %s | %.2e | %.3f | %.1e | %.2f |' % (r['tag'], r['stop_ok'], r['near_miss'], '%.3f' % r['hz'] if r['hz'] else None, r['pre_range'], r['S_post'], r['late_range'], r['margin']))
    lines += ['', '## 2. real H1.2 90 s protocol (nominal): best first', '', '| config | stage | control passed | on windows | rest range(s) | on Hz | loss |', '|---|---|---|---|---|---|---|']
    for r in board['h12'][:40]:
        lines.append('| %s | %s | %s | %s | %s | %s | %.2f |' % (r['tag'], r['stage'], r['control_passed'], r['on_passed'], ['%.1e' % x for x in r['off_ranges']], r['on_hz'], r['total']))
    lines += ['', '## 3. validation battery (controller-group causal tests not run)', '']
    for tag, v in board['batteries'].items():
        lines.append('- %s: %s' % (tag, json.dumps(v)))
    lines += ['', '## 4. sloppy-subspace ensembles (nominal H1.2)', '']
    for tag, v in board['ensembles'].items():
        lines.append('- %s: %s' % (tag, json.dumps(v)))
    if board['decisions'].get('errors'):
        lines += ['', 'stage errors: ' + '; '.join(board['decisions']['errors'])]
    lines += ['', 'decisions: %s' % json.dumps(board['decisions'].get('stages', {})), '', 'task errors: %d' % len(board['errors'])]
    return '\n'.join(lines) + '\n'


def report(run_dir):
    board = build_board(run_dir)
    sb.write_json(Path(run_dir)/'h12.json', board)
    (Path(run_dir)/'h12.md').write_text(board_markdown(board))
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
    print(json.dumps(dict(finished=True, report=str(run_dir/'h12.md'))), flush=True)
    return 0


def smoke(run_dir):
    from r_elegans import behavior_control as bc
    ctx, jspec, masks = gs.worker_context(run_dir)
    routes = build_routes(masks)
    cfg = stop_cfg(16., 1000., 0., start=dict(target='RIVR', scale=16.))
    out = []
    for protocol in ('probe', 'nominal'):
        row = make_row('smoke', protocol, cfg, routes)
        out.append(row)
    timings = []
    from r_elegans.brain.joint_autonomous_fit import apply_joint_offsets
    _, sign, reversal, contra, determined = ge.polarity_arrays(run_dir)
    run_ctx, params, flip = ge.build_spec_context(ctx, dict(spec=gc.load_base_spec()), masks, sign, reversal, contra, jspec)
    offsets = gr.edge_offsets(masks, routes['stop']['edges'], math.log(16.)) + gr.edge_offsets(masks, routes['RIVR']['edges'], math.log(16.))
    params = apply_joint_offsets(params, offsets, jspec)
    world = bc.bath_schedule(bc.case_protocol('nominal'))
    run_ctx = dict(run_ctx, world=world)
    gains = np.array(ctx['gains'], dtype=float)
    gains[0] = 1000.
    for seconds in (3., 6.):
        t0 = time.monotonic()
        trace = sb.make_run(run_ctx, .002, .1, 0., False)(params, np.linspace(0, seconds, 121), gains)
        timings.append(dict(seconds=seconds, wall_seconds=time.monotonic() - t0, finite=bool(np.isfinite(np.asarray(trace['dense_joints'])).all())))
    return dict(routes={k: dict(hops=v['hops'], edges=len(v['edges'])) for k, v in routes.items() if v}, timings=timings, stage1_runs=len(stage1_rows(routes)))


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
    result = subprocess.run([sys.executable, '-u', '-m', 'scripts.gait_h12', 'smoke-worker', '--run-dir', str(run_dir)], cwd=REPO, env=sb.worker_environment(), capture_output=True, text=True)
    if result.returncode != 0:
        print('FAIL smoke:', (result.stdout + result.stderr)[-1500:])
        return 1
    record = json.loads(result.stdout.strip().splitlines()[-1])
    timed = record['timings'][-1]
    rate = timed['wall_seconds'] / timed['seconds']
    workers = len(sb.cpu_groups(args.workers))
    stage1 = record['stage1_runs'] * 50. * rate / 60 / workers
    stage2 = TOP_STOPS * (1 + len(START_TARGETS) * len(START_SCALES)) * 90. * rate / 60 / workers
    stage3 = TOP_CANDIDATES * len(BATTERY) * 130. * rate / 60 / workers
    stage4 = TOP_ENSEMBLE * len(NOISE_LEVELS) * NOISE_SEEDS * 90. * rate / 60 / workers
    print('  chemical paths (hops, edges):', json.dumps(record['routes']))
    print(f"  smoke: 3 s run {record['timings'][0]['wall_seconds']:.0f} s, 6 s run {timed['wall_seconds']:.0f} s, finite {all(t['finite'] for t in record['timings'])}")
    print(f'  steady rate {rate:.2f} s per simulated second; estimates on {workers} workers: stage 1 about {stage1:.0f} min (plus refinement), stage 2 about {stage2:.0f} min (plus 2b/2c), '
          f'stage 3 up to {stage3:.0f} min, stage 4 up to {stage4:.0f} min')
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
            p.add_argument('--allowance-minutes', type=float, default=170.)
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
