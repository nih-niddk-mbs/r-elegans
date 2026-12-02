"""E139/E140: hop-separated route strengthening, greedy frequency descent on the global channel balances, then the real H1.2 start/stop and its validation.

Question (H1.2): E137 found that scaling the NaCl-to-RMDR chemical path x16 latches a stop after a 2 s cue; E138 found that this raises the baseline frequency to 2.1-2.2 Hz
(gate 1.62-1.98 Hz). E139 (hop-separated scaling) showed that the baseline frequency depends only on the later-hop (relay-to-RMDR) scale b (1.90, 1.96, 2.06, 2.17, 2.23 Hz at b = 1, 2,
4, 8, 16; independent of the hop-1 scale a and of the gain) but the stop needs a >= 16-64 AND b >= 8, so hop separation alone does not decouple them; a +-0.02 scan of
the global channel balances found non-monotonic responses (IRK and SHK1 raise the frequency on both sides of the base), so a linear slope correction cannot work.
  1  stop screen: hop-1 scale a (64, 256) x later-hop scale b (5, 6, 8, 10, 12) x chemical gain (1000, 3000); and single later edges scaled alone (4-32x) with a = 64, gain 1000;
     latched = S post >= 0.9, 40-50 s range <= 1e-4 rad, pre-cue range >= 0.03 rad; stop_ok = latched and the pre-cue gait gate passed
  1k greedy frequency descent (only if nothing is stop_ok): from up to four latched runs closest to 1.82 Hz, each round measures +-step (0.02, then 0.04 if stuck) on CCA1, EGL36, IRK,
     KCNL, NCA, SHK1 and SHL1 and takes the single change that lowers the frequency most while the stop stays latched; up to eight rounds per chain
  2  start route (real H1.2 90 s protocol) for the stops in band (or, if none, the two latched stops closest to the band, marked relaxed): diacetyl-to-RIVR / RIS paths with separate
     hop scales; 2b refines; 2c widens. Ranking: control_passed, then functional (rest windows at rest, active windows above the amplitude floor, frequency band ignored), then windows passed
  3  battery for strict (in-band) winners: repeat, long-rest, onset-shift, dose-low/high, redundant, neural-half, body-half, no-cue, chemical-blocked, stop-blocked, start-blocked, held-voltage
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
HOP1_SCALES = (64., 256.)
LATER_SCALES = (5., 6., 8., 10., 12.)
GAINS = (1000., 3000.)
EDGE_SCALES = (4., 8., 16., 32.)
EDGE_A = 64.
EDGE_GAIN = 1000.
KNOBS = ('CCA1', 'EGL36', 'IRK', 'KCNL', 'NCA', 'SHK1', 'SHL1')      # EGL19 +0.02 abolished the gait in E139, so it is not a descent knob
DESCENT_STEPS = (.02, .04)
MAX_DESCENT_ROUNDS = 8
MAX_CHAINS = 4
MIN_GAIN_HZ = .01
TARGET_HZ = gh.TARGET_HZ
REST_H12_WINDOW = (28., 38.)          # 6-16 s after the 2 s cue ends at 22 s: the H1.2 rest window (48-58 s) timing
START_TARGETS = ('RIVR', 'RIS')
START_A = (4., 16., 64.)
START_B = (1., 4., 16.)
WIDE_TARGETS = ('RIVR', 'RIS', 'RIAL', 'RMDR')
WIDE_A = (2., 8., 32., 128.)
WIDE_B = (1., 8.)
WIDE_GAIN_MULTS = (1., 3.)
TOP_STOPS = 4
RELAXED_STOPS = 2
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


def b_text(b):
    return 'v' + '-'.join('%g' % x for x in b) if isinstance(b, (list, tuple)) else '%g' % b


def cfg_tag(cfg):
    tag = 'a%gb%sg%g%s' % (cfg['a'], b_text(cfg['b']), cfg['gain'], knob_text(cfg.get('knobs') or {}))
    if cfg.get('start'):
        tag += '__%sa%gb%g' % (cfg['start']['target'], cfg['start']['a'], cfg['start']['b'])
    for extra in cfg.get('start_more') or []:
        tag += '+%sa%gb%g' % (extra['target'], extra['a'], extra['b'])
    if cfg.get('noise'):
        tag += '__n%g_%g_%d' % (cfg['noise']['sigma_edges'], cfg['noise']['sigma_dens'], cfg['noise']['seed'])
    return tag


def mk_cfg(a, b, gain, knobs=None, start=None, noise=None):
    clean = {k: r for k, r in ((k, round(float(v), 4)) for k, v in sorted((knobs or {}).items())) if r != 0.}
    b = [float(x) for x in b] if isinstance(b, (list, tuple)) else float(b)
    return dict(a=float(a), b=b, gain=float(gain), knobs=clean, start=start, noise=noise)


def groups_of(route, a, b):
    """Edge groups scaled together: hop 1 by a; the later hops by b (one scale for all, or a list with one scale per later edge)."""
    out = []
    if route['hop1'] and a != 1.:
        out.append(dict(edges=[list(e) for e in route['hop1']], scale=float(a)))
    scales = list(b) if isinstance(b, (list, tuple)) else [float(b)] * len(route['later'])
    if len(scales) != len(route['later']):
        raise ValueError('One later-edge scale per later edge required')
    out += [dict(edges=[list(e)], scale=float(x)) for e, x in zip(route['later'], scales) if x != 1.]
    return out


def make_row(stage, protocol, cfg, routes, save=False):
    groups = groups_of(routes['stop'], cfg['a'], cfg['b'])
    if cfg.get('start'):
        groups += groups_of(routes[cfg['start']['target']], cfg['start']['a'], cfg['start']['b'])
    for extra in cfg.get('start_more') or []:
        groups += groups_of(routes[extra['target']], extra['a'], extra['b'])
    task_id = ('P__' if protocol == 'probe' else 'H__') + cfg_tag(cfg) + ('' if protocol == 'probe' else '__' + protocol)
    return dict(id=task_id, kind='access', stage=stage, protocol=protocol, cfg=cfg, groups=groups, save=save, duration=0., windows={})


def edge_vectors(route, scale):
    n = len(route['later'])
    return [[scale if i == j else 1. for j in range(n)] for i in range(n)]


def stage1_rows(routes):
    rows = [make_row('1', 'probe', mk_cfg(a, b, g), routes) for a in HOP1_SCALES for b in LATER_SCALES for g in GAINS]
    for scale in EDGE_SCALES:
        rows += [make_row('1', 'probe', mk_cfg(EDGE_A, vec, EDGE_GAIN), routes) for vec in edge_vectors(routes['stop'], scale)]
    return rows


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
    return (cfg['a'], cfg['b'] if not isinstance(cfg['b'], list) else tuple(cfg['b']), cfg['gain'])


def valid_step(m):
    """A descent candidate must keep the stop latched and the baseline gait present (measured frequency)."""
    return bool(latched(m) and hz_of(m))


def seed_chains(rows, limit=MAX_CHAINS):
    """Latched runs closest to the target frequency, one per lineage, each starting a descent chain."""
    chains, seen = [], set()
    for r in closest(rows, 10 * limit):
        if lineage(r['cfg']) not in seen:
            seen.add(lineage(r['cfg']))
            chains.append(dict(cfg=r['cfg'], hz=hz_of(r['metrics']), step=0, done=False, found=False, history=[(cfg_tag(r['cfg']), round(hz_of(r['metrics']), 3))]))
        if len(chains) == limit:
            break
    return chains


def descent_rows(chain, routes):
    c, step = chain['cfg'], DESCENT_STEPS[chain['step']]
    out = []
    for name in KNOBS:
        for sign in (1, -1):
            knobs = dict(c['knobs'])
            knobs[name] = knobs.get(name, 0.) + sign * step
            out.append(make_row('1k', 'probe', mk_cfg(c['a'], c['b'], c['gain'], knobs, c.get('start'), c.get('noise')), routes))
    return out


def descent_update(chain, rows_by_id, routes):
    """Take the single measured change that lowers the frequency most (stop kept); in band means found; stuck steps up the step size, then ends the chain."""
    candidates = [rows_by_id.get(r['id']) for r in descent_rows(chain, routes)]
    valid = [r for r in candidates if r and valid_step(r['metrics'])]
    best = min(valid, key=lambda r: (hz_of(r['metrics']), r['id']), default=None)
    if best is not None and hz_of(best['metrics']) <= chain['hz'] - MIN_GAIN_HZ:
        chain.update(cfg=best['cfg'], hz=hz_of(best['metrics']), step=0)
        chain['history'].append((cfg_tag(best['cfg']), round(chain['hz'], 3)))
        if gh.stop_ok(best['metrics']):
            chain.update(done=True, found=True)
    elif chain['step'] + 1 < len(DESCENT_STEPS):
        chain['step'] += 1
    else:
        chain['done'] = True
    return chain


def select_stops(rows, count=TOP_STOPS):
    good = sorted((r for r in rows if gh.stop_ok(r['metrics'])), key=lambda r: (-gh.gait_margin(r['metrics']), r['cfg']['gain'], len(r['cfg']['knobs']), r['id']))
    return [r['cfg'] for r in good[:count]]


def relaxed_stops(rows, count=RELAXED_STOPS):
    """No latched stop is in the frequency band: the latched stops closest to it, to test the start route (their H1.2 runs cannot pass the band)."""
    return [r['cfg'] for r in closest(rows, 10 * count)][:count]


def functional(m):
    """Rest windows at rest and active windows above the amplitude floor with no long gaps; the frequency band is ignored."""
    return bool(m['safety_passed'] and all(w['passed'] for w in m['off']) and all(all(a >= f for a, f in zip(w['amplitudes'], w['amplitude_floor'])) and max(w['maximum_interpeak_gap_s']) <= 1. for w in m['on']))


def h12_key(record):
    m = ga.metrics_of(record)
    windows = sum(w['passed'] for w in m['on']) + sum(w['passed'] for w in m['off'])
    return (bool(m['control_passed']), functional(m), int(windows), -float(m['total']))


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
            rows.append((h12_key(r), r))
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

def diagnostic_duration(row, default):
    """Honor declared diagnostic time and reject scoring beyond the run."""
    duration = float(row.get('duration', default))
    if not np.isfinite(duration) or duration <= 0:
        raise ValueError('Diagnostic duration must be finite and positive')
    for name, bounds in row.get('windows', {}).items():
        a, b = map(float, bounds)
        if not (np.isfinite(a) and np.isfinite(b) and 0 <= a < b <= duration):
            raise ValueError(f'Scoring window {name} is outside diagnostic duration {duration}')
    return duration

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
    if row.get('sparse_offsets'):
        vector = np.zeros(jspec.size)
        for index, value in row['sparse_offsets']:
            vector[int(index)] = float(value)
        parts.append(vector)
    if parts:
        params = apply_joint_offsets(params, np.sum(parts, axis=0), jspec)
    checkpoint = {}
    if row.get('export_parameters'):
        from scripts.gait_parameter_checkpoint import export
        checkpoint = export(Path(run_dir)/'checkpoints'/(row['id']+'.npz'), params, run_ctx['fixed'], run_ctx['config'], ctx['params'], ctx['fixed'])
    if row.get('controller_group'):
        import jax.numpy as jnp
        group = bc.CONTROL_GROUPS[row['controller_group']]
        selected = [masks['ids'].index(n) for n in group]
        fixed = run_ctx['fixed']
        chemical = np.asarray(fixed.chemical_mask).copy(); chemical[:,selected] = False
        gap = np.asarray(fixed.gap_mask).copy(); gap[:,selected] = False; gap[selected,:] = False
        run_ctx = dict(run_ctx, fixed=fixed._replace(chemical_mask=jnp.asarray(chemical),gap_mask=jnp.asarray(gap)))
    settings = gh.CASE_SETTINGS.get(row['protocol'], {})
    gains = np.array(ctx['gains'], dtype=float)
    gains[0] = cfg['gain'] * settings.get('gain_mult', 1.)
    if row['protocol'] in ('probe', 'pulse'):
        world, duration, protocol = gc.make_world(dict(protocol='probe', channel=row.get('diagnostic_cue', 'NaCl')))
        duration = diagnostic_duration(row, duration)
    else:
        protocol = bc.case_protocol(row['protocol'])
        world, duration = bc.bath_schedule(protocol), protocol.duration
    run_ctx = dict(run_ctx, world=world)
    pulses = row.get('pulses') or []
    membrane = ga.make_probe(len(masks['ids']), pulses) if pulses else None
    trace = sb.make_run(run_ctx, settings.get('dt', .002), settings.get('brain', .1), 0., settings.get('held', False), diagnostic_membrane=membrane)(params, np.linspace(0, duration, 121), gains)
    record = dict(row, edges_flipped=int(flip.sum()), duration=duration)
    record.update(checkpoint)
    if row.get('drive_probe'):
        from scripts import evoked_drive as ed
        record['drive'] = ed.save_reduction(run_dir, row, trace, run_ctx, params, masks)
    if row.get('save'):
        (Path(run_dir)/'trajectories').mkdir(exist_ok=True)
        np.savez_compressed(Path(run_dir)/'trajectories'/f"{row['id']}.npz", dense_time_s=np.asarray(trace['dense_time_s']), dense_joints=np.asarray(trace['dense_joints']))
    if row['protocol'] == 'probe':
        metrics = gc.probe_metrics(trace, ga.make_gait_fn(run_ctx))
        metrics['suppression_transient'] = gr.transient_suppression(trace, metrics['pre_range_rad'])
        metrics['rest_h12_range_rad'] = gc.max_range(gc.window_trace(trace, REST_H12_WINDOW[0], REST_H12_WINDOW[1])['dense_joints'])
        record['metrics'] = metrics
    elif row['protocol'] == 'pulse':
        record['metrics'] = ga.trace_metrics(trace, {k: tuple(v) for k, v in row['windows'].items()}, duration, ga.make_gait_fn(run_ctx), tuple(row.get('gated', ('late',))))
        if row.get('record_pre_cue_hash'):
            t, q = np.asarray(trace['dense_time_s']), np.asarray(trace['dense_joints'])
            record['diagnostic_pre_cue_sha256'] = hashlib.sha256(np.ascontiguousarray(q[t < 20.]).tobytes()).hexdigest()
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
        descent = dict(rounds=0, chains=[])
        if not select_stops(rows):
            chains = seed_chains(rows)
            for round_no in range(MAX_DESCENT_ROUNDS):
                active = [c for c in chains if not c['done']]
                if not active or any(c['found'] for c in chains) or time.monotonic() >= allowance_end:
                    break
                run('1k', [row for c in active for row in descent_rows(c, routes)])
                by_id = {r['id']: r for r in probes()}
                for c in active:
                    descent_update(c, by_id, routes)
                descent['rounds'] = round_no + 1
            rows = probes()
            descent['chains'] = [dict(start=c['history'][0], end=c['history'][-1], found=c['found'], done=c['done'], steps=len(c['history']) - 1, history=c['history']) for c in chains]
        stops = select_stops(rows)
        relaxed = not stops
        if relaxed:
            stops = relaxed_stops(rows)
        finish('1', runs=len(rows), latched=sum(latched(r['metrics']) for r in rows), stop_ok=sum(gh.stop_ok(r['metrics']) for r in rows), descent=descent, relaxed=relaxed, selected=[cfg_tag(c) for c in stops],
               closest=[(cfg_tag(r['cfg']), round(hz_of(r['metrics']), 3)) for r in closest(rows, 5)])
        if not stops:
            decisions['errors'].append('no latched stop in stage 1; later stages not run')
            return decisions
        if relaxed:
            decisions['errors'].append('no stop in the frequency band: stage 2 ran on the latched stops closest to it (relaxed); stages 3-4 need a strict H1.2 pass')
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
        finish('2', candidates=len(cands), control_passed=[cfg_tag(r['cfg']) for r in winners], functional=[cfg_tag(r['cfg']) for r in cands if functional(ga.metrics_of(r))][:10], best=[(cfg_tag(r['cfg']), list(h12_key(r))) for r in cands[:5]])
        if not winners:
            decisions['errors'].append('no start/stop candidate passed the strict nominal H1.2 protocol; stages 3-4 not run')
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
    board = dict(experiment='E139-E140', decisions=decisions)
    board['stage1'] = [dict(tag=cfg_tag(r['cfg']), stage=records[r['id']]['stage'], stop_ok=gh.stop_ok(r['metrics']), latched=latched(r['metrics']), pre_gait=r['metrics']['gait_pre_passed'], hz=hz_of(r['metrics']),
                            pre_range=r['metrics']['pre_range_rad'], S_post=r['metrics']['suppression_post'], late_range=r['metrics']['late_range_rad'], margin=gh.gait_margin(r['metrics']))
                       for r in sorted(rows, key=lambda r: (not gh.stop_ok(r['metrics']), not latched(r['metrics']), r['id']))]
    board['h12'] = []
    for r in h12_candidates(records, require_start=False):
        m = ga.metrics_of(r)
        board['h12'].append(dict(tag=cfg_tag(r['cfg']), stage=r['stage'], control_passed=m['control_passed'], functional=functional(m), on_passed=[w['passed'] for w in m['on']], off_ranges=[w['maximum_raw_joint_range_rad'] for w in m['off']],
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
    for r in s:
        lines.append('| %s | %s | %s | %s | %s | %.2e | %.3f | %.1e | %.2f |' % (r['tag'], r['stage'], r['stop_ok'], r['latched'], '%.3f' % r['hz'] if r['hz'] else None, r['pre_range'], r['S_post'], r['late_range'], r['margin']))
    lines += ['', '## 2. real H1.2 90 s protocol (nominal): best first', '', '| config | stage | control passed | functional | on windows | rest range(s) | on Hz | loss |', '|---|---|---|---|---|---|---|---|']
    for r in board['h12'][:50]:
        lines.append('| %s | %s | %s | %s | %s | %s | %s | %.2f |' % (r['tag'], r['stage'], r['control_passed'], r['functional'], r['on_passed'], ['%.1e' % x for x in r['off_ranges']], r['on_hz'], r['total']))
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
    cfg = mk_cfg(64., edge_vectors(routes['stop'], 8.)[0], 1000., knobs=dict(NCA=.02, CCA1=-.02), start=dict(target='RIVR', a=16., b=4.))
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
    print(f"  steady rate {rate:.2f} s per simulated second; estimates on {workers} workers: stage 1 about {per(record['stage1_runs'], 50):.0f} min, frequency descent up to {per(MAX_CHAINS * len(KNOBS) * 2 * MAX_DESCENT_ROUNDS, 50):.0f} min, "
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
