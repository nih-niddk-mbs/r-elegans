"""E137: verify the E136 stop/start pair and test whether strengthening the connectome route lets a sensory cue reach it.

Question (H1.2): (1) Is the RIS/RIVR restart of an RMDR-latched rest real? E136 saw the original oscillation return, but the gait gate failed on a
6 s window and no trajectory was kept. Here the gate is also applied to a sham run in the same window and to a 10 s window, trajectories are
saved, and stop strengths (1, 0.1, 0.03 nS), stop and start durations (8 s or 2 s, the H1.2 pulse length), and start sites and strengths
(RIS/RIVR excitation 0.1-1 nS, RMDR inhibition 0.01-0.1 nS) are varied. (2) Can a 2 s sensory cue deliver the drive? For each cue (diacetyl via AWA,
benzaldehyde via AWC, NaCl via ASE) and each target (RMDR, RIS, RIVR, RIAL) the chemical edges on the shortest chemical paths from the sensory
neurons to the target are scaled together (x4, x16, x64) at chemical gains 100 and 1000, with unscaled references. A transient measure (the
minimum 2 s joint range in 20-38 s) is reported besides E135's 30-40 s window, which could not see a short dip.
Nothing is trained. Probes in (1) are imposed conductances (diagnostics, not sensory cues); (2) uses the real sensory transduction.
Sub-commands: preflight, run, task, smoke-worker, report.
"""
import argparse
from collections import deque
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
from scripts import gait_sensitivity as gs

REPO = sb.REPO
COMBO = dict(duration=54., stop_onset=10., start_onset=30., windows=dict(pre=(6., 10.), rest=(24., 30.), restart=(38., 44.), late=(44., 54.)), gated=('restart', 'late'))
STOP_SITE = 'RMDR'
STOPS = ((1., 8.), (1., 2.), (.1, 8.), (.1, 2.), (.03, 8.), (.03, 2.))                 # (nS, seconds), excitatory on RMDR
STARTS = (('RIS', 'excite', .3, 6.), ('RIS', 'excite', .3, 2.), ('RIVR', 'excite', .3, 6.), ('RIVR', 'excite', .3, 2.),
          ('RIS', 'excite', .1, 6.), ('RIS', 'excite', 1., 6.), ('RIVR', 'excite', .1, 6.), ('RIVR', 'excite', 1., 6.),
          ('RMDR', 'inhibit', .1, 6.), ('RMDR', 'inhibit', .1, 2.), ('RMDR', 'inhibit', .01, 6.), ('RMDR', 'inhibit', .01, 2.))
CUE_SOURCES = dict(diacetyl='AWA', benzaldehyde='AWC', NaCl='ASE')
TARGETS = ('RMDR', 'RIS', 'RIVR', 'RIAL')
ROUTE_SCALES = (math.log(4.), math.log(16.), math.log(64.))
ROUTE_GAINS = (100., 1000.)
MAX_PATH_HOPS = 4
TRANSIENT_SCAN = (20., 38.)
TRANSIENT_WIDTH = 2.
REST_RANGE_RAD = gc.REST_RANGE_RAD


# ---------------------------------------------------------------- pure helpers

def combo_id(stop, start):
    tag = f'stop{stop[0]:g}nS{stop[1]:g}s'
    return f'V__{tag}__noY' if start is None else f'V__{tag}__{start[0]}_{start[1]}{start[2]:g}nS{start[3]:g}s'


def combo_tasks(ids):
    index = ids.index
    tasks = [ga.access_task('V__sham', 'V', 'combo', [], COMBO['duration'], COMBO['windows'])]
    for stop in STOPS:
        stop_pulse = ga.pulse(index(STOP_SITE), STOP_SITE, 'excite', stop[0], COMBO['stop_onset'], COMBO['stop_onset'] + stop[1])
        for start in (None,) + STARTS:
            pulses = [stop_pulse] + ([] if start is None else [ga.pulse(index(start[0]), start[0], start[1], start[2], COMBO['start_onset'], COMBO['start_onset'] + start[3])])
            tasks.append(dict(ga.access_task(combo_id(stop, start), 'V', 'combo', pulses, COMBO['duration'], COMBO['windows']), gated=list(COMBO['gated']), save=True))
    tasks[0].update(gated=list(COMBO['gated']), save=True)
    return tasks


def combo_table(records):
    """Verification of stop/start combinations: rest, stop-only persistence, restart on short and long windows; sham-gate control."""
    sham = ga.metrics_of(records.get('V__sham'))
    rows = []
    for task_id, r in sorted(records.items()):
        m = ga.metrics_of(r)
        if not task_id.startswith('V__') or task_id == 'V__sham' or not m:
            continue
        rng = m['ranges_rad']
        stop_pulse = r['pulses'][0]
        start_pulse = r['pulses'][1] if len(r['pulses']) > 1 else None
        rows.append(dict(id=task_id, stop_nS=stop_pulse['strength_nS'], stop_s=stop_pulse['offset_s'] - stop_pulse['onset_s'],
                         start=None if start_pulse is None else '%s %s %g nS %g s' % (start_pulse['name'], start_pulse['polarity'], start_pulse['strength_nS'], start_pulse['offset_s'] - start_pulse['onset_s']),
                         pre_range_rad=rng['pre'], rest_range_rad=rng['rest'], restart_range_rad=rng['restart'], late_range_rad=rng['late'],
                         gait_restart=bool(m.get('gait_restart', {}).get('passed')), gait_late=bool(m.get('gait_late', {}).get('passed')),
                         late_median_hz=m.get('gait_late', {}).get('median_hz'), finite=m.get('finite', True)))
    stop_only = {(r['stop_nS'], r['stop_s']): r for r in rows if r['start'] is None}
    for r in rows:
        control = stop_only.get((r['stop_nS'], r['stop_s']))
        r['stop_holds'] = bool(control and control['late_range_rad'] <= REST_RANGE_RAD)
        r['rest_ok'] = bool(r['rest_range_rad'] <= REST_RANGE_RAD)
        # the original oscillation is back: late-window gate passes and the range is at least 80% of the pre-stop range
        r['restarted'] = bool(r['start'] and r['gait_late'] and r['late_range_rad'] >= .8 * r['pre_range_rad'] and r['finite'])
        r['controllable'] = bool(r['restarted'] and r['stop_holds'] and r['rest_ok'])
    sham_gate = dict(restart=bool(sham.get('gait_restart', {}).get('passed')), late=bool(sham.get('gait_late', {}).get('passed')),
                     restart_range_rad=sham.get('ranges_rad', {}).get('restart'), late_range_rad=sham.get('ranges_rad', {}).get('late')) if sham else None
    return rows, sham_gate


def edge_offsets(masks, edges, delta):
    """Joint-fit offset vector scaling the listed chemical edges [(post, pre), ...] by exp(delta)."""
    ei = np.nonzero(masks['chemical'])
    lookup = {(int(p), int(q)): k for k, (p, q) in enumerate(zip(*ei))}
    b = np.zeros(ei[0].size)
    for post, pre in edges:
        b[lookup[(int(post), int(pre))]] = delta
    return np.concatenate([np.zeros(int(np.asarray(masks['channels']).sum())), b, np.zeros(int(np.triu(np.asarray(masks['gap']), 1).sum()))])


def bfs(adjacency, sources):
    dist = {s: 0 for s in sources}
    queue = deque(dist)
    while queue:
        u = queue.popleft()
        for v in adjacency[u]:
            if v not in dist:
                dist[v] = dist[u] + 1
                queue.append(v)
    return dist


def path_edges(masks, source_prefix, target_name, max_hops=MAX_PATH_HOPS):
    """Chemical edges (post, pre) lying on a shortest chemical path from the neurons whose name starts with source_prefix to the target."""
    ids = masks['ids']
    chem = np.asarray(masks['chemical'], bool)                 # [post, pre]
    n = len(ids)
    forward = [set(np.nonzero(chem[:, u])[0].tolist()) for u in range(n)]
    backward = [set(np.nonzero(chem[v, :])[0].tolist()) for v in range(n)]
    sources = [i for i, name in enumerate(ids) if name.startswith(source_prefix)]
    target = ids.index(target_name)
    d_s = bfs(forward, sources)
    if target not in d_s or d_s[target] > max_hops or d_s[target] == 0:
        return None
    d_t = bfs(backward, [target])
    total = d_s[target]
    edges = [(v, u) for u in d_s for v in forward[u] if v in d_t and d_s[u] + 1 + d_t[v] == total]
    return dict(hops=total, edges=sorted(set(edges)))


def transient_suppression(trace, pre_range, scan=TRANSIENT_SCAN, width=TRANSIENT_WIDTH):
    t = np.asarray(trace['dense_time_s'])
    q = np.asarray(trace['dense_joints'])
    best = None
    for start in np.arange(scan[0], scan[1] - width + 1e-9, .25):
        r = gc.max_range(q[(t >= start - 1e-12) & (t < start + width - 1e-12)])
        best = r if best is None else min(best, r)
    return float(min(1., max(-1., 1. - best / max(pre_range, 1e-12))))


def route_id(cue, target, gain, log_scale):
    return f'T__{cue}__ref__g{gain:g}' if not log_scale else f'T__{cue}__{target}__g{gain:g}__x{round(math.exp(log_scale)):d}'


def route_row(cue, target, gain, edges, log_scale):
    return dict(id=route_id(cue, target, gain, log_scale), kind='access', stage='T', protocol='route', channel=cue, gain0=gain, target=target if log_scale else None,
                edges=[list(e) for e in edges], log_scale=log_scale, duration=gc.DURATION, windows={})


def route_tasks(masks):
    tasks = [route_row(cue, None, gain, [], 0.) for cue in CUE_SOURCES for gain in ROUTE_GAINS]      # unscaled references, once per cue and gain
    paths = {}
    for cue, source in CUE_SOURCES.items():
        for target in TARGETS:
            path = path_edges(masks, source, target)
            paths[f'{cue}>{target}'] = None if path is None else dict(hops=path['hops'], edges=len(path['edges']))
            if path is not None:
                tasks += [route_row(cue, target, gain, path['edges'], log_scale) for gain in ROUTE_GAINS for log_scale in ROUTE_SCALES]
    return tasks, paths


def route_table(records):
    rows = []
    for task_id, r in sorted(records.items()):
        m = ga.metrics_of(r)
        if task_id.startswith('T__') and m:
            rows.append(dict(id=task_id, cue=r['channel'], target=r['target'], gain=r['gain0'], scale=round(math.exp(r['log_scale'])), edges=len(r['edges']),
                             S_post=m['suppression_post'], S_late=m['suppression_late'], S_transient=m['suppression_transient'], gait_pre=m['gait_pre_passed'],
                             pre_range_rad=m['pre_range_rad']))
    return rows


# ---------------------------------------------------------------- worker (JAX)

def route_task(run_dir, row):
    started = time.monotonic()
    ctx, jspec, masks = gs.worker_context(run_dir)
    _, sign, reversal, contra, determined = ge.polarity_arrays(run_dir)
    run_ctx, params, flip = ge.build_spec_context(ctx, dict(spec=gc.load_base_spec()), masks, sign, reversal, contra, jspec)
    if row['edges']:
        from r_elegans.brain.joint_autonomous_fit import apply_joint_offsets
        params = apply_joint_offsets(params, edge_offsets(masks, row['edges'], row['log_scale']), jspec)
    gains = np.array(ctx['gains'], dtype=float)
    gains[0] = row['gain0']
    world, duration, _ = gc.make_world(dict(protocol='probe', channel=row['channel']))
    run_ctx = dict(run_ctx, world=world)
    trace = sb.make_run(run_ctx, .002, .1, 0., False)(params, np.linspace(0, duration, 121), gains)
    metrics = gc.probe_metrics(trace, ga.make_gait_fn(run_ctx))
    metrics['suppression_transient'] = transient_suppression(trace, metrics['pre_range_rad'])
    return dict(row, edges_flipped=int(flip.sum()), metrics=metrics, wall_seconds=time.monotonic() - started, status='ok')


def run_one(args):
    run_dir = Path(args.run_dir)
    row = json.loads((run_dir/'tasks'/f'{args.task_id}.json').read_text())
    try:
        record = route_task(run_dir, row) if row['protocol'] == 'route' else ga.run_task(run_dir, row)
    except Exception as error:
        record = dict(row, status='error', error=f'{type(error).__name__}: {error}', traceback=traceback.format_exc()[-3000:])
    sb.write_json(run_dir/'results'/f"{row['id']}.json", record)
    return 0 if record['status'] == 'ok' else 1


# ---------------------------------------------------------------- coordinator

def batch(run_dir, tasks, cpu, allowance_end, retry_errors, started):
    ge.write_tasks(run_dir, tasks)
    return gs.execute(run_dir, tasks, 'scripts.gait_route', cpu, allowance_end, retry_errors, started)


def run_stages(run_dir, masks, cpu, allowance_end, started, retry_errors):
    run_dir = Path(run_dir)
    decisions = dict(stages={}, errors=[])

    def finish(stage, **info):
        decisions['stages'][stage] = info
        sb.write_json(run_dir/'decisions.json', decisions)
    try:
        state = batch(run_dir, combo_tasks(masks['ids']), cpu, allowance_end, retry_errors, started)
        rows, sham_gate = combo_table(ge.load_records(run_dir))
        finish('V', errors=state['errors'], abort_reason=state['abort_reason'], runs=len(rows), sham_gate=sham_gate, controllable=[r['id'] for r in rows if r['controllable']])
        if state['abort_reason']:
            decisions['errors'].append('aborted in stage V: ' + state['abort_reason'])
            return decisions
        tasks, paths = route_tasks(masks)
        state = batch(run_dir, tasks, cpu, allowance_end, retry_errors, started)
        table = route_table(ge.load_records(run_dir))
        good = [r['id'] for r in table if r['gait_pre'] and (r['S_transient'] >= .9 or r['S_late'] >= .9)]
        finish('T', errors=state['errors'], paths=paths, runs=len(table), strong_suppression_with_gait=good)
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
    rows, sham_gate = combo_table(records)
    route = route_table(records)
    return dict(experiment='E137', decisions=decisions, combos=rows, sham_gate=sham_gate, route=route,
                errors=[dict(id=r['id'], error=str(r.get('error'))[:200]) for r in (json.loads(p.read_text()) for p in sorted((run_dir/'results').glob('*.json'))) if r.get('status') != 'ok'])


def board_markdown(board):
    lines = ['## V. stop (RMDR excitation) / start verification; gait gate on 6 s (38-44 s) and 10 s (44-54 s) windows', '',
             'sham gate control (no pulses): %s' % json.dumps(board['sham_gate']), '',
             '| run | rest 24-30 s | late range | gate 38-44 | gate 44-54 | Hz | stop holds | restarted | controllable |', '|---|---|---|---|---|---|---|---|---|']
    for r in board['combos']:
        lines.append('| %s | %.2e | %.2e | %s | %s | %s | %s | %s | %s |' % (r['id'].replace('V__', ''), r['rest_range_rad'], r['late_range_rad'], r['gait_restart'], r['gait_late'],
                                                                           '%.3f' % r['late_median_hz'] if r['late_median_hz'] else None, r['stop_holds'], r['restarted'], r['controllable']))
    lines += ['', '## T. sensory cue through the strengthened route (2 s cue at 20 s; S post = 30-40 s, late = 40-50 s, transient = minimum 2 s range in 20-38 s)', '',
              'paths (hops, edges scaled): %s' % json.dumps(board['decisions'].get('stages', {}).get('T', {}).get('paths')), '',
              '| run | S transient | S post | S late | pre-cue gait |', '|---|---|---|---|---|']
    for r in sorted(board['route'], key=lambda x: (-x['S_transient'], x['id']))[:40]:
        lines.append('| %s | %.3f | %.3f | %.3f | %s |' % (r['id'].replace('T__', ''), r['S_transient'], r['S_post'], r['S_late'], r['gait_pre']))
    lines += ['', 'references (no edge scaling): ' + '; '.join('%s g%g transient %.3f post %.3f' % (r['cue'], r['gain'], r['S_transient'], r['S_post']) for r in board['route'] if not r['scale'] or r['scale'] == 1)]
    if board['decisions'].get('errors'):
        lines += ['', 'stage errors: ' + '; '.join(board['decisions']['errors'])]
    lines += ['', 'decisions: %s' % json.dumps({k: {x: y for x, y in v.items() if x != 'paths'} for k, v in board['decisions'].get('stages', {}).items()}), '', 'task errors: %d' % len(board['errors'])]
    return '\n'.join(lines) + '\n'


def report(run_dir):
    board = build_board(run_dir)
    sb.write_json(Path(run_dir)/'route.json', board)
    (Path(run_dir)/'route.md').write_text(board_markdown(board))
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
    print(json.dumps(dict(finished=True, report=str(run_dir/'route.md'))), flush=True)
    return 0


def smoke(run_dir):
    ctx, jspec, masks = gs.worker_context(run_dir)
    tasks, paths = route_tasks(masks)
    combo = combo_tasks(masks['ids'])
    first_route = next(t for t in tasks if t['edges'])
    # a real short run through the route worker path (edge offsets applied, cue world, gait function on a short window)
    from r_elegans.brain.joint_autonomous_fit import apply_joint_offsets
    _, sign, reversal, contra, determined = ge.polarity_arrays(run_dir)
    run_ctx, params, flip = ge.build_spec_context(ctx, dict(spec=gc.load_base_spec()), masks, sign, reversal, contra, jspec)
    params = apply_joint_offsets(params, edge_offsets(masks, first_route['edges'], first_route['log_scale']), jspec)
    world, _, _ = gc.make_world(dict(protocol='probe', channel=first_route['channel']))
    run_ctx = dict(run_ctx, world=world)
    gains = np.array(ctx['gains'], dtype=float)
    gains[0] = first_route['gain0']
    timings = []
    for seconds in (3., 6.):
        t0 = time.monotonic()
        trace = sb.make_run(run_ctx, .002, .1, 0., False)(params, np.linspace(0, seconds, 121), gains)
        timings.append(dict(seconds=seconds, wall_seconds=time.monotonic() - t0, finite=bool(np.isfinite(np.asarray(trace['dense_joints'])).all())))
    return dict(neurons=len(masks['ids']), combo_runs=len(combo), route_runs=len(tasks), paths=paths, edges_scaled_first=len(first_route['edges']), timings=timings)


def preflight(args):
    import subprocess
    run_dir = Path(args.output_dir).resolve()
    run_dir.mkdir(parents=True, exist_ok=True)
    print('PREFLIGHT', run_dir, flush=True)
    try:
        masks = ga.prepare(run_dir, Path(args.vault))
        tasks, paths = route_tasks(masks)
    except Exception as error:
        print(f'FAIL inputs: {type(error).__name__}: {error}')
        return 1
    print('  chemical paths (hops, edges scaled):', json.dumps(paths))
    result = subprocess.run([sys.executable, '-u', '-m', 'scripts.gait_route', 'smoke-worker', '--run-dir', str(run_dir)], cwd=REPO,
                            env=sb.worker_environment(), capture_output=True, text=True)
    if result.returncode != 0:
        print('FAIL smoke:', (result.stdout + result.stderr)[-1500:])
        return 1
    record = json.loads(result.stdout.strip().splitlines()[-1])
    timed = record['timings'][-1]
    rate = timed['wall_seconds'] / timed['seconds']
    workers = len(sb.cpu_groups(args.workers))
    combos = record['combo_runs'] * rate * COMBO['duration'] / 60 / workers
    route = record['route_runs'] * rate * gc.DURATION / 60 / workers
    print(f"  smoke: 3 s run {record['timings'][0]['wall_seconds']:.0f} s, 6 s run {timed['wall_seconds']:.0f} s, finite {all(t['finite'] for t in record['timings'])}, {record['edges_scaled_first']} edges scaled")
    print(f"  steady rate {rate:.2f} s per simulated second; {record['combo_runs']} combination runs about {combos:.0f} min and {record['route_runs']} route runs about {route:.0f} min on {workers} workers")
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
            p.add_argument('--allowance-minutes', type=float, default=75.)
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
