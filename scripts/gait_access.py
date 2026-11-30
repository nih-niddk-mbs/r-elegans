"""E136: neuron-level control-access map for the polarity-compliant E071 gait platform (E134 base).

Question (H1.2): E135 found no authority in the existing sensory cue channels. Is there ANY single neuron whose imposed membrane
conductance (inhibitory, reversal -80 mV, or excitatory, 0 mV) suppresses the gait, does the suppression reverse or latch as rest
when the pulse ends, and can a second pulse restart a latched rest?
  A  screen: every one of the 302 neurons x {inhibit, excite} at 0.1 nS for 6 s in a 24 s run, against a no-probe (sham) run
  B  refine: the strongest suppressors x five strengths (0.01-1 nS) in 40 s runs; classify reversible / latched rest / altered
  C  restart: the best latched-rest sites; a 6 s excitatory pulse (0.3 nS) on a curated set of candidate start neurons, 44 s runs,
     with a stop-only control per site
Suppression S = 1 - (maximum joint peak-to-peak range during the last 4 s of the pulse) / (the same range in the sham run).
The probe is an imposed conductance diagnostic, not a sensory cue and not learned stopping: the pre-pulse trajectory is the unmodified
base gait (compared with the sham). The probe envelope exceeds the E076 diagnostic envelope (0.1 nS) at the larger strengths.
Anatomical reach (hops from AWA/AWC/ASE through chemical and gap edges) is reported for every site, so a cue route can be designed.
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
from scripts import gait_control as gc
from scripts import gait_ensemble as ge
from scripts import gait_sensitivity as gs

REPO = sb.REPO
POLARITIES = {'inhibit': -80., 'excite': 0.}
SCREEN = dict(duration=24., onset=10., offset=16., windows=dict(pre=(6., 10.), during=(12., 16.), recov=(20., 24.)), strength=.1)
REFINE = dict(duration=40., onset=10., offset=18., windows=dict(pre=(6., 10.), during=(14., 18.), recov=(30., 40.)), strengths=(.01, .03, .1, .3, 1.))
RESTART = dict(duration=44., onset=10., offset=18., y_onset=28., y_offset=34., windows=dict(pre=(6., 10.), during=(14., 18.), rest=(22., 28.), restart=(38., 44.)), y_strength=.3)
REST_RANGE_RAD = gc.REST_RANGE_RAD
SUPPRESSED = .9
MIN_SCREEN_S = .1
MAX_REFINE = dict(inhibit=16, excite=8)
MAX_LATCH_SITES = 2
MAX_START_CANDIDATES = 30
START_CLASSES = ('AVB', 'AVA', 'AVD', 'AVE', 'PVC', 'RIB', 'RIM', 'RIS', 'RIA', 'RIV', 'RIC', 'AIY', 'AIB', 'AIZ', 'AIA', 'SMDD', 'SMDV', 'RMD', 'RMDD', 'RMDV', 'DVA', 'RID', 'AVK')
SENSORY_SOURCES = ('AWA', 'AWC', 'ASE')


# ---------------------------------------------------------------- pure helpers

def pulse(index, name, polarity, strength, onset, offset):
    return dict(neuron=int(index), name=name, polarity=polarity, reversal_mV=POLARITIES[polarity], strength_nS=float(strength), onset_s=float(onset), offset_s=float(offset))


def access_task(task_id, stage, protocol, pulses, duration, windows):
    return dict(id=task_id, kind='access', stage=stage, protocol=protocol, pulses=pulses, duration=duration, windows={k: list(v) for k, v in windows.items()})


def screen_tasks(ids):
    tasks = [access_task('S__sham', 'A', 'screen', [], SCREEN['duration'], SCREEN['windows'])]
    for polarity in POLARITIES:
        for index, name in enumerate(ids):
            tasks.append(access_task(f'S__{polarity}__{name}', 'A', 'screen', [pulse(index, name, polarity, SCREEN['strength'], SCREEN['onset'], SCREEN['offset'])],
                                     SCREEN['duration'], SCREEN['windows']))
    return tasks


def metrics_of(record):
    return (record or {}).get('metrics') or {}


def suppression(range_rad, sham_rad):
    return float(min(1., max(-1., 1. - range_rad / max(sham_rad, 1e-12))))


def window_range(record, window):
    return metrics_of(record).get('ranges_rad', {}).get(window)


def screen_rows(records, ids):
    """One row per (neuron, polarity) screened, with suppression relative to the screen sham."""
    sham = window_range(records.get('S__sham'), 'during')
    if sham is None:
        return []
    rows = []
    for polarity in POLARITIES:
        for index, name in enumerate(ids):
            r = records.get(f'S__{polarity}__{name}')
            during = window_range(r, 'during')
            if during is None:
                continue
            rows.append(dict(neuron=index, name=name, polarity=polarity, S=suppression(during, sham), during_range_rad=during,
                             recov_ratio=window_range(r, 'recov') / max(window_range(records['S__sham'], 'recov'), 1e-12)))
    return rows


def select_refine(rows):
    """Strongest suppressors per polarity (S >= MIN_SCREEN_S), capped; ties by name."""
    chosen = []
    for polarity, cap in MAX_REFINE.items():
        pool = sorted((r for r in rows if r['polarity'] == polarity and r['S'] >= MIN_SCREEN_S), key=lambda r: (-r['S'], r['name']))
        chosen += pool[:cap]
    return chosen


def refine_tasks(selected):
    tasks = [access_task('R__sham', 'B', 'refine', [], REFINE['duration'], REFINE['windows'])]
    for row in selected:
        for strength in REFINE['strengths']:
            tasks.append(access_task(f"R__{row['polarity']}__{row['name']}__s{strength:g}", 'B', 'refine',
                                     [pulse(row['neuron'], row['name'], row['polarity'], strength, REFINE['onset'], REFINE['offset'])], REFINE['duration'], REFINE['windows']))
    return tasks


def classify_refine(record, sham):
    """State after the pulse: reversible (gait back), latched (at rest), altered (moving but gait gate fails), none/partial (little suppression)."""
    m = metrics_of(record)
    during, recov = m['ranges_rad']['during'], m['ranges_rad']['recov']
    s = suppression(during, sham['during'])
    if not m.get('finite', True):
        state = 'nonfinite'
    elif s < .3:
        state = 'none'
    elif s < SUPPRESSED:
        state = 'partial'
    elif m.get('gait_recov', {}).get('passed'):
        state = 'reversible'
    elif recov <= max(REST_RANGE_RAD, .1 * sham['recov']):
        state = 'latched'
    else:
        state = 'altered'
    return dict(S_during=s, recov_ratio=recov / max(sham['recov'], 1e-12), recov_range_rad=recov, state=state)


def sham_windows(records, sham_id):
    r = metrics_of(records.get(sham_id)).get('ranges_rad')
    return None if r is None else dict(r)


def refine_table(records):
    sham = sham_windows(records, 'R__sham')
    rows = []
    if sham is None:
        return rows
    for task_id, r in sorted(records.items()):
        if task_id.startswith('R__') and task_id != 'R__sham' and metrics_of(r):
            p = r['pulses'][0]
            rows.append(dict(id=task_id, name=p['name'], polarity=p['polarity'], strength_nS=p['strength_nS'], **classify_refine(r, sham)))
    return rows


def latch_sites(table):
    """Distinct neurons with a latched rest (strongest suppression, then weakest drive), best first."""
    seen, sites = set(), []
    for row in sorted((r for r in table if r['state'] == 'latched'), key=lambda r: (-r['S_during'], r['strength_nS'], r['name'])):
        if row['name'] not in seen:
            seen.add(row['name'])
            sites.append(row)
    return sites[:MAX_LATCH_SITES]


def start_candidates(ids, limit=MAX_START_CANDIDATES):
    order = {c: i for i, c in enumerate(START_CLASSES)}
    members = [(order[gs.neuron_class(n)], n, i) for i, n in enumerate(ids) if gs.neuron_class(n) in order]
    return [(i, n) for _, n, i in sorted(members)][:limit]


def restart_tasks(sites, ids):
    tasks = []
    for site in sites:
        index = ids.index(site['name'])
        stop = pulse(index, site['name'], site['polarity'], site['strength_nS'], RESTART['onset'], RESTART['offset'])
        tag = f"{site['name']}__{site['polarity']}__s{site['strength_nS']:g}"
        tasks.append(access_task(f'L__{tag}__noY', 'C', 'restart', [stop], RESTART['duration'], RESTART['windows']))
        for y_index, y_name in start_candidates(ids):
            tasks.append(access_task(f'L__{tag}__{y_name}', 'C', 'restart', [stop, pulse(y_index, y_name, 'excite', RESTART['y_strength'], RESTART['y_onset'], RESTART['y_offset'])],
                                     RESTART['duration'], RESTART['windows']))
    return tasks


def restart_table(records):
    rows = []
    for task_id, r in sorted(records.items()):
        m = metrics_of(r)
        if task_id.startswith('L__') and m:
            rng = m['ranges_rad']
            rows.append(dict(id=task_id, stop=r['pulses'][0]['name'], start=(r['pulses'][1]['name'] if len(r['pulses']) > 1 else None), pre_range_rad=rng['pre'],
                             rest_range_rad=rng['rest'], rest=bool(rng['rest'] <= max(REST_RANGE_RAD, 0.)), restart_range_rad=rng['restart'],
                             restarted=bool(m.get('gait_restart', {}).get('passed')), finite=m.get('finite', True)))
    for row in rows:
        row['controllable'] = bool(row['start'] and row['rest'] and row['restarted'] and row['finite'])
    return rows


def hop_distances(masks, sources=SENSORY_SOURCES):
    """Breadth-first hops from the sensory neurons (class-prefix match) along chemical (pre -> post) and gap (both ways) edges."""
    ids = masks['ids']
    n = len(ids)
    chem = np.asarray(masks['chemical'], bool)          # [post, pre]
    gap = np.asarray(masks['gap'], bool)
    out = [set(np.nonzero(chem[:, i])[0]) | set(np.nonzero(gap[i])[0]) | set(np.nonzero(gap[:, i])[0]) for i in range(n)]
    dist = {i: 0 for i, name in enumerate(ids) if any(name.startswith(s) for s in sources)}
    queue = deque(dist)
    while queue:
        i = queue.popleft()
        for j in out[i]:
            if j not in dist:
                dist[j] = dist[i] + 1
                queue.append(j)
    return {ids[i]: d for i, d in dist.items()}


# ---------------------------------------------------------------- worker (JAX)

def make_probe(n_neurons, pulses):
    import jax.numpy as jnp
    from r_elegans.brain.conductance_network import MembraneConductanceInput
    if not pulses:
        return None
    onehot = np.zeros((len(pulses), n_neurons))
    for k, p in enumerate(pulses):
        onehot[k, p['neuron']] = 1.
    strength = np.array([p['strength_nS'] for p in pulses])
    reversal = np.array([p['reversal_mV'] for p in pulses])
    onset = np.array([p['onset_s'] for p in pulses])
    offset = np.array([p['offset_s'] for p in pulses])
    if not (np.isfinite(strength).all() and (strength >= 0).all() and (strength <= 1.).all() and ((reversal >= -80.) & (reversal <= 0.)).all()):
        raise ValueError('Probe outside the declared envelope')
    onehot, strength, reversal, onset, offset = map(jnp.asarray, (onehot, strength, reversal, onset, offset))

    def probe(t):
        active = ((t >= onset) & (t < offset)).astype(strength.dtype) * strength
        return MembraneConductanceInput(active @ onehot, (active * reversal) @ onehot)
    return probe


def make_gait_fn(run_ctx):
    def gait(window):
        amp, body, _ = sb.score_trace(window, run_ctx, 5.)
        gate = sb.absolute_gate(dict(amplitude=amp, body_frequency=body))
        freqs = [f for f in sb.regional_frequencies(body) if f is not None]
        return dict(passed=bool(gate['passed']), median_hz=float(np.median(freqs)) if freqs else None, min_cycles_rad=amp['minimum_cycle_excursions_rad'])
    return gait


def trace_metrics(trace, windows, duration, gait_fn=None, gated=()):
    t = np.asarray(trace['dense_time_s'])
    q = np.asarray(trace['dense_joints'])
    finite = bool(np.isfinite(q).all())
    if t[-1] < duration - 1e-9:
        raise ValueError('Complete trajectory required')
    ranges = {name: gc.max_range(q[(t >= a - 1e-12) & (t < b - 1e-12)]) for name, (a, b) in windows.items()} if finite else {}
    out = dict(finite=finite, ranges_rad=ranges, max_abs_joint_rad=float(np.max(np.abs(q))) if finite else None)
    if finite and gait_fn is not None:
        for name in gated:
            out[f'gait_{name}'] = gait_fn(gc.window_trace(trace, *windows[name]))
    return out


def run_task(run_dir, row):
    started = time.monotonic()
    ctx, jspec, masks = gs.worker_context(run_dir)
    _, sign, reversal, contra, determined = ge.polarity_arrays(run_dir)
    run_ctx, params, flip = ge.build_spec_context(ctx, dict(spec=gc.load_base_spec()), masks, sign, reversal, contra, jspec)
    probe = make_probe(len(masks['ids']), row['pulses'])
    seconds = row['duration']
    trace = sb.make_run(run_ctx, .002, .1, 0., False, diagnostic_membrane=probe)(params, np.linspace(0, seconds, 121), np.array(ctx['gains'], dtype=float))
    gated = tuple(row['gated']) if 'gated' in row else tuple(w for w in ('recov', 'restart') if w in row['windows'] and row['protocol'] != 'screen')
    record = dict(row, edges_flipped=int(flip.sum()))
    if row.get('save'):
        (Path(run_dir)/'trajectories').mkdir(exist_ok=True)
        np.savez_compressed(Path(run_dir)/'trajectories'/f"{row['id']}.npz", dense_time_s=np.asarray(trace['dense_time_s']), dense_joints=np.asarray(trace['dense_joints']))
    record['metrics'] = trace_metrics(trace, {k: tuple(v) for k, v in row['windows'].items()}, seconds, make_gait_fn(run_ctx), gated)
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

def prepare(run_dir, vault):
    run_dir = Path(run_dir)
    (run_dir/'logs').mkdir(parents=True, exist_ok=True)
    (run_dir/'results').mkdir(exist_ok=True)
    if not (run_dir/'models.json').exists():
        sb.write_json(run_dir/'models.json', sb.resolve_models(vault, REPO, run_dir/'models', only=[gs.MODEL]))
    if not (run_dir/'inputs.json').exists():
        sb.write_json(run_dir/'inputs.json', sb.resolve_inputs(vault))
    row = json.loads((run_dir/'models.json').read_text())[gs.MODEL]
    if row['status'] != 'ok':
        raise FileNotFoundError(f"E071 model unavailable: {row.get('error')}")
    return gs.network_masks(row['path'])


def batch(run_dir, tasks, cpu, allowance_end, retry_errors, started):
    ge.write_tasks(run_dir, tasks)
    return gs.execute(run_dir, tasks, 'scripts.gait_access', cpu, allowance_end, retry_errors, started)


def run_stages(run_dir, masks, cpu, allowance_end, started, retry_errors):
    run_dir = Path(run_dir)
    ids = masks['ids']
    decisions = dict(stages={}, errors=[])

    def finish(stage, **info):
        decisions['stages'][stage] = info
        sb.write_json(run_dir/'decisions.json', decisions)
    try:
        state = batch(run_dir, screen_tasks(ids), cpu, allowance_end, retry_errors, started)
        records = ge.load_records(run_dir)
        rows = screen_rows(records, ids)
        selected = select_refine(rows)
        finish('A', errors=state['errors'], abort_reason=state['abort_reason'], screened=len(rows), selected=[(r['name'], r['polarity'], round(r['S'], 4)) for r in selected])
        if state['abort_reason']:
            decisions['errors'].append('aborted in stage A: ' + state['abort_reason'])
            return decisions
        state = batch(run_dir, refine_tasks(selected), cpu, allowance_end, retry_errors, started) if selected else dict(errors=0, abort_reason=None)
        table = refine_table(ge.load_records(run_dir))
        sites = latch_sites(table)
        finish('B', errors=state['errors'], runs=len(table), states={s: sum(r['state'] == s for r in table) for s in sorted({r['state'] for r in table})},
               latch_sites=[(r['name'], r['polarity'], r['strength_nS']) for r in sites])
        if sites:
            state = batch(run_dir, restart_tasks(sites, ids), cpu, allowance_end, retry_errors, started)
            restart = restart_table(ge.load_records(run_dir))
            finish('C', errors=state['errors'], runs=len(restart), controllable=[r['id'] for r in restart if r['controllable']])
        else:
            finish('C', skipped='no latched-rest site found in stage B')
    except Exception as error:
        decisions['errors'].append(f'{type(error).__name__}: {error}')
        decisions['traceback'] = traceback.format_exc()[-1500:]
        sb.write_json(run_dir/'decisions.json', decisions)
    return decisions


# ---------------------------------------------------------------- report (pure)

def build_board(run_dir, masks=None):
    run_dir = Path(run_dir)
    records = ge.load_records(run_dir)
    decisions = json.loads((run_dir/'decisions.json').read_text()) if (run_dir/'decisions.json').exists() else {}
    ids = masks['ids'] if masks else sorted({p['name'] for r in records.values() for p in r.get('pulses', [])})
    hops = hop_distances(masks) if masks else {}
    rows = screen_rows(records, ids)
    for r in rows:
        r['hops_from_AWA_AWC_ASE'] = hops.get(r['name'])
    board = dict(experiment='E136', decisions=decisions)
    sham = records.get('S__sham')
    board['screen'] = dict(sham_during_range_rad=window_range(sham, 'during'), screened=len(rows), pre_identical_to_sham=None)
    pre_sham = window_range(sham, 'pre')
    if pre_sham is not None and rows:
        pre_runs = [window_range(records[f"S__{r['polarity']}__{r['name']}"], 'pre') for r in rows]
        board['screen']['pre_identical_to_sham'] = bool(max(abs(x - pre_sham) for x in pre_runs) <= 1e-9)
    for polarity in POLARITIES:
        pool = sorted((r for r in rows if r['polarity'] == polarity), key=lambda r: (-r['S'], r['name']))
        board['screen'][polarity] = dict(top=pool[:25], count_S_ge_0_9=sum(r['S'] >= SUPPRESSED for r in pool), count_S_ge_0_5=sum(r['S'] >= .5 for r in pool),
                                         count_S_ge_0_1=sum(r['S'] >= MIN_SCREEN_S for r in pool), count_negative=sum(r['S'] <= -.1 for r in pool))
    table = refine_table(records)
    for r in table:
        r['hops_from_AWA_AWC_ASE'] = hops.get(r['name'])
    board['refine'] = table
    board['restart'] = restart_table(records)
    board['errors'] = [dict(id=r['id'], error=str(r.get('error'))[:200]) for r in (json.loads(p.read_text()) for p in sorted((run_dir/'results').glob('*.json'))) if r.get('status') != 'ok']
    return board


def board_markdown(board):
    s = board['screen']
    lines = ['## A. screen: 0.1 nS for 6 s on each neuron (suppression S during the last 4 s of the pulse)', '',
             'neurons x polarity screened %s; sham range %s rad; pre-pulse identical to sham: %s' % (s['screened'], s['sham_during_range_rad'], s['pre_identical_to_sham'])]
    for polarity in POLARITIES:
        info = s[polarity]
        lines += ['', '### %s: S>=0.9 %d, S>=0.5 %d, S>=0.1 %d, S<=-0.1 (more motion) %d' % (polarity, info['count_S_ge_0_9'], info['count_S_ge_0_5'], info['count_S_ge_0_1'], info['count_negative']),
                  '', '| neuron | S | during range (rad) | recovery range / sham | hops from AWA/AWC/ASE |', '|---|---|---|---|---|']
        for r in info['top']:
            lines.append('| %s | %.3f | %.2e | %.2f | %s |' % (r['name'], r['S'], r['during_range_rad'], r['recov_ratio'], r['hops_from_AWA_AWC_ASE']))
    lines += ['', '## B. refinement (40 s: 8 s pulse, state at 30-40 s)', '', '| run | S during | state | recovery range / sham | hops |', '|---|---|---|---|---|']
    for r in board['refine']:
        lines.append('| %s | %.3f | %s | %.3f | %s |' % (r['id'], r['S_during'], r['state'], r['recov_ratio'], r['hops_from_AWA_AWC_ASE']))
    lines += ['', '## C. restart of a latched rest (stop pulse 10-18 s, start pulse 28-34 s, state at 38-44 s)', '',
              '| run | rest 22-28 s (rad) | rest | restart range (rad) | restarted | controllable |', '|---|---|---|---|---|---|']
    for r in board['restart']:
        lines.append('| %s | %.2e | %s | %.2e | %s | %s |' % (r['id'], r['rest_range_rad'], r['rest'], r['restart_range_rad'], r['restarted'], r['controllable']))
    if board['decisions'].get('errors'):
        lines += ['', 'stage errors: ' + '; '.join(board['decisions']['errors'])]
    lines += ['', 'decisions: %s' % json.dumps(board['decisions'].get('stages', {})), '', 'task errors: %d' % len(board['errors'])]
    return '\n'.join(lines) + '\n'


def report(run_dir):
    masks = None
    try:
        row = json.loads((Path(run_dir)/'models.json').read_text())[gs.MODEL]
        masks = gs.network_masks(row['path'])
    except Exception:
        pass
    board = build_board(run_dir, masks)
    sb.write_json(Path(run_dir)/'access.json', board)
    (Path(run_dir)/'access.md').write_text(board_markdown(board))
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
    masks = prepare(run_dir, Path(args.vault))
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
    print(json.dumps(dict(finished=True, report=str(run_dir/'access.md'))), flush=True)
    return 0


def smoke(run_dir):
    ctx, jspec, masks = gs.worker_context(run_dir)
    _, sign, reversal, contra, determined = ge.polarity_arrays(run_dir)
    run_ctx, params, flip = ge.build_spec_context(ctx, dict(spec=gc.load_base_spec()), masks, sign, reversal, contra, jspec)
    ids = masks['ids']
    name = 'RIBL' if 'RIBL' in ids else ids[0]
    probe = make_probe(len(ids), [pulse(ids.index(name), name, 'inhibit', .1, 1., 3.)])
    timings = []
    for seconds in (3., 6.):
        t0 = time.monotonic()
        trace = sb.make_run(run_ctx, .002, .1, 0., False, diagnostic_membrane=probe)(params, np.linspace(0, seconds, 121), np.array(ctx['gains'], dtype=float))
        timings.append(dict(seconds=seconds, wall_seconds=time.monotonic() - t0, finite=bool(np.isfinite(np.asarray(trace['dense_joints'])).all())))
    return dict(neurons=len(ids), probe_neuron=name, edges_flipped=int(flip.sum()), timings=timings)


def preflight(args):
    import subprocess
    run_dir = Path(args.output_dir).resolve()
    run_dir.mkdir(parents=True, exist_ok=True)
    print('PREFLIGHT', run_dir, flush=True)
    try:
        masks = prepare(run_dir, Path(args.vault))
    except Exception as error:
        print(f'FAIL inputs: {type(error).__name__}: {error}')
        return 1
    result = subprocess.run([sys.executable, '-u', '-m', 'scripts.gait_access', 'smoke-worker', '--run-dir', str(run_dir)], cwd=REPO,
                            env=sb.worker_environment(), capture_output=True, text=True)
    if result.returncode != 0:
        print('FAIL smoke:', (result.stdout + result.stderr)[-1500:])
        return 1
    record = json.loads(result.stdout.strip().splitlines()[-1])
    timed = record['timings'][-1]
    rate = timed['wall_seconds'] / timed['seconds']
    workers = len(sb.cpu_groups(args.workers))
    n = len(masks['ids'])
    screen = (2 * n + 1) * rate * SCREEN['duration'] / 60 / workers
    refine = (sum(MAX_REFINE.values()) * len(REFINE['strengths'])) * rate * REFINE['duration'] / 60 / workers
    restart = MAX_LATCH_SITES * (MAX_START_CANDIDATES + 1) * rate * RESTART['duration'] / 60 / workers
    print(f"  smoke: probe on {record['probe_neuron']}; 3 s run {record['timings'][0]['wall_seconds']:.0f} s, 6 s run {timed['wall_seconds']:.0f} s, finite {all(t['finite'] for t in record['timings'])}")
    print(f'  steady rate {rate:.2f} s per simulated second; estimates on {workers} workers: screen about {screen:.0f} min, refinement up to {refine:.0f} min, restart up to {restart:.0f} min')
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
            p.add_argument('--allowance-minutes', type=float, default=105.)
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
