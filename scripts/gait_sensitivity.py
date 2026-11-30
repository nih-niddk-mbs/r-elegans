"""E132a gait sensitivity map: which coordinate groups does the E071 water gait depend on?

Each task applies one coherent log-multiplier shift (default +/-5%) to a group of existing parameters of the E071
network and measures the closed-loop gait (40 s, 10 s windows; same gates and rollout as scripts/behavior_scoreboard.py).
Groups: unknown non-leak channel density by channel type, by cell class; chemical strengths by presynaptic class
(outgoing) and postsynaptic class (incoming); electrical junctions touching a class. The map separates stiff directions
(the gait is lost or shifts) from sloppy ones (free to move), so later selection by imaging or polarity can use the
sloppy directions without touching the gait. No parameters are trained and nothing is saved except metrics.

Sub-commands: preflight (short, foreground), run (coordinator, admission allowance, resumable), task, report.
"""
import argparse
import json
import math
import os
from pathlib import Path
import re
import sys
import time
import traceback

import numpy as np

from scripts import behavior_scoreboard as sb

REPO = sb.REPO
MODEL = 'e071'
DELTA = .05
SECONDS, WINDOW = 40., 10.
# Mirror of r_elegans.brain.single_compartment.CHANNEL_NAMES (checked against the source inside every worker).
CHANNEL_NAMES = ('SHL1', 'SHK1', 'KVS1', 'EGL2', 'EGL36', 'KQT3', 'EGL19', 'UNC2', 'CCA1', 'SLO1_EGL19', 'SLO1_UNC2',
                 'SLO2_EGL19', 'SLO2_UNC2', 'KCNL', 'NCA', 'IRK', 'LEAK')
GTYPES = ('channel', 'cell_density', 'chem_out', 'chem_in', 'gap')
MOTOR = re.compile(r'^(DA|DB|DD|VA|VB|VC|VD|AS)\d+$')


def neuron_class(name):
    """Heuristic grouping (motor-neuron series, left/right pairs); used only to form perturbation groups."""
    match = MOTOR.match(name)
    if match:
        return match.group(1)
    return name[:-1] if len(name) >= 3 and name[-1] in 'LR' else name


def network_masks(path):
    """Coordinate masks exactly as r_elegans.brain.joint_autonomous_fit.joint_fit_reference builds them."""
    with np.load(path, allow_pickle=False) as z:
        ids = [str(x) for x in z['neuron_ids']]
        channels = np.asarray(z['cells_conductances_nS']) > 0
        channels[:, CHANNEL_NAMES.index('LEAK')] = False
        chemical = np.asarray(z['fixed_chemical_mask']).astype(bool)
        gap = np.asarray(z['fixed_gap_mask']).astype(bool)
    return dict(ids=ids, channels=channels, chemical=chemical, gap=gap)


def class_members(ids):
    members = {}
    for index, name in enumerate(ids):
        members.setdefault(neuron_class(name), []).append(index)
    return members


def selections(masks, gtype, group):
    """Boolean selections over the three coordinate segments (channels, chemical, gap), in apply_joint_offsets order."""
    ids = masks['ids']
    ci = np.nonzero(masks['channels'])
    ei = np.nonzero(masks['chemical'])
    gi = np.nonzero(np.triu(masks['gap'], 1))
    a = np.zeros(ci[0].size, bool)
    b = np.zeros(ei[0].size, bool)
    c = np.zeros(gi[0].size, bool)
    if gtype == 'channel':
        a = ci[1] == CHANNEL_NAMES.index(group)
    else:
        member = np.zeros(len(ids), bool)
        member[class_members(ids)[group]] = True
        if gtype == 'cell_density':
            a = member[ci[0]]
        elif gtype == 'chem_out':
            b = member[ei[1]]           # chemical is [post, pre]
        elif gtype == 'chem_in':
            b = member[ei[0]]
        elif gtype == 'gap':
            c = member[gi[0]] | member[gi[1]]
        else:
            raise ValueError('Unknown group type')
    return a, b, c


def group_offsets(masks, gtype, group, delta):
    a, b, c = selections(masks, gtype, group)
    return np.concatenate([np.where(a, delta, 0.), np.where(b, delta, 0.), np.where(c, delta, 0.)])


def enumerate_groups(masks):
    groups = []
    classes = sorted(class_members(masks['ids']))
    names = {'channel': [n for n in CHANNEL_NAMES if n != 'LEAK']}
    for gtype in GTYPES:
        for group in names.get(gtype, classes):
            count = int(sum(x.sum() for x in selections(masks, gtype, group)))
            if count:
                groups.append(dict(gtype=gtype, group=group, coordinates=count))
    return groups


def sign_tag(sign):
    return 'p' if sign > 0 else 'm'


def make_tasks(groups):
    """Baseline first, then every group at +delta, then every group at -delta (partial runs still give one full sign)."""
    tasks = [dict(id='baseline', kind='baseline', gtype=None, group=None, sign=0)]
    for sign in (1, -1):
        for gtype in GTYPES:
            for row in groups:
                if row['gtype'] == gtype:
                    tasks.append(dict(id=f"{gtype}__{row['group']}__{sign_tag(sign)}", kind='sensitivity', gtype=gtype,
                                      group=row['group'], sign=sign, coordinates=row['coordinates']))
    return tasks


# ---------------------------------------------------------------- worker

def worker_context(run_dir):
    run_dir = Path(run_dir)
    inputs = json.loads((run_dir/'inputs.json').read_text())
    row = json.loads((run_dir/'models.json').read_text())[MODEL]
    ctx = sb.build_rollout_context(Path(row['path']), inputs, row.get('bias_mode', 'as-is'))
    from r_elegans.brain.joint_autonomous_fit import joint_fit_reference
    from r_elegans.brain.single_compartment import CHANNEL_NAMES as SOURCE_NAMES
    if tuple(SOURCE_NAMES) != CHANNEL_NAMES:
        raise ValueError('Channel names differ from the source table; update CHANNEL_NAMES')
    _, spec = joint_fit_reference(ctx['fixed'])
    masks = network_masks(row['path'])
    if (not np.array_equal(np.asarray(spec.channels), masks['channels']) or not np.array_equal(np.asarray(spec.chemical), masks['chemical'])
            or not np.array_equal(np.asarray(spec.gap), masks['gap'])):
        raise ValueError('Numpy coordinate masks differ from joint_fit_reference')
    return ctx, spec, masks


def evaluate(ctx, params, seconds=SECONDS, window=WINDOW):
    trace = sb.make_run(ctx, .002, .1, 0., False)(params, np.linspace(0, seconds, 121), ctx['gains'])
    amp, body, max_joint = sb.score_trace(trace, ctx, window)
    return dict(amplitude=amp, body_frequency=body, max_abs_joint_rad=max_joint)


def run_task(run_dir, spec_row):
    started = time.monotonic()
    ctx, spec, masks = worker_context(run_dir)
    record = dict(spec_row, setup_seconds=time.monotonic() - started)
    params = ctx['params']
    if spec_row['kind'] == 'sensitivity':
        from r_elegans.brain.joint_autonomous_fit import apply_joint_offsets
        offsets = group_offsets(masks, spec_row['gtype'], spec_row['group'], spec_row['sign'] * DELTA)
        if offsets.shape != (sum(spec.counts.values()),):
            raise ValueError('Offset vector does not match the joint-fit coordinate layout')
        params = apply_joint_offsets(params, offsets, spec)
        record['coordinates_changed'] = int(np.count_nonzero(offsets))
    record.update(evaluate(ctx, params))
    record.update(delta=DELTA, seconds=SECONDS, window_seconds=WINDOW, wall_seconds=time.monotonic() - started, status='ok')
    return record


def run_one(args):
    run_dir = Path(args.run_dir)
    tasks = json.loads((run_dir/'tasks.json').read_text())
    spec_row = next(t for t in tasks if t['id'] == args.task_id)
    try:
        record = run_task(run_dir, spec_row)
    except Exception as error:
        record = dict(spec_row, status='error', error=f'{type(error).__name__}: {error}', traceback=traceback.format_exc()[-3000:])
    sb.write_json(run_dir/'results'/f"{spec_row['id']}.json", record)
    return 0 if record['status'] == 'ok' else 1


# ---------------------------------------------------------------- report (pure)

def run_metrics(record, baseline=None):
    freqs = [r['median_hz'] for window in record['body_frequency'] for r in window if r['median_hz'] is not None]
    cycles = list(record['amplitude']['minimum_cycle_excursions_rad'])
    lost = bool(not freqs or max(cycles) <= 1e-6)
    out = dict(lost=lost, median_hz=None if lost else float(np.median(freqs)), min_cycles_rad=cycles,
               gate_passed=bool(sb.absolute_gate(record)['passed']))
    if baseline is not None and not lost:
        out['log_frequency_ratio'] = math.log(out['median_hz'] / baseline['median_hz'])
        out['log_cycle_ratios'] = [math.log(max(c, 1e-9) / max(b, 1e-9)) for c, b in zip(cycles, baseline['min_cycles_rad'])]
        out['score'] = max(abs(out['log_frequency_ratio']), max(abs(x) for x in out['log_cycle_ratios']))
    elif lost:
        out['score'] = 100.
    return out


def sensitivity_board(run_dir):
    run_dir = Path(run_dir)
    records = {}
    errors = []
    for path in sorted((run_dir/'results').glob('*.json')):
        record = json.loads(path.read_text())
        if record.get('status') == 'ok':
            records[record['id']] = record
        else:
            errors.append(dict(id=record.get('id'), error=str(record.get('error'))[:200]))
    if 'baseline' not in records:
        return dict(error='no baseline record', task_errors=errors)
    baseline = run_metrics(records['baseline'])
    groups = {}
    for record in records.values():
        if record['kind'] != 'sensitivity':
            continue
        key = (record['gtype'], record['group'])
        row = groups.setdefault(key, dict(gtype=record['gtype'], group=record['group'], coordinates=record['coordinates']))
        row['plus' if record['sign'] > 0 else 'minus'] = run_metrics(record, baseline)
    ranked = []
    for row in groups.values():
        scores = [row[k]['score'] for k in ('plus', 'minus') if k in row]
        row['score'] = max(scores)
        row['lost_any'] = any(row[k]['lost'] for k in ('plus', 'minus') if k in row)
        row['gate_lost_any'] = any(not row[k]['gate_passed'] for k in ('plus', 'minus') if k in row)
        row['score_per_sqrt_coordinate'] = row['score'] / math.sqrt(max(row['coordinates'], 1))
        ranked.append(row)
    ranked.sort(key=lambda r: (-r['score'], r['gtype'], r['group']))
    by_type = {}
    for gtype in GTYPES:
        rows = [r for r in ranked if r['gtype'] == gtype]
        by_type[gtype] = dict(groups=len(rows), lost_any=sum(r['lost_any'] for r in rows), gate_failed_any=sum(r['gate_lost_any'] for r in rows),
                              sloppy_below_2pct=sum(r['score'] < .02 for r in rows))
    return dict(experiment='E132a', delta=DELTA, protocol=dict(seconds=SECONDS, window_seconds=WINDOW), baseline=baseline,
                completed_groups=len(ranked), by_type=by_type, ranked=ranked, task_errors=errors,
                limits='Coherent log-multiplier shifts of one group at a time; interactions between groups are not measured; '
                       'class membership is a naming heuristic; E071 network, E071 gains and sensory configuration only.')


def sensitivity_markdown(board, top=18):
    if 'error' in board:
        return board['error'] + '\n'
    b = board['baseline']
    lines = [f"baseline: {b['median_hz']:.4f} Hz, min cycles {['%.5f' % x for x in b['min_cycles_rad']]}, gate passed {b['gate_passed']}", '',
             '| type | groups | lost at +/-5% | gate failed | sloppy (<2% change) |', '|---|---|---|---|---|']
    for gtype, row in board['by_type'].items():
        lines.append(f"| {gtype} | {row['groups']} | {row['lost_any']} | {row['gate_failed_any']} | {row['sloppy_below_2pct']} |")
    lines += ['', f'stiffest groups (score 100 = rhythm lost; otherwise the largest |log| change of frequency or regional cycle):', '',
              '| rank | type | group | coordinates | score | plus | minus |', '|---|---|---|---|---|---|---|']
    def cell(r):
        return 'n/a' if r is None else ('LOST' if r['lost'] else f"{r['median_hz']:.3f} Hz")
    for rank, row in enumerate(board['ranked'][:top], 1):
        lines.append(f"| {rank} | {row['gtype']} | {row['group']} | {row['coordinates']} | {row['score']:.3f} | {cell(row.get('plus'))} | {cell(row.get('minus'))} |")
    return '\n'.join(lines) + '\n'


def report(run_dir):
    board = sensitivity_board(run_dir)
    sb.write_json(Path(run_dir)/'sensitivity.json', board)
    (Path(run_dir)/'sensitivity.md').write_text(sensitivity_markdown(board))
    return board


# ---------------------------------------------------------------- coordinator and preflight

def prepare(run_dir, vault):
    run_dir = Path(run_dir)
    (run_dir/'logs').mkdir(parents=True, exist_ok=True)
    (run_dir/'results').mkdir(exist_ok=True)
    if not (run_dir/'models.json').exists():
        sb.write_json(run_dir/'models.json', sb.resolve_models(vault, REPO, run_dir/'models', only=[MODEL]))
    if not (run_dir/'inputs.json').exists():
        sb.write_json(run_dir/'inputs.json', sb.resolve_inputs(vault))
    models = json.loads((run_dir/'models.json').read_text())
    if models[MODEL]['status'] != 'ok':
        raise FileNotFoundError(f"E071 model unavailable: {models[MODEL].get('error')}")
    groups = enumerate_groups(network_masks(models[MODEL]['path']))
    sb.write_json(run_dir/'groups.json', groups)
    return groups


def execute(run_dir, tasks, module, cpu, allowance_end, retry_errors, started):
    """Run tasks on pinned workers until done; admission closes at allowance_end or on an early-abort condition."""
    run_dir = Path(run_dir)
    pending = [t for t in tasks if not sb.task_done(run_dir, t['id'], retry_errors)]
    running, free = {}, list(range(len(cpu)))
    finished = errors = 0
    first_statuses = []
    abort_reason = None
    heartbeat = 0.
    while True:
        for slot, (process, log, spec) in list(running.items()):
            if process.poll() is None:
                continue
            log.close()
            del running[slot]
            free.append(slot)
            path = run_dir/'results'/f"{spec['id']}.json"
            if not path.exists():
                sb.write_json(path, dict(spec, status='error', error=f'worker exit code {process.returncode} without a record'))
            status = json.loads(path.read_text()).get('status')
            finished += 1
            errors += status != 'ok'
            if len(first_statuses) < 12:
                first_statuses.append(status)
            if (spec['kind'] == 'baseline' and status != 'ok') or (len(first_statuses) >= 12 and all(s != 'ok' for s in first_statuses)):
                abort_reason = 'baseline failed or the first twelve tasks all failed; admission stopped (see task logs)'
        admitting = abort_reason is None and time.monotonic() < allowance_end
        if admitting:
            while pending and free:
                spec = pending.pop(0)
                slot = free.pop(0)
                process, log = sb.launch(run_dir, spec, cpu[slot], module=module)
                running[slot] = (process, log, spec)
        else:
            pending = []
        if not pending and not running:
            break
        if time.monotonic() - heartbeat > 30:
            heartbeat = time.monotonic()
            sb.write_json(run_dir/'progress.json', dict(updated=sb.now_utc(), finished=finished, errors=errors, running=len(running), pending=len(pending),
                                                        elapsed_minutes=(time.monotonic() - started) / 60, admission_open=admitting, abort_reason=abort_reason))
        time.sleep(1.)
    return dict(finished=finished, errors=errors, abort_reason=abort_reason)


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
    groups = prepare(run_dir, Path(args.vault))
    tasks = make_tasks(groups)
    sb.write_json(run_dir/'tasks.json', tasks)
    cpu = sb.cpu_groups(args.workers)
    allowance_end = time.monotonic() + 60. * args.allowance_minutes
    started = time.monotonic()
    print(json.dumps(dict(groups=len(groups), tasks=len(tasks), workers=len(cpu), allowance_minutes=args.allowance_minutes)), flush=True)
    state = execute(run_dir, tasks, 'scripts.gait_sensitivity', cpu, allowance_end, args.retry_errors, started)
    finished, errors, abort_reason = state['finished'], state['errors'], state['abort_reason']
    board = report(run_dir)
    complete = all(sb.task_done(run_dir, t['id'], True) for t in tasks)
    sb.write_json(run_dir/'budget_receipt.json', dict(status='finished', elapsed_minutes=(time.monotonic() - started) / 60, allowance_minutes=args.allowance_minutes,
                                                      tasks_planned=len(tasks), task_errors=errors, all_tasks_complete=complete, abort_reason=abort_reason))
    print(sensitivity_markdown(board), flush=True)
    print(json.dumps(dict(finished=True, report=str(run_dir/'sensitivity.md'), complete=complete)), flush=True)
    return 0


def smoke(run_dir):
    """Worker-side preflight probe: build the context, apply one real group shift, time the rollout."""
    ctx, spec, masks = worker_context(run_dir)
    from r_elegans.brain.joint_autonomous_fit import apply_joint_offsets
    groups = enumerate_groups(masks)
    probe = next(g for g in groups if g['gtype'] == 'chem_out')
    params = apply_joint_offsets(ctx['params'], group_offsets(masks, probe['gtype'], probe['group'], DELTA), spec)
    timings = []
    for seconds in (3., 6.):
        t0 = time.monotonic()
        trace = sb.make_run(ctx, .002, .1, 0., False)(params, np.linspace(0, seconds, 121), ctx['gains'])
        timings.append(dict(seconds=seconds, wall_seconds=time.monotonic() - t0, finite=bool(np.isfinite(np.asarray(trace['dense_joints'])).all())))
    return dict(groups=len(groups), counts={k: sum(1 for g in groups if g['gtype'] == k) for k in GTYPES}, probe=probe, timings=timings)


def preflight(args):
    import subprocess
    run_dir = Path(args.output_dir).resolve()
    run_dir.mkdir(parents=True, exist_ok=True)
    print('PREFLIGHT', run_dir, flush=True)
    try:
        groups = prepare(run_dir, Path(args.vault))
    except Exception as error:
        print(f'FAIL inputs: {type(error).__name__}: {error}')
        return 1
    counts = {k: sum(1 for g in groups if g['gtype'] == k) for k in GTYPES}
    print(f'  groups: {len(groups)} {counts}')
    command = [sys.executable, '-u', '-m', 'scripts.gait_sensitivity', 'smoke-worker', '--run-dir', str(run_dir)]
    result = subprocess.run(command, cwd=REPO, env=sb.worker_environment(), capture_output=True, text=True)
    if result.returncode != 0:
        print('FAIL smoke:', (result.stdout + result.stderr)[-1500:])
        return 1
    record = json.loads(result.stdout.strip().splitlines()[-1])
    rate = record['timings'][1]['wall_seconds'] / record['timings'][1]['seconds']
    per_run_min = rate * SECONDS / 60
    workers = len(sb.cpu_groups(args.workers))
    total_runs = 1 + 2 * len(groups)
    print(f"  probe group {record['probe']}; 3 s run {record['timings'][0]['wall_seconds']:.0f} s (incl. compile), 6 s run {record['timings'][1]['wall_seconds']:.0f} s; finite {all(t['finite'] for t in record['timings'])}")
    print(f'  steady rate {rate:.2f} s wall per simulated second; one {SECONDS:.0f} s run is about {per_run_min:.1f} min per worker')
    print(f'  {total_runs} runs on {workers} workers is about {total_runs * per_run_min / workers:.0f} min wall (plus setup); the allowance admits tasks for {args.allowance_minutes:.0f} min')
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
        p.add_argument('--allowance-minutes', type=float, default=180.)
        if name == 'run':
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
    print(sensitivity_markdown(report(args.run_dir)))
    return 0


if __name__ == '__main__':
    sys.exit(main())
