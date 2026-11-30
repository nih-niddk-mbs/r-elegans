"""E135: start/stop control-authority map for the polarity-compliant E071 gait platform (E134 base).

Question (H1.2, the hard gate for behavior): can a transient sensory cue suppress the gait, and if so with what sensory drive and
through which connection groups, while the baseline gait stays valid?
  A  cue channel x chemical-gain probes: a 2 s cue pulse at t = 20 s in a 50 s run, for diacetyl (AWA), benzaldehyde (AWC, signed
     inhibitory) and NaCl (ASEL/ASER), at chemical gain multipliers well beyond the E071 value, on the E134 base and on E071
  B  with the strongest probe from A, every connection group of a hand-listed set of pathway classes is scaled by x2 and x0.5
     (incoming, outgoing chemical strengths and gap junctions); eligible = pre-cue gait gate still passed
  C  greedy prefix accumulation of the groups that raise suppression (largest prefix with the best suppression and a valid gait)
  D  the real H1.2 90 s protocol (2 s STOP then 2 s START, repeated checks) on the best configuration, the unshifted base and no-cue
Suppression S = 1 - (maximum joint peak-to-peak range in 30-40 s) / (range in 10-20 s). The H1.2 rest criterion is a range <= 1e-4 rad.
No parameter is trained; sensory gain multipliers above the E071 value are a measurement of the drive a cue would need, not a
claim of physiological sensitivity. Polarity compliance of the base is carried through unchanged.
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
from scripts import gait_ensemble as ge
from scripts import gait_sensitivity as gs

REPO = sb.REPO
BASE_RECORD = REPO/'experiments/records/E134-server-summary.json'
CUES = {'diacetyl': (1., 0., 0.), 'benzaldehyde': (0., 1., 0.), 'NaCl': (0., 0., 10000.)}
BACKGROUND = (0., 0., 50000.)
GAINS = (2., 10., 30., 100., 300., 1000.)
ONSET, OFFSET, DURATION = 20., 22., 50.
PRE, POST, LATE = (10., 20.), (30., 40.), (40., 50.)
REST_RANGE_RAD = 1e-4
EDGE_SHIFT = math.log(2.)
EDGE_SHIFTS = (math.log(2.), math.log(4.))        # tested in both directions: x2, x0.5, x4, x0.25
PATHWAY_CLASSES = ('ASE', 'AWA', 'AWC', 'AIY', 'AIA', 'AIB', 'AIZ', 'RIA', 'RIB', 'RIM', 'RIS', 'RIV', 'RIC', 'AVA', 'AVB', 'AVD', 'AVE', 'PVC',
                   'SMDD', 'SMDV', 'SMBD', 'SMBV', 'RMD', 'RMDD', 'RMDV', 'RME', 'SAAD', 'SAAV', 'SIAD', 'SIAV', 'DVA', 'AVK', 'RID', 'RIF')
PATHWAY_GTYPES = ('chem_in', 'chem_out', 'gap')
MIN_USEFUL_GAIN_IN_S = .01
MAX_PREFIX_ROUNDS = 2
DELTA_THRESHOLD = .01


# ---------------------------------------------------------------- pure helpers

def load_base_spec(path=BASE_RECORD):
    recipe = json.loads(Path(path).read_text())['final_base_recipe']
    return dict(members=list(recipe['polarity_members']), edges=[list(e) for e in recipe['extra_flipped_edges_post_pre']],
                cca1=float(recipe['cca1_log_shift']))


def cue_rows(channel, dose=1., onset=ONSET, offset=OFFSET, duration=DURATION):
    """Piecewise-constant bath: background, the cue between onset and offset, background again."""
    if channel is None:
        return [0., duration], [list(BACKGROUND), list(BACKGROUND)]
    cue = np.array(CUES[channel]) * dose
    rows = [list(BACKGROUND), list(np.array(BACKGROUND) + cue), list(BACKGROUND), list(BACKGROUND)]
    return [0., onset, offset, duration], rows


def window_trace(trace, a, b):
    t = np.asarray(trace['dense_time_s'])
    mask = (t >= a - 1e-12) & (t < b - 1e-12)
    return {k: np.asarray(v)[mask] for k, v in trace.items() if np.asarray(v).shape[:1] == t.shape}


def max_range(q):
    q = np.asarray(q)
    return float(np.max(np.ptp(q, axis=0))) if len(q) else 0.


def regional_ranges(q):
    q = np.asarray(q)
    return [float(np.max(np.ptp(q[:, idx], axis=0))) for idx in np.array_split(np.arange(q.shape[1]), 3)]


def probe_metrics(trace, gait_fn):
    """Suppression and recovery of one probe run; gait_fn(trace window) -> dict(passed=...) judges the pre-cue gait."""
    t = np.asarray(trace['dense_time_s'])
    q = np.asarray(trace['dense_joints'])
    if not np.isfinite(q).all() or t[-1] < DURATION - 1e-9:
        raise ValueError('Finite complete probe trajectory required')
    pre, post, late = (max_range(q[(t >= a - 1e-12) & (t < b - 1e-12)]) for a, b in (PRE, POST, LATE))
    gait = gait_fn(window_trace(trace, *PRE))
    clip = lambda x: float(min(1., max(-1., x)))
    return dict(pre_range_rad=pre, post_range_rad=post, late_range_rad=late,
                suppression_post=clip(1. - post / max(pre, 1e-12)), suppression_late=clip(1. - late / max(pre, 1e-12)),
                rest_passed=bool(post <= REST_RANGE_RAD), post_regional_range_rad=regional_ranges(q[(t >= POST[0] - 1e-12) & (t < POST[1] - 1e-12)]),
                gait_pre=gait, gait_pre_passed=bool(gait.get('passed')), max_abs_joint_rad=float(np.max(np.abs(q))))


def task_row(task_id, stage, spec, protocol='probe', channel=None, gain0=None, shifts=None, **extra):
    return dict(id=task_id, kind='control', stage=stage, spec=spec, protocol=protocol, channel=channel, gain0=gain0, shifts=shifts or [], **extra)


def stage_a_tasks(base_spec, e071_spec):
    tasks = []
    for model, spec in (('base', base_spec), ('e071', e071_spec)):
        tasks.append(task_row(f'A__{model}__sham', 'A', spec, channel=None, gain0=GAINS[0], model=model))
        for channel in CUES:
            for gain in GAINS:
                tasks.append(task_row(f'A__{model}__{channel}__g{gain:g}', 'A', spec, channel=channel, gain0=gain, model=model))
    return tasks


def metrics_of(record):
    return record.get('metrics') or {}


def best_probe(records, model='base'):
    """Highest post-cue suppression among probes whose pre-cue gait is intact (ties: smaller gain)."""
    best = None
    for channel in CUES:
        for gain in GAINS:
            r = records.get(f'A__{model}__{channel}__g{gain:g}')
            m = metrics_of(r) if r else {}
            if not m or not m.get('gait_pre_passed'):
                continue
            key = (m['suppression_post'], -gain)
            if best is None or key > best[0]:
                best = (key, channel, gain)
    return None if best is None else dict(channel=best[1], gain=best[2], suppression_post=best[0][0])


def pathway_groups(groups):
    return [g for g in groups if g['gtype'] in PATHWAY_GTYPES and g['group'] in PATHWAY_CLASSES]


def stage_b_tasks(base_spec, probe, groups):
    tasks = []
    for row in pathway_groups(groups):
        for magnitude in EDGE_SHIFTS:
            for sign, tag in ((1, 'p'), (-1, 'm')):
                tasks.append(task_row(f"B__{row['gtype']}__{row['group']}__{tag}{round(math.exp(magnitude)):d}", 'B', base_spec, channel=probe['channel'], gain0=probe['gain'],
                                      shifts=[[row['gtype'], row['group'], sign * magnitude]], coordinates=row['coordinates']))
    return tasks


def ranked_gains(records, reference):
    """Groups whose scaling raises suppression with the pre-cue gait intact, best first; one shift per group (its best)."""
    rows = []
    for task_id, r in records.items():
        if task_id.startswith('B__'):
            m = metrics_of(r)
            if m and m.get('gait_pre_passed'):
                delta = m['suppression_post'] - reference
                if delta >= DELTA_THRESHOLD:
                    rows.append((delta, task_id, r['shifts'][0]))
    rows.sort(key=lambda row: (-row[0], row[1]))
    seen, unique = set(), []
    for row in rows:
        key = (row[2][0], row[2][1])
        if key not in seen:
            seen.add(key)
            unique.append(row)
    return unique


def stage_c_tasks(base_spec, probe, ordered_shifts, round_no, accepted):
    sizes = ge.prefix_sizes(len(ordered_shifts))
    return [task_row(f'C__r{round_no}__{k:03d}', 'C', base_spec, channel=probe['channel'], gain0=probe['gain'],
                     shifts=[list(s) for s in accepted] + [list(s) for s in ordered_shifts[:k]]) for k in sizes]


def best_prefix(records, round_no, sizes):
    best = None
    for k in sizes:
        r = records.get(f'C__r{round_no}__{k:03d}')
        m = metrics_of(r) if r else {}
        if m and m.get('gait_pre_passed') and (best is None or m['suppression_post'] > best[1]):
            best = (k, m['suppression_post'])
    return best


def stage_d_tasks(base_spec, e071_spec, probe, shifts):
    configs = [('best', base_spec, shifts), ('base', base_spec, []), ('e071', e071_spec, [])]
    tasks = []
    for label, spec, sh in configs:
        for protocol in ('h12-nominal', 'h12-sham'):
            tasks.append(task_row(f'D__{label}__{protocol}', 'D', spec, protocol=protocol, channel=probe['channel'], gain0=probe['gain'], shifts=sh))
    return tasks


# ---------------------------------------------------------------- worker (JAX)

def make_world(row):
    import jax.numpy as jnp
    from r_elegans import behavior_control as bc
    from r_elegans.body.embodied_sensory import ChemicalBathSchedule, validate_chemical_world
    if row['protocol'] == 'probe':
        times, rows = cue_rows(row['channel'])
        world = ChemicalBathSchedule(jnp.asarray(times), jnp.asarray(np.asarray(rows)))
        validate_chemical_world(world)
        return world, DURATION, None
    protocol = bc.ControlProtocol(sham=row['protocol'] == 'h12-sham')
    return bc.bath_schedule(protocol), protocol.duration, protocol


def run_task(run_dir, row):
    started = time.monotonic()
    ctx, jspec, masks = gs.worker_context(run_dir)
    _, sign, reversal, contra, determined = ge.polarity_arrays(run_dir)
    run_ctx, params, flip = ge.build_spec_context(ctx, dict(spec=row['spec']), masks, sign, reversal, contra, jspec)
    if row.get('shifts'):
        from r_elegans.brain.joint_autonomous_fit import apply_joint_offsets
        offsets = np.sum([gs.group_offsets(masks, g, grp, d) for g, grp, d in row['shifts']], axis=0)
        params = apply_joint_offsets(params, offsets, jspec)
    gains = np.array(ctx['gains'], dtype=float)
    if row.get('gain0'):
        gains[0] = row['gain0']
    world, duration, protocol = make_world(row)
    run_ctx = dict(run_ctx, world=world)
    trace = sb.make_run(run_ctx, .002, .1, 0., False)(params, np.linspace(0, duration, 121), gains)
    record = dict(row, edges_flipped=int(flip.sum()), compliance=ge.compliance_of(row['spec'], contra, determined, masks['ids']))
    if protocol is None:
        def gait(window):
            amp, body, _ = sb.score_trace(window, run_ctx, 5.)
            gate = sb.absolute_gate(dict(amplitude=amp, body_frequency=body))
            freqs = [f for f in sb.regional_frequencies(body) if f is not None]
            return dict(passed=gate['passed'], median_hz=float(np.median(freqs)) if freqs else None, min_cycles_rad=amp['minimum_cycle_excursions_rad'])
        record['metrics'] = probe_metrics(trace, gait)
    else:
        from r_elegans import behavior_control as bc
        record['metrics'] = bc.metrics(trace, protocol)
        q = np.asarray(trace['dense_joints'])
        t = np.asarray(trace['dense_time_s'])
        # the STOP cue starts at 40 s: runs with and without cues must be identical before it
        record['pre_cue_joints_sha256'] = hashlib.sha256(np.ascontiguousarray(q[t < 40.]).tobytes()).hexdigest()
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
    masks = gs.network_masks(row['path'])
    groups = gs.enumerate_groups(masks)
    return load_base_spec(), dict(members=[], edges=[], cca1=0.), groups


def batch(run_dir, tasks, cpu, allowance_end, retry_errors, started):
    """Write the task files and run them on pinned workers using THIS module's task runner."""
    ge.write_tasks(run_dir, tasks)
    return gs.execute(run_dir, tasks, 'scripts.gait_control', cpu, allowance_end, retry_errors, started)


def run_stages(run_dir, base_spec, e071_spec, groups, cpu, allowance_end, started, retry_errors):
    run_dir = Path(run_dir)
    decisions = dict(stages={}, errors=[])
    def finish(stage, **info):
        decisions['stages'][stage] = info
        sb.write_json(run_dir/'decisions.json', decisions)
    state = batch(run_dir, stage_a_tasks(base_spec, e071_spec), cpu, allowance_end, retry_errors, started)
    records = ge.load_records(run_dir)
    probe = best_probe(records, 'base')
    fallback = probe is None
    if fallback:
        probe = dict(channel='NaCl', gain=GAINS[-1], suppression_post=0.)
    finish('A', errors=state['errors'], abort_reason=state['abort_reason'], probe=probe,
           note='no probe kept the pre-cue gait intact; NaCl at the largest gain is used' if fallback else None)
    if state['abort_reason']:
        decisions['errors'].append('aborted in stage A: ' + state['abort_reason'])
        sb.write_json(run_dir/'decisions.json', decisions)
        return decisions
    reference = metrics_of(records.get(f"A__base__{probe['channel']}__g{probe['gain']:g}", {})).get('suppression_post', 0.)
    shifts = []
    best_s = reference
    try:
        batch(run_dir, stage_b_tasks(base_spec, probe, groups), cpu, allowance_end, retry_errors, started)
        records = ge.load_records(run_dir)
        ordered = ranked_gains(records, reference)
        finish('B', reference_suppression=reference, groups_with_gain=len(ordered), top=[dict(id=i, delta=d) for d, i, _ in ordered[:10]])
        remaining = [s for _, _, s in ordered]
        for round_no in range(1, MAX_PREFIX_ROUNDS + 1):
            if not remaining or time.monotonic() >= allowance_end:
                break
            tasks = stage_c_tasks(base_spec, probe, remaining, round_no, shifts)
            batch(run_dir, tasks, cpu, allowance_end, retry_errors, started)
            records = ge.load_records(run_dir)
            pick = best_prefix(records, round_no, ge.prefix_sizes(len(remaining)))
            if not pick or pick[1] < best_s + DELTA_THRESHOLD:
                break
            shifts = shifts + [list(s) for s in remaining[:pick[0]]]
            best_s = pick[1]
            remaining = remaining[pick[0]:]
        finish('C', shifts=len(shifts), suppression=best_s)
    except Exception as error:
        decisions['errors'].append(f'stage B/C failed: {type(error).__name__}: {error}')
        finish('C', failed=True, traceback=traceback.format_exc()[-1500:])
    try:
        state_d = batch(run_dir, stage_d_tasks(base_spec, e071_spec, probe, shifts), cpu, float('inf'), retry_errors, started)
        finish('D', errors=state_d['errors'], abort_reason=state_d['abort_reason'])
    except Exception as error:
        decisions['errors'].append(f'stage D failed: {type(error).__name__}: {error}')
        finish('D', failed=True, traceback=traceback.format_exc()[-1500:])
    decisions['best'] = dict(probe=probe, shifts=shifts, suppression_post=best_s)
    sb.write_json(run_dir/'decisions.json', decisions)
    return decisions


# ---------------------------------------------------------------- report (pure)

def build_board(run_dir):
    run_dir = Path(run_dir)
    records = ge.load_records(run_dir)
    decisions = json.loads((run_dir/'decisions.json').read_text()) if (run_dir/'decisions.json').exists() else {}
    board = dict(experiment='E135', decisions=decisions)
    table = []
    for model in ('base', 'e071'):
        sham = metrics_of(records.get(f'A__{model}__sham', {}))
        for channel in CUES:
            for gain in GAINS:
                m = metrics_of(records.get(f'A__{model}__{channel}__g{gain:g}', {}))
                if m:
                    table.append(dict(model=model, channel=channel, gain=gain, suppression_post=m['suppression_post'], suppression_late=m['suppression_late'],
                                      post_range_rad=m['post_range_rad'], pre_range_rad=m['pre_range_rad'], gait_pre_passed=m['gait_pre_passed'],
                                      sham_suppression_post=sham.get('suppression_post')))
    board['stage_A'] = table
    reference = decisions.get('stages', {}).get('A', {}).get('probe', {})
    ref_s = metrics_of(records.get(f"A__base__{reference.get('channel')}__g{reference.get('gain', 0):g}", {})).get('suppression_post', 0.) if reference else 0.
    rows = []
    for task_id, r in records.items():
        if task_id.startswith('B__') and metrics_of(r):
            m = r['metrics']
            rows.append(dict(id=task_id, delta=m['suppression_post'] - ref_s, suppression_post=m['suppression_post'], gait_pre_passed=m['gait_pre_passed']))
    rows.sort(key=lambda x: (-x['delta'], x['id']))
    board['stage_B'] = dict(reference_suppression=ref_s, groups_run=len(rows), gait_kept=sum(r['gait_pre_passed'] for r in rows), top=rows[:25])
    board['stage_C'] = [dict(id=i, suppression_post=metrics_of(r)['suppression_post'], gait_pre_passed=metrics_of(r)['gait_pre_passed'], shifts=len(r['shifts']))
                        for i, r in sorted(records.items()) if i.startswith('C__') and metrics_of(r)]
    final = {}
    for task_id, r in records.items():
        if task_id.startswith('D__'):
            m = r['metrics']
            final[task_id] = dict(control_passed=m.get('control_passed'), swimming_passed=m.get('swimming_passed'), initial_movement_passed=m.get('initial_movement_passed'),
                                  rest_ranges_rad=[w['maximum_raw_joint_range_rad'] for w in m.get('off', [])],
                                  rest_passed=[w['passed'] for w in m.get('off', [])], on_passed=[w['passed'] for w in m.get('on', [])],
                                  latencies=m.get('transition_latencies'), safety=m.get('safety_passed'), pre_cue_sha=r.get('pre_cue_joints_sha256'))
    for label in ('best', 'base', 'e071'):
        nominal, sham = final.get(f'D__{label}__h12-nominal'), final.get(f'D__{label}__h12-sham')
        if nominal and sham:
            nominal['pre_cue_identical_to_no_cue'] = bool(nominal['pre_cue_sha'] and nominal['pre_cue_sha'] == sham['pre_cue_sha'])
    board['stage_D'] = final
    board['errors'] = [dict(id=r['id'], error=str(r.get('error'))[:200]) for r in (json.loads(p.read_text()) for p in sorted((run_dir/'results').glob('*.json'))) if r.get('status') != 'ok']
    return board


def board_markdown(board):
    lines = ['## A. cue channel x chemical gain (post-cue suppression S; pre-cue gait intact?)', '', '| model | channel | gain | S post | S late | post range (rad) | pre-cue gait | sham S |', '|---|---|---|---|---|---|---|---|']
    for r in board['stage_A']:
        sham = 'n/a' if r['sham_suppression_post'] is None else '%.4f' % r['sham_suppression_post']
        lines.append('| %s | %s | %g | %.4f | %.4f | %.5f | %s | %s |' % (r['model'], r['channel'], r['gain'], r['suppression_post'], r['suppression_late'], r['post_range_rad'], r['gait_pre_passed'], sham))
    d = board.get('decisions', {}).get('stages', {})
    lines += ['', 'probe chosen: %s' % d.get('A', {}).get('probe'), '', '## B. pathway groups scaled x2 / x0.5 under the chosen probe', '',
              'reference suppression %.4f; groups run %s; pre-cue gait kept in %s' % (board['stage_B']['reference_suppression'], board['stage_B']['groups_run'], board['stage_B']['gait_kept']), '',
              '| group run | change in S | S post | pre-cue gait |', '|---|---|---|---|']
    for r in board['stage_B']['top']:
        lines.append('| %s | %+.4f | %.4f | %s |' % (r['id'], r['delta'], r['suppression_post'], r['gait_pre_passed']))
    lines += ['', '## C. accumulation (prefixes of the best groups)', '', '| run | groups | S post | pre-cue gait |', '|---|---|---|---|']
    for r in board['stage_C']:
        lines.append('| %s | %s | %.4f | %s |' % (r['id'], r['shifts'], r['suppression_post'], r['gait_pre_passed']))
    lines += ['', 'accumulation result: %s' % d.get('C'), '', '## D. H1.2 90 s protocol (STOP then START)', '']
    for k, v in sorted(board['stage_D'].items()):
        lines.append('- %s: control_passed %s, swimming_passed %s, initial movement %s, rest ranges %s, rest passed %s, on-window gates %s, latencies %s, pre-cue identical to no-cue %s' %
                     (k, v['control_passed'], v['swimming_passed'], v['initial_movement_passed'], ['%.2e' % x for x in v['rest_ranges_rad']], v['rest_passed'], v['on_passed'], v['latencies'], v.get('pre_cue_identical_to_no_cue')))
    if board['decisions'].get('errors'):
        lines += ['', 'stage errors: ' + '; '.join(board['decisions']['errors'])]
    lines += ['', 'task errors: %d' % len(board['errors'])]
    return '\n'.join(lines) + '\n'


def report(run_dir):
    board = build_board(run_dir)
    sb.write_json(Path(run_dir)/'control.json', board)
    (Path(run_dir)/'control.md').write_text(board_markdown(board))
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
    base_spec, e071_spec, groups = prepare(run_dir, Path(args.vault))
    ge.polarity_arrays(run_dir)
    cpu = sb.cpu_groups(args.workers)
    started = time.monotonic()
    allowance_end = started + 60. * args.allowance_minutes
    print(json.dumps(dict(pathway_groups=len(pathway_groups(groups)), workers=len(cpu), admission_allowance_minutes=args.allowance_minutes)), flush=True)
    decisions = run_stages(run_dir, base_spec, e071_spec, groups, cpu, allowance_end, started, args.retry_errors)
    board = report(run_dir)
    sb.write_json(run_dir/'budget_receipt.json', dict(status='finished', elapsed_minutes=(time.monotonic() - started) / 60, allowance_minutes=args.allowance_minutes,
                                                      task_errors=len(board['errors']), stage_errors=decisions.get('errors')))
    print(board_markdown(board), flush=True)
    print(json.dumps(dict(finished=True, report=str(run_dir/'control.md'))), flush=True)
    return 0


def smoke(run_dir):
    ctx, jspec, masks = gs.worker_context(run_dir)
    _, sign, reversal, contra, determined = ge.polarity_arrays(run_dir)
    base_spec = load_base_spec()
    row = task_row('smoke', 'A', base_spec, channel='NaCl', gain0=100., shifts=[['chem_out', 'AVA', EDGE_SHIFT]])
    run_ctx, params, flip = ge.build_spec_context(ctx, dict(spec=base_spec), masks, sign, reversal, contra, jspec)
    from r_elegans.brain.joint_autonomous_fit import apply_joint_offsets
    params = apply_joint_offsets(params, gs.group_offsets(masks, 'chem_out', 'AVA', EDGE_SHIFT), jspec)
    world, duration, _ = make_world(row)
    run_ctx = dict(run_ctx, world=world)
    gains = np.array(ctx['gains'], dtype=float)
    gains[0] = 100.
    timings = []
    for seconds in (3., 6.):
        t0 = time.monotonic()
        trace = sb.make_run(run_ctx, .002, .1, 0., False)(params, np.linspace(0, seconds, 121), gains)
        timings.append(dict(seconds=seconds, wall_seconds=time.monotonic() - t0, finite=bool(np.isfinite(np.asarray(trace['dense_joints'])).all())))
    return dict(base_members=len(base_spec['members']), base_edges=len(base_spec['edges']), pathway_groups=len(pathway_groups(gs.enumerate_groups(masks))),
                edges_flipped=int(flip.sum()), timings=timings)


def preflight(args):
    import subprocess
    run_dir = Path(args.output_dir).resolve()
    run_dir.mkdir(parents=True, exist_ok=True)
    print('PREFLIGHT', run_dir, flush=True)
    try:
        base_spec, e071_spec, groups = prepare(run_dir, Path(args.vault))
    except Exception as error:
        print(f'FAIL inputs: {type(error).__name__}: {error}')
        return 1
    print(f"  E134 base recipe: {len(base_spec['members'])} polarity groups, {len(base_spec['edges'])} extra edges, CCA1 {base_spec['cca1']:+.2f}; pathway groups {len(pathway_groups(groups))}")
    result = subprocess.run([sys.executable, '-u', '-m', 'scripts.gait_control', 'smoke-worker', '--run-dir', str(run_dir)], cwd=REPO,
                            env=sb.worker_environment(), capture_output=True, text=True)
    if result.returncode != 0:
        print('FAIL smoke:', (result.stdout + result.stderr)[-1500:])
        return 1
    record = json.loads(result.stdout.strip().splitlines()[-1])
    timed = record['timings'][-1]
    rate = timed['wall_seconds'] / timed['seconds']
    workers = len(sb.cpu_groups(args.workers))
    per_probe = rate * DURATION / 60
    runs = len(stage_a_tasks({}, {})) + 2 * len(pathway_groups(groups)) + 12
    print(f"  smoke: 3 s run {record['timings'][0]['wall_seconds']:.0f} s, 6 s run {timed['wall_seconds']:.0f} s, finite {all(t['finite'] for t in record['timings'])}")
    print(f'  steady rate {rate:.2f} s per simulated second; a 50 s probe is about {per_probe:.1f} min; about {runs} stage A-C runs is about {runs * per_probe / workers:.0f} min on {workers} workers, plus stage D (six 90 s runs)')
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
