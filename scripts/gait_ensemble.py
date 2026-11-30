"""E134: adaptive search for an ensemble of behavior-valid, polarity-compliant, robust gait candidates around E071.

Stages (each a batch of pinned-worker tasks; decisions are recomputed from the result files, so a restart resumes):
  1  full E071 protocol on the E071 control and on the polarity base (E132b safe groups), plus a CCA1 density line search
     (40 s protocol) that picks the frequency retune with the largest margin
  2  polarity completion: each remaining contradicting edge individually on the base, then the acceptable edges added in
     parallel prefix batches (largest passing prefix wins), up to three rounds
  4  ensemble sampling: random noise confined to the sloppy subspace (connection strengths and non-RMD densities) around
     the completed base, until the admission allowance ends; records the pass fraction by perturbation size
  5  full E071 protocol on the base and the top sampled members (no admission cutoff: validation finishes)
Gates, rollout and scoring are those of scripts/behavior_scoreboard.py (E071 protocol). No parameters are trained; polarity is
a soft prior (reported, never required); the RMDL/RMDR densities and the global channel balance are never perturbed except
through the explicit CCA1 knob.
"""
import argparse
import json
import math
import os
from pathlib import Path
import sys
import time
import traceback

import numpy as np

from scripts import behavior_scoreboard as sb
from scripts import gait_sensitivity as gs
from scripts import gait_subspace as ss

REPO = sb.REPO
BAND_HZ = (1.62, 1.98)
TAIL_FLOOR_RAD = .003
CCA1 = gs.CHANNEL_NAMES.index('CCA1')
CCA1_GRID = (-.02, -.01, 0., .01, .02, .03, .04, .05, .06, .08)
ACCEPT_MARGIN = .3
SAMPLING_GRID = ((.02, .05), (.05, .10), (.05, 0.), (0., .10), (.03, .05))     # (sigma on edges, sigma on non-RMD densities)
TOP_MEMBERS = 10
MAX_COMPLETION_ROUNDS = 3
SAMPLES_PER_PAIR = 1000


# ---------------------------------------------------------------- specs and metrics (pure)

def edge_key(edge):
    return f'{int(edge[0])}_{int(edge[1])}'


def flip_mask_for(spec, contra, ids):
    mask = ss.union_mask(contra, ids, spec.get('members', [])) if spec.get('members') else np.zeros_like(contra)
    for post, pre in spec.get('edges', []):
        mask[int(post), int(pre)] = True
    return mask & contra


def compliance_of(spec, contra, determined, ids):
    flipped = int(flip_mask_for(spec, contra, ids).sum())
    return float(1. - (contra.sum() - flipped) / max(1, determined.sum()))


def sample_offsets(masks, sigma_edges, sigma_dens, seed):
    """Noise confined to the sloppy subspace: edges and non-RMD densities (RMDL/RMDR densities are never touched)."""
    rng = np.random.default_rng(900000 + int(seed))
    ci = np.nonzero(masks['channels'])
    a, b, c = ci[0].size, int(masks['chemical'].sum()), int(np.triu(masks['gap'], 1).sum())
    rmd = np.zeros(len(masks['ids']), bool)
    rmd[ss.rmd_cells(masks['ids'])] = True
    densities = np.where(rmd[ci[0]], 0., rng.normal(0., sigma_dens, a) if sigma_dens else 0.) * np.ones(a)
    edges = rng.normal(0., sigma_edges, b + c) if sigma_edges else np.zeros(b + c)
    return np.concatenate([densities, edges])


def record_metrics(record):
    """Gate, frequency band margin and tail margin of one result record (margin 1.0 = 0.10 Hz and 0.0015 rad)."""
    m = gs.run_metrics(record)
    out = dict(lost=m['lost'], gate_passed=m['gate_passed'], median_hz=m['median_hz'], min_cycles_rad=m['min_cycles_rad'])
    freqs = [f for f in sb.regional_frequencies(record['body_frequency']) if f is not None]
    if m['lost'] or len(freqs) != 6:
        out.update(margin=None, freq_margin_hz=None, tail_margin_rad=None)
        return out
    freq_margin = min(min(freqs) - BAND_HZ[0], BAND_HZ[1] - max(freqs))
    tail_margin = min(m['min_cycles_rad']) - TAIL_FLOOR_RAD
    out.update(freq_margin_hz=freq_margin, tail_margin_rad=tail_margin, margin=min(freq_margin / .10, tail_margin / .0015, 2.))
    return out


def acceptable(metrics, threshold):
    return bool(metrics['gate_passed'] and metrics['margin'] is not None and metrics['margin'] >= threshold)


def load_records(run_dir):
    records = {}
    for path in sorted((Path(run_dir)/'results').glob('*.json')):
        r = json.loads(path.read_text())
        if r.get('status') == 'ok':
            records[r['id']] = r
    return records


# ---------------------------------------------------------------- task planning (pure functions of results)

def case_tasks(prefix, spec, label):
    return [dict(id=f'{prefix}__{case}', kind='case', stage=label, case=case, spec=spec) for case in sb.CASES]


def stage1_tasks(safe_members):
    union = dict(members=list(safe_members), edges=[], cca1=0.)
    tasks = case_tasks('val__e071', dict(members=[], edges=[], cca1=0.), 'stage1')
    tasks += case_tasks('val__union', union, 'stage1')
    for delta in CCA1_GRID:
        tasks.append(dict(id=f'cca1__{delta:+.2f}', kind='sample40', stage='stage1', spec=dict(union, cca1=delta)))
    return tasks


def choose_delta(records):
    """CCA1 shift with the largest margin among gate-passing line-search records (ties: smaller |delta|)."""
    best = None
    for delta in CCA1_GRID:
        r = records.get(f'cca1__{delta:+.2f}')
        if not r:
            continue
        m = record_metrics(r)
        if acceptable(m, 0.) and (best is None or (m['margin'], -abs(delta)) > (best[1], -abs(best[0]))):
            best = (delta, m['margin'])
    return best


def completion_singles(base_spec, remaining, round_no):
    return [dict(id=f'edge__r{round_no}__{post}_{pre}', kind='sample40', stage='stage2', spec=dict(base_spec, edges=base_spec['edges'] + [[int(post), int(pre)]]))
            for post, pre in remaining]


def prefix_sizes(n):
    return sorted({n, math.ceil(3 * n / 4), math.ceil(n / 2), math.ceil(n / 4), math.ceil(n / 8), 1} - {0}, reverse=True)


def completion_prefixes(base_spec, ordered_edges, round_no):
    return [dict(id=f'prefix__r{round_no}__{k:03d}', kind='sample40', stage='stage2', spec=dict(base_spec, edges=base_spec['edges'] + [list(map(int, e)) for e in ordered_edges[:k]]))
            for k in prefix_sizes(len(ordered_edges))]


def pick_prefix(records, round_no, ordered_edges, threshold):
    for k in prefix_sizes(len(ordered_edges)):
        r = records.get(f'prefix__r{round_no}__{k:03d}')
        if r and acceptable(record_metrics(r), threshold):
            return k
    return 0


def sampling_tasks(base_spec, per_pair=SAMPLES_PER_PAIR):
    tasks = []
    for index in range(per_pair):
        for pair_index, (se, sd) in enumerate(SAMPLING_GRID):
            seed = pair_index * 100000 + index
            tasks.append(dict(id=f'sample__{pair_index}__{index:04d}', kind='sample40', stage='stage4', seed=seed,
                              spec=dict(base_spec, noise=dict(sigma_edges=se, sigma_dens=sd, seed=seed))))
    return tasks


def top_members(records, count=TOP_MEMBERS):
    rows = []
    for task_id, r in records.items():
        if task_id.startswith('sample__'):
            m = record_metrics(r)
            if acceptable(m, 0.):
                rows.append((m['margin'], task_id))
    rows.sort(key=lambda row: (-row[0], row[1]))
    return [task_id for _, task_id in rows[:count]]


def validation_tasks(base_spec, records, count=TOP_MEMBERS):
    tasks = case_tasks('final__base', base_spec, 'stage5')
    for task_id in top_members(records, count):
        tasks += case_tasks(f"final__{task_id.replace('sample__', 's')}", records[task_id]['spec'], 'stage5')
    return tasks


# ---------------------------------------------------------------- worker (JAX)

def polarity_arrays(run_dir):
    row = json.loads((Path(run_dir)/'models.json').read_text())[gs.MODEL]
    masks = gs.network_masks(row['path'])
    sign, reversal = ss.polarity_inputs(row['path'])
    contra, determined = ss.contradicting_mask(masks['chemical'], sign, reversal)
    return masks, sign, reversal, contra, determined


def build_spec_context(ctx, spec_row, masks, sign, reversal, contra, jspec):
    """Apply members/edge flips (fixed reversals), CCA1 shift and sloppy-subspace noise (parameters) to the E071 context."""
    import jax.numpy as jnp
    from r_elegans.brain.joint_autonomous_fit import apply_joint_offsets
    spec = spec_row['spec']
    params = ctx['params']
    noise = spec.get('noise')
    if noise:
        offsets = sample_offsets(masks, noise['sigma_edges'], noise['sigma_dens'], noise['seed'])
        if offsets.shape != (sum(jspec.counts.values()),):
            raise ValueError('Offset vector does not match the joint-fit coordinate layout')
        params = apply_joint_offsets(params, offsets, jspec)
    if spec.get('cca1'):
        rows = np.nonzero(np.asarray(ctx['fixed'].cells.conductances_nS)[:, CCA1] > 0)[0]
        params = params._replace(log_channel_scale=params.log_channel_scale.at[rows, CCA1].add(spec['cca1']))
    run_ctx = ctx
    flip = flip_mask_for(spec, contra, masks['ids'])
    if flip.any():
        matrix = ss.flip_matrix(reversal, sign, flip)
        run_ctx = dict(ctx, fixed=ctx['fixed']._replace(synapse_reversal_mV=jnp.asarray(matrix, dtype=ctx['fixed'].synapse_reversal_mV.dtype)))
    return run_ctx, params, flip


def evaluate_spec(run_ctx, params, spec_row):
    if spec_row['kind'] == 'case':
        seconds, dt, brain_step, perturb, held = sb.CASES[spec_row['case']]
        window = sb.WINDOW_SECONDS.get(spec_row['case'], sb.DEFAULT_WINDOW)
    else:
        seconds, dt, brain_step, perturb, held, window = gs.SECONDS, .002, .1, 0., False, gs.WINDOW
    trace = sb.make_run(run_ctx, dt, brain_step, perturb, held)(params, np.linspace(0, seconds, 121), run_ctx['gains'])
    amp, body, max_joint = sb.score_trace(trace, run_ctx, window)
    return dict(amplitude=amp, body_frequency=body, max_abs_joint_rad=max_joint, duration_seconds=seconds, window_seconds=window)


def run_task(run_dir, spec_row):
    started = time.monotonic()
    ctx, jspec, masks = gs.worker_context(run_dir)
    _, sign, reversal, contra, determined = polarity_arrays(run_dir)
    record = dict(spec_row, setup_seconds=time.monotonic() - started)
    run_ctx, params, flip = build_spec_context(ctx, spec_row, masks, sign, reversal, contra, jspec)
    record.update(evaluate_spec(run_ctx, params, spec_row))
    record.update(edges_flipped=int(flip.sum()), compliance=compliance_of(spec_row['spec'], contra, determined, masks['ids']),
                  wall_seconds=time.monotonic() - started, status='ok')
    return record


def run_one(args):
    run_dir = Path(args.run_dir)
    spec_row = json.loads((run_dir/'tasks'/f'{args.task_id}.json').read_text())
    try:
        record = run_task(run_dir, spec_row)
    except Exception as error:
        record = dict(spec_row, status='error', error=f'{type(error).__name__}: {error}', traceback=traceback.format_exc()[-3000:])
    sb.write_json(run_dir/'results'/f"{spec_row['id']}.json", record)
    return 0 if record['status'] == 'ok' else 1


# ---------------------------------------------------------------- coordinator

def write_tasks(run_dir, tasks):
    folder = Path(run_dir)/'tasks'
    folder.mkdir(exist_ok=True)
    for t in tasks:
        path = folder/f"{t['id']}.json"
        if not path.exists():
            sb.write_json(path, t)


def batch(run_dir, tasks, cpu, allowance_end, retry_errors, started):
    write_tasks(run_dir, tasks)
    return gs.execute(run_dir, tasks, 'scripts.gait_ensemble', cpu, allowance_end, retry_errors, started)


def prepare(run_dir, vault, subspace_run):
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
    if not (run_dir/'safe_groups.json').exists():
        sb.write_json(run_dir/'safe_groups.json', ss.individually_safe(subspace_run))
    safe = json.loads((run_dir/'safe_groups.json').read_text())
    members = [r['member'] for kind in ('pre', 'post') for r in safe[kind]]
    if not members:
        raise ValueError('No individually safe polarity groups found in the E132b run')
    return members


def run_stages(run_dir, members, cpu, allowance_end, started, retry_errors):
    """Run the pipeline; returns the decisions. A failing stage is recorded and later stages use the last valid base."""
    run_dir = Path(run_dir)
    decisions = dict(stages={}, errors=[])
    masks, sign, reversal, contra, determined = polarity_arrays(run_dir)
    def finish(stage, **info):
        decisions['stages'][stage] = info
        sb.write_json(run_dir/'decisions.json', decisions)
    union = dict(members=members, edges=[], cca1=0.)
    # stage 1
    state = batch(run_dir, stage1_tasks(members), cpu, allowance_end, retry_errors, started)
    records = load_records(run_dir)
    pick = choose_delta(records)
    delta = pick[0] if pick else 0.
    base = dict(union, cca1=delta)
    finish('stage1', errors=state['errors'], abort_reason=state['abort_reason'], cca1_choice=pick, delta=delta,
           note=None if pick else 'no CCA1 variant passed the 40 s gate; the unshifted polarity base is used')
    if state['abort_reason']:
        decisions['errors'].append('aborted in stage 1: ' + state['abort_reason'])
        sb.write_json(run_dir/'decisions.json', decisions)
        return decisions, base
    base_margin = record_metrics(records[f'cca1__{delta:+.2f}'])['margin'] if pick else 0.
    threshold = min(ACCEPT_MARGIN, .8 * base_margin) if base_margin else 0.
    # stage 2
    try:
        rounds = []
        for round_no in range(1, MAX_COMPLETION_ROUNDS + 1):
            if time.monotonic() >= allowance_end:
                break
            remaining = np.argwhere(contra & ~flip_mask_for(base, contra, masks['ids']))
            if not len(remaining):
                break
            batch(run_dir, completion_singles(base, remaining, round_no), cpu, allowance_end, retry_errors, started)
            records = load_records(run_dir)
            scored = []
            for post, pre in remaining:
                r = records.get(f'edge__r{round_no}__{post}_{pre}')
                if r:
                    m = record_metrics(r)
                    if acceptable(m, threshold):
                        scored.append((m['margin'], int(post), int(pre)))
            scored.sort(key=lambda row: (-row[0], row[1], row[2]))
            ordered = [[post, pre] for _, post, pre in scored]
            info = dict(round=round_no, remaining=int(len(remaining)), individually_acceptable=len(ordered), accepted=0)
            if ordered:
                batch(run_dir, completion_prefixes(base, ordered, round_no), cpu, allowance_end, retry_errors, started)
                k = pick_prefix(load_records(run_dir), round_no, ordered, threshold)
                info['accepted'] = k
                if k:
                    base = dict(base, edges=base['edges'] + ordered[:k])
            rounds.append(info)
            if not info['accepted']:
                break
        finish('stage2', rounds=rounds, edges_added=len(base['edges']), compliance=compliance_of(base, contra, determined, masks['ids']), threshold=threshold)
    except Exception as error:
        decisions['errors'].append(f'stage 2 failed: {type(error).__name__}: {error}')
        finish('stage2', failed=True, traceback=traceback.format_exc()[-1500:])
    # stage 4 (anytime: fills the remaining admission allowance)
    try:
        sample_state = batch(run_dir, sampling_tasks(base), cpu, allowance_end, retry_errors, started)
        finish('stage4', errors=sample_state['errors'], abort_reason=sample_state['abort_reason'])
    except Exception as error:
        decisions['errors'].append(f'stage 4 failed: {type(error).__name__}: {error}')
        finish('stage4', failed=True, traceback=traceback.format_exc()[-1500:])
    # stage 5: validation is not cut off by the admission allowance
    try:
        records = load_records(run_dir)
        state5 = batch(run_dir, validation_tasks(base, records), cpu, float('inf'), retry_errors, started)
        finish('stage5', errors=state5['errors'], abort_reason=state5['abort_reason'], members=top_members(records))
    except Exception as error:
        decisions['errors'].append(f'stage 5 failed: {type(error).__name__}: {error}')
        finish('stage5', failed=True, traceback=traceback.format_exc()[-1500:])
    decisions['final_base'] = base
    sb.write_json(run_dir/'decisions.json', decisions)
    return decisions, base


# ---------------------------------------------------------------- report (pure)

def protocol_summary(records, prefix):
    rows = {('case', case, 0): records[f'{prefix}__{case}'] for case in sb.CASES if f'{prefix}__{case}' in records}
    summary = sb.summarize_model(rows)
    return dict(cases=len(rows), e071_style_pass=summary.get('e071_style_pass'), ordinary=summary.get('ordinary'),
                case_gates={k: v for k, v in (summary.get('case_gates') or {}).items()},
                refinement=summary.get('refinement'), held_ok=summary.get('held_voltage_control_ok'),
                reference_deviation=summary.get('e071_reference_deviation'))


def quantiles(values):
    if not values:
        return None
    v = sorted(values)
    q = lambda p: round(v[int(p * (len(v) - 1))], 4)
    return dict(n=len(v), min=q(0.), median=q(.5), p90=q(.9), max=q(1.))


def build_board(run_dir):
    run_dir = Path(run_dir)
    records = load_records(run_dir)
    decisions = json.loads((run_dir/'decisions.json').read_text()) if (run_dir/'decisions.json').exists() else {}
    board = dict(experiment='E134', decisions=decisions)
    board['stage1'] = dict(e071_control=protocol_summary(records, 'val__e071'), polarity_base_unshifted=protocol_summary(records, 'val__union'),
                           cca1_line_search=[dict(delta=d, **{k: v for k, v in record_metrics(records[f'cca1__{d:+.2f}']).items() if k in ('gate_passed', 'lost', 'median_hz', 'margin', 'min_cycles_rad')})
                                             for d in CCA1_GRID if f'cca1__{d:+.2f}' in records])
    samples = {}
    for task_id, r in records.items():
        if task_id.startswith('sample__'):
            noise = r['spec']['noise']
            key = f"edges{noise['sigma_edges']}_dens{noise['sigma_dens']}"
            m = record_metrics(r)
            row = samples.setdefault(key, dict(runs=0, rhythm_kept=0, gate_passed=0, margins=[], compliance=r['compliance']))
            row['runs'] += 1
            row['rhythm_kept'] += not m['lost']
            row['gate_passed'] += m['gate_passed']
            if acceptable(m, 0.):
                row['margins'].append(m['margin'])
    board['stage4_sampling'] = {k: dict(runs=v['runs'], rhythm_kept=v['rhythm_kept'], gate_passed=v['gate_passed'], pass_fraction=v['gate_passed'] / max(1, v['runs']),
                                        margin_quantiles=quantiles(v['margins']), compliance=v['compliance']) for k, v in sorted(samples.items())}
    members = top_members(records)
    board['stage5_validation'] = dict(base=protocol_summary(records, 'final__base'),
                                      members=[dict(id=m, spec=records[m]['spec'], margin_40s=record_metrics(records[m])['margin'], compliance=records[m]['compliance'],
                                                    **protocol_summary(records, f"final__{m.replace('sample__', 's')}")) for m in members])
    board['errors'] = [dict(id=r['id'], error=str(r.get('error'))[:200]) for r in (json.loads(p.read_text()) for p in sorted((run_dir/'results').glob('*.json'))) if r.get('status') != 'ok']
    return board


def board_markdown(board):
    lines = []
    d = board.get('decisions', {})

    s1 = board['stage1']
    ctrl = s1['e071_control']
    base1 = s1['polarity_base_unshifted']
    failing = {}
    for case, gate in base1['case_gates'].items():
        if not gate.get('passed'):
            failing[case] = [name for name, value in gate.items() if value is False]
    lines += ['## Stage 1: full protocol', '',
              'E071 control: E071-style pass %s (%s cases); reference deviation %s' % (ctrl['e071_style_pass'], ctrl['cases'], ctrl['reference_deviation']),
              'polarity base (unshifted): E071-style pass %s (%s cases); failing gates by case: %s' % (base1['e071_style_pass'], base1['cases'], failing), '',
              '| CCA1 shift | gate | median Hz | margin | min cycles |', '|---|---|---|---|---|']
    for row in s1['cca1_line_search']:
        hz = 'n/a' if row['median_hz'] is None else '%.4f' % row['median_hz']
        margin = 'n/a' if row['margin'] is None else '%.3f' % row['margin']
        lines.append('| %+.2f | %s | %s | %s | %s |' % (row['delta'], row['gate_passed'], hz, margin, [round(x, 5) for x in row['min_cycles_rad']]))
    st = d.get('stages', {})
    lines += ['', f"chosen CCA1 shift: {st.get('stage1', {}).get('delta')}", '', '## Stage 2: polarity completion', '']
    if 'stage2' in st:
        lines.append(f"- {json.dumps({k: v for k, v in st['stage2'].items() if k != 'traceback'})}")
    lines += ['', '## Stage 4: sloppy-subspace sampling around the completed base', '', '| noise | runs | rhythm kept | gate passed | pass fraction | margin median / p90 |', '|---|---|---|---|---|---|']
    for key, v in board['stage4_sampling'].items():
        mq = v['margin_quantiles']
        margin_text = 'n/a' if not mq else '%s / %s' % (mq['median'], mq['p90'])
        lines.append('| %s | %s | %s | %s | %.3f | %s |' % (key, v['runs'], v['rhythm_kept'], v['gate_passed'], v['pass_fraction'], margin_text))
    lines += ['', '## Stage 5: full-protocol validation', '']
    base = board['stage5_validation']['base']
    ordinary = None if not base['ordinary'] else (base['ordinary']['median_frequency_hz'], base['ordinary']['minimum_cycle_excursions_rad'])
    lines.append('- completed base: E071-style pass %s (%s cases); ordinary %s' % (base['e071_style_pass'], base['cases'], ordinary))
    lines += ['', '| member | 40 s margin | compliance | cases | E071-style pass | held ok |', '|---|---|---|---|---|---|']
    for m in board['stage5_validation']['members']:
        noise = m['spec']['noise']
        lines.append('| seed %s (edges %s, dens %s) | %.3f | %.3f | %s | %s | %s |' % (noise['seed'], noise['sigma_edges'], noise['sigma_dens'], m['margin_40s'], m['compliance'], m['cases'], m['e071_style_pass'], m['held_ok']))
    if d.get('errors'):
        lines += ['', 'stage errors: ' + '; '.join(d['errors'])]
    lines += ['', f"task errors: {len(board['errors'])}"]
    return '\n'.join(lines) + '\n'


def report(run_dir):
    board = build_board(run_dir)
    sb.write_json(Path(run_dir)/'ensemble.json', board)
    (Path(run_dir)/'ensemble.md').write_text(board_markdown(board))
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
    members = prepare(run_dir, Path(args.vault), args.subspace_run)
    cpu = sb.cpu_groups(args.workers)
    started = time.monotonic()
    allowance_end = started + 60. * args.allowance_minutes
    print(json.dumps(dict(safe_members=len(members), workers=len(cpu), admission_allowance_minutes=args.allowance_minutes)), flush=True)
    decisions, base = run_stages(run_dir, members, cpu, allowance_end, started, args.retry_errors)
    board = report(run_dir)
    errors = len(board['errors'])
    sb.write_json(run_dir/'budget_receipt.json', dict(status='finished', elapsed_minutes=(time.monotonic() - started) / 60, allowance_minutes=args.allowance_minutes,
                                                      task_errors=errors, stage_errors=decisions.get('errors'), final_base=base))
    print(board_markdown(board), flush=True)
    print(json.dumps(dict(finished=True, report=str(run_dir/'ensemble.md'))), flush=True)
    return 0


def smoke(run_dir):
    ctx, jspec, masks = gs.worker_context(run_dir)
    _, sign, reversal, contra, determined = polarity_arrays(run_dir)
    members = [r['member'] for kind in ('pre', 'post') for r in json.loads((Path(run_dir)/'safe_groups.json').read_text())[kind]]
    spec = dict(members=members, edges=[], cca1=.03, noise=dict(sigma_edges=.02, sigma_dens=.05, seed=1))
    row = dict(id='smoke', kind='sample40', spec=spec)
    run_ctx, params, flip = build_spec_context(ctx, row, masks, sign, reversal, contra, jspec)
    timings = []
    for seconds in (3., 6.):
        t0 = time.monotonic()
        trace = sb.make_run(run_ctx, .002, .1, 0., False)(params, np.linspace(0, seconds, 121), run_ctx['gains'])
        timings.append(dict(seconds=seconds, wall_seconds=time.monotonic() - t0, finite=bool(np.isfinite(np.asarray(trace['dense_joints'])).all())))
    return dict(edges_flipped=int(flip.sum()), contradicting=int(contra.sum()), compliance=compliance_of(spec, contra, determined, masks['ids']), timings=timings)


def preflight(args):
    import subprocess
    run_dir = Path(args.output_dir).resolve()
    run_dir.mkdir(parents=True, exist_ok=True)
    print('PREFLIGHT', run_dir, flush=True)
    try:
        members = prepare(run_dir, Path(args.vault), args.subspace_run)
    except Exception as error:
        print(f'FAIL inputs: {type(error).__name__}: {error}')
        return 1
    print(f'  safe polarity groups from the E132b run: {len(members)}')
    result = subprocess.run([sys.executable, '-u', '-m', 'scripts.gait_ensemble', 'smoke-worker', '--run-dir', str(run_dir)], cwd=REPO,
                            env=sb.worker_environment(), capture_output=True, text=True)
    if result.returncode != 0:
        print('FAIL smoke:', (result.stdout + result.stderr)[-1500:])
        return 1
    record = json.loads(result.stdout.strip().splitlines()[-1])
    timed = record['timings'][-1]
    rate = timed['wall_seconds'] / timed['seconds']
    workers = len(sb.cpu_groups(args.workers))
    per_run = rate * gs.SECONDS / 60
    print(f"  smoke spec flips {record['edges_flipped']} of {record['contradicting']} contradicting edges (compliance {record['compliance']:.4f}); 3 s run {record['timings'][0]['wall_seconds']:.0f} s, 6 s run {timed['wall_seconds']:.0f} s, finite {all(t['finite'] for t in record['timings'])}")
    print(f'  steady rate {rate:.2f} s per simulated second; a 40 s run is about {per_run:.1f} min; about {workers * 60 / per_run:.0f} samples per hour on {workers} workers')
    print('PREFLIGHT OK')
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest='command', required=True)
    for name in ('preflight', 'run'):
        p = sub.add_parser(name)
        p.add_argument('--output-dir', type=Path, required=True)
        p.add_argument('--subspace-run', type=Path, required=True, help='E132b run folder containing results/')
        p.add_argument('--vault', type=Path, default=sb.VAULT)
        p.add_argument('--workers', type=int, default=12)
        if name == 'run':
            p.add_argument('--allowance-minutes', type=float, default=420.)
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
