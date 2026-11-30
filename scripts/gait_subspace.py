"""E132b: how large is the free (sloppy) region around the E071 gait, and which polarity-contradicting edges can move?

Round 1, part A: random log-multiplier noise restricted to the subspaces E132a found sloppy (connection strengths,
non-RMD densities) at 5-40%, plus controls on the stiff RMD densities. Round 1, part B: flip the synapse reversal of the
polarity-CONTRADICTING edges (E071 sign differs from the Fenyves et al. 2020 data sign) one presynaptic or postsynaptic
class at a time, and all at once (the E103 control). Round 2: accumulate the groups that were individually safe
(top-k by edges, all pre groups, all post groups, both) to see how much polarity compliance the gait tolerates.

Same rollout, 40 s protocol and gates as scripts/gait_sensitivity.py. No parameters are trained; polarity is a soft
prior (H2.0), so compliance is reported, never required.
Sub-commands: preflight, run, task, smoke-worker, report.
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

REPO = sb.REPO
SEEDS = (0, 1, 2)
EXCITATORY_MV, INHIBITORY_MV, THRESHOLD_MV = 0., -85., -42.5
# variant: (sigma on edges, sigma on non-RMD densities, sigma on RMD densities)
NOISE_VARIANTS = {
    'edges-0.05': (.05, 0., 0.), 'edges-0.10': (.10, 0., 0.), 'edges-0.20': (.20, 0., 0.), 'edges-0.40': (.40, 0., 0.),
    'dens-nonrmd-0.05': (0., .05, 0.), 'dens-nonrmd-0.10': (0., .10, 0.), 'dens-nonrmd-0.20': (0., .20, 0.),
    'rmd-only-0.01': (0., 0., .01), 'rmd-only-0.03': (0., 0., .03),
    'sloppy-all-0.10': (.10, .10, 0.), 'sloppy-all-0.20': (.20, .20, 0.),
}
TOP_K = (3, 6, 12, 24)


def rmd_cells(ids):
    return gs.class_members(ids).get('RMD', [])


def noise_offsets(masks, variant, seed):
    """Offsets in apply_joint_offsets order: channel densities, chemical strengths, electrical pairs."""
    sigma_edges, sigma_dens, sigma_rmd = NOISE_VARIANTS[variant]
    rng = np.random.default_rng(7000 + 100 * list(NOISE_VARIANTS).index(variant) + seed)
    ci = np.nonzero(masks['channels'])
    a, b = ci[0].size, int(masks['chemical'].sum())
    c = int(np.triu(masks['gap'], 1).sum())
    rmd = np.zeros(len(masks['ids']), bool)
    rmd[rmd_cells(masks['ids'])] = True
    densities = np.where(rmd[ci[0]], rng.normal(0., sigma_rmd, a) if sigma_rmd else 0., rng.normal(0., sigma_dens, a) if sigma_dens else 0.)
    edges = rng.normal(0., sigma_edges, b + c) if sigma_edges else np.zeros(b + c)
    return np.concatenate([np.asarray(densities, float) * np.ones(a), edges])


def model_sign(reversal, shape):
    matrix = np.broadcast_to(reversal[None, :], shape) if reversal.ndim == 1 else reversal
    return np.where(matrix > THRESHOLD_MV, 1, -1)


def contradicting_mask(chemical, sign, reversal):
    """Edges [post, pre] with a data-determined sign that the network's reversal contradicts."""
    determined = chemical & (sign != 0)
    return determined & (model_sign(np.asarray(reversal), chemical.shape) != sign), determined


def flip_matrix(reversal, sign, flip):
    """Full [post, pre] reversal matrix with the selected edges set to the data polarity (0 or -85 mV)."""
    reversal = np.asarray(reversal, float)
    matrix = np.array(np.broadcast_to(reversal[None, :], flip.shape) if reversal.ndim == 1 else reversal, float)
    matrix[flip] = np.where(sign[flip] > 0, EXCITATORY_MV, INHIBITORY_MV)
    return matrix


def member_mask(contra, ids, member):
    """member is 'pre:CLASS' or 'post:CLASS'; returns the contradicting edges of that class group."""
    kind, group = member.split(':', 1)
    cells = np.zeros(len(ids), bool)
    cells[gs.class_members(ids)[group]] = True
    selected = np.zeros_like(contra)
    if kind == 'pre':
        selected[:, cells] = True
    else:
        selected[cells, :] = True
    return contra & selected


def union_mask(contra, ids, members):
    out = np.zeros_like(contra)
    for member in members:
        out |= member_mask(contra, ids, member)
    return out


def flip_groups(contra, ids):
    groups = []
    for kind in ('pre', 'post'):
        for group in sorted(gs.class_members(ids)):
            edges = int(member_mask(contra, ids, f'{kind}:{group}').sum())
            if edges:
                groups.append(dict(kind=kind, group=group, members=[f'{kind}:{group}'], edges=edges))
    return groups


def round1_tasks(masks, contra):
    tasks = [dict(id='baseline', kind='baseline', family='baseline')]
    tasks.append(dict(id='flip__all__contradicting', kind='flip', family='flip-control', members=['all'], edges=int(contra.sum())))
    for variant in NOISE_VARIANTS:
        for seed in SEEDS:
            tasks.append(dict(id=f'noise__{variant}__{seed}', kind='noise', family='noise', variant=variant, seed=seed))
    for row in flip_groups(contra, masks['ids']):
        tasks.append(dict(id=f"flip__{row['kind']}__{row['group']}", kind='flip', family=f"flip-{row['kind']}", members=row['members'], edges=row['edges']))
    return tasks


def individually_safe(run_dir):
    safe = {'pre': [], 'post': []}
    for path in sorted((Path(run_dir)/'results').glob('flip__*.json')):
        r = json.loads(path.read_text())
        if r.get('status') != 'ok' or r.get('family') not in ('flip-pre', 'flip-post'):
            continue
        if gs.run_metrics(r)['gate_passed']:
            safe[r['family'].split('-')[1]].append(dict(member=r['members'][0], edges=r['edges']))
    for kind in safe:
        safe[kind].sort(key=lambda row: (-row['edges'], row['member']))
    return safe


def round2_tasks(run_dir, contra, ids):
    safe = individually_safe(run_dir)
    tasks, seen = [], set()
    def add(task_id, members, family):
        key = tuple(sorted(members))
        if not members or key in seen:
            return
        seen.add(key)
        tasks.append(dict(id=task_id, kind='flip', family=family, members=list(members), edges=int(union_mask(contra, ids, members).sum())))
    for kind in ('pre', 'post'):
        ordered = [row['member'] for row in safe[kind]]
        for k in TOP_K:
            if len(ordered) > k:
                add(f'combo__{kind}_safe_top{k:02d}', ordered[:k], f'combo-{kind}')
        add(f'combo__{kind}_safe_all', ordered, f'combo-{kind}')
    add('combo__union_safe_all', [row['member'] for kind in safe for row in safe[kind]], 'combo-union')
    return tasks, safe


# ---------------------------------------------------------------- worker

def polarity_inputs(masks_path):
    sign = np.asarray(np.load(REPO/'r_elegans/assets/edge_polarity_v1.npz', allow_pickle=False)['sign'])
    with np.load(masks_path, allow_pickle=False) as z:
        reversal = np.asarray(z['fixed_synapse_reversal_mV'])
    return sign, reversal


def run_task(run_dir, spec_row):
    started = time.monotonic()
    ctx, spec, masks = gs.worker_context(run_dir)
    row = json.loads((Path(run_dir)/'models.json').read_text())[gs.MODEL]
    record = dict(spec_row, setup_seconds=time.monotonic() - started)
    params, run_ctx = ctx['params'], ctx
    sign, reversal = polarity_inputs(row['path'])
    contra, determined = contradicting_mask(masks['chemical'], sign, reversal)
    record.update(determined_edges=int(determined.sum()), contradicting_total=int(contra.sum()),
                  compliance_before=float(1. - contra.sum() / max(1, determined.sum())))
    if spec_row['kind'] == 'noise':
        from r_elegans.brain.joint_autonomous_fit import apply_joint_offsets
        offsets = noise_offsets(masks, spec_row['variant'], spec_row['seed'])
        if offsets.shape != (sum(spec.counts.values()),):
            raise ValueError('Offset vector does not match the joint-fit coordinate layout')
        params = apply_joint_offsets(params, offsets, spec)
        record['coordinates_changed'] = int(np.count_nonzero(offsets))
    elif spec_row['kind'] == 'flip':
        import jax.numpy as jnp
        flip = contra if spec_row['members'] == ['all'] else union_mask(contra, masks['ids'], spec_row['members'])
        matrix = flip_matrix(reversal, sign, flip)
        if matrix.shape != (302, 302):
            raise ValueError('Unexpected reversal matrix shape')
        run_ctx = dict(ctx, fixed=ctx['fixed']._replace(synapse_reversal_mV=jnp.asarray(matrix, dtype=ctx['fixed'].synapse_reversal_mV.dtype)))
        from r_elegans.brain.conductance_network import network_synapses
        strength = np.asarray(network_synapses(params, run_ctx['fixed'], run_ctx['config'])[0])
        record.update(edges_flipped=int(flip.sum()), compliance_after=float(1. - (contra.sum() - flip.sum()) / max(1, determined.sum())),
                      weight_fraction_of_contradicting_flipped=float(strength[flip].sum() / max(1e-30, strength[contra].sum())))
    record.update(gs.evaluate(run_ctx, params))
    record.update(delta=None, seconds=gs.SECONDS, window_seconds=gs.WINDOW, wall_seconds=time.monotonic() - started, status='ok')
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

def outcome(metrics):
    if metrics['lost']:
        return 'LOST'
    return 'PASS' if metrics['gate_passed'] else 'fail'


def subspace_board(run_dir):
    run_dir = Path(run_dir)
    records, errors = {}, []
    for path in sorted((run_dir/'results').glob('*.json')):
        r = json.loads(path.read_text())
        if r.get('status') == 'ok':
            records[r['id']] = r
        else:
            errors.append(dict(id=r.get('id'), error=str(r.get('error'))[:200]))
    if 'baseline' not in records:
        return dict(error='no baseline record', task_errors=errors)
    baseline = gs.run_metrics(records['baseline'])
    noise = {}
    for r in records.values():
        if r['kind'] == 'noise':
            m = gs.run_metrics(r, baseline)
            row = noise.setdefault(r['variant'], dict(variant=r['variant'], runs=0, rhythm_retained=0, gate_passed=0, hz=[], min_tail_rad=[]))
            row['runs'] += 1
            row['rhythm_retained'] += not m['lost']
            row['gate_passed'] += m['gate_passed']
            row['hz'].append(m['median_hz'])
            row['min_tail_rad'].append(m['min_cycles_rad'][0])
    flips = []
    for r in records.values():
        if r['kind'] == 'flip':
            m = gs.run_metrics(r, baseline)
            flips.append(dict(id=r['id'], family=r['family'], members=len(r['members']) if r['members'] != ['all'] else 'all', edges=r['edges_flipped'],
                              compliance_after=r['compliance_after'], weight_fraction=r['weight_fraction_of_contradicting_flipped'],
                              outcome=outcome(m), median_hz=m['median_hz'], min_cycles_rad=m['min_cycles_rad']))
    compliance_before = next((r['compliance_before'] for r in records.values() if 'compliance_before' in r), None)
    determined = next((r['determined_edges'] for r in records.values() if 'determined_edges' in r), None)
    single = {k: [f for f in flips if f['family'] == f'flip-{k}'] for k in ('pre', 'post')}
    summary = {}
    for kind, rows in single.items():
        passing = [f for f in rows if f['outcome'] == 'PASS']
        summary[kind] = dict(groups=len(rows), pass_individually=len(passing), rhythm_kept_but_gate_failed=sum(f['outcome'] == 'fail' for f in rows),
                             lost=sum(f['outcome'] == 'LOST' for f in rows), edges_in_passing_groups=int(sum(f['edges'] for f in passing)))
    summary['compliance_if_all_passing_groups_combined_untested'] = {
        kind: None if compliance_before is None else compliance_before + summary[kind]['edges_in_passing_groups'] / max(1, determined) for kind in ('pre', 'post')}
    return dict(experiment='E132b', baseline=baseline, compliance_before=compliance_before, determined_edges=determined,
                noise={k: v for k, v in sorted(noise.items())}, flips=sorted(flips, key=lambda f: (f['family'], -f['edges'], f['id'])),
                flip_summary=summary, task_errors=errors,
                limits='One E071 network; coherent group flips tested individually then accumulated in a few fixed orders (no greedy search yet); '
                       'class membership is a naming heuristic; reversal values set to 0 or -85 mV as in the polarity asset; polarity is a soft prior.')


def board_markdown(board):
    if 'error' in board:
        return board['error'] + '\n'
    b = board['baseline']
    lines = [f"baseline {b['median_hz']:.4f} Hz, gate passed {b['gate_passed']}; polarity compliance before: {board['compliance_before']:.4f} of {board['determined_edges']} determined edges", '',
             '## A. random noise in the sloppy subspaces (and RMD controls)', '', '| variant | runs | rhythm kept | gate passed | Hz range | min tail (rad) |', '|---|---|---|---|---|---|']
    for row in board['noise'].values():
        hz = [h for h in row['hz'] if h is not None]
        lines.append(f"| {row['variant']} | {row['runs']} | {row['rhythm_retained']} | {row['gate_passed']} | "
                     f"{'n/a' if not hz else f'{min(hz):.3f}-{max(hz):.3f}'} | {min(row['min_tail_rad']):.5f} |")
    lines += ['', '## B. polarity flips (individual groups, then accumulated)', '']
    for kind, row in board['flip_summary'].items():
        if isinstance(row, dict) and 'groups' in row:
            lines.append(f"- {kind}: {row['groups']} groups; {row['pass_individually']} pass individually, {row['rhythm_kept_but_gate_failed']} keep a rhythm but fail the gate, "
                         f"{row['lost']} lose it; {row['edges_in_passing_groups']} contradicting edges lie in passing groups")
    lines.append(f"- compliance if every passing group were combined (UNTESTED, see rows below): {board['flip_summary']['compliance_if_all_passing_groups_combined_untested']}")
    lines += ['', '| id | members | edges flipped | compliance after | weight frac flipped | outcome | Hz | min cycles |', '|---|---|---|---|---|---|---|---|']
    ordered = [f for f in board['flips'] if f['family'].startswith(('flip-control', 'combo'))] + \
              [f for f in board['flips'] if f['family'] in ('flip-pre', 'flip-post') and f['outcome'] == 'PASS'][:25]
    for f in ordered:
        hz = 'n/a' if f['median_hz'] is None else f"{f['median_hz']:.3f}"
        lines.append(f"| {f['id']} | {f['members']} | {f['edges']} | {f['compliance_after']:.3f} | {f['weight_fraction']:.3f} | {f['outcome']} | {hz} | "
                     f"{'/'.join(f'{x:.4f}' for x in f['min_cycles_rad'])} |")
    return '\n'.join(lines) + '\n'


def report(run_dir):
    board = subspace_board(run_dir)
    sb.write_json(Path(run_dir)/'subspace.json', board)
    (Path(run_dir)/'subspace.md').write_text(board_markdown(board))
    return board


# ---------------------------------------------------------------- coordinator and preflight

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
    sign, reversal = polarity_inputs(row['path'])
    contra, determined = contradicting_mask(masks['chemical'], sign, reversal)
    return masks, contra, determined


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
    masks, contra, determined = prepare(run_dir, Path(args.vault))
    cpu = sb.cpu_groups(args.workers)
    started = time.monotonic()
    allowance_end = started + 60. * args.allowance_minutes
    tasks = round1_tasks(masks, contra)
    sb.write_json(run_dir/'tasks.json', tasks)
    print(json.dumps(dict(round=1, tasks=len(tasks), contradicting_edges=int(contra.sum()), determined_edges=int(determined.sum()), workers=len(cpu))), flush=True)
    state = gs.execute(run_dir, tasks, 'scripts.gait_subspace', cpu, allowance_end, args.retry_errors, started)
    errors, abort_reason = state['errors'], state['abort_reason']
    all_tasks = list(tasks)
    if abort_reason is None and time.monotonic() < allowance_end:
        second, safe = round2_tasks(run_dir, contra, masks['ids'])
        all_tasks += second
        sb.write_json(run_dir/'tasks.json', all_tasks)
        sb.write_json(run_dir/'individually_safe.json', safe)
        print(json.dumps(dict(round=2, tasks=len(second), safe_pre=len(safe['pre']), safe_post=len(safe['post']))), flush=True)
        state2 = gs.execute(run_dir, second, 'scripts.gait_subspace', cpu, allowance_end, args.retry_errors, started)
        errors += state2['errors']
        abort_reason = abort_reason or state2['abort_reason']
    board = report(run_dir)
    complete = all(sb.task_done(run_dir, t['id'], True) for t in all_tasks)
    sb.write_json(run_dir/'budget_receipt.json', dict(status='finished', elapsed_minutes=(time.monotonic() - started) / 60, allowance_minutes=args.allowance_minutes,
                                                      tasks_planned=len(all_tasks), task_errors=errors, all_tasks_complete=complete, abort_reason=abort_reason))
    print(board_markdown(board), flush=True)
    print(json.dumps(dict(finished=True, report=str(run_dir/'subspace.md'), complete=complete)), flush=True)
    return 0


def smoke(run_dir):
    """Worker-side preflight probe: one noise variant and one real flip group, 3 s each, then a timed 6 s run."""
    ctx, spec, masks = gs.worker_context(run_dir)
    row = json.loads((Path(run_dir)/'models.json').read_text())[gs.MODEL]
    sign, reversal = polarity_inputs(row['path'])
    contra, determined = contradicting_mask(masks['chemical'], sign, reversal)
    from r_elegans.brain.joint_autonomous_fit import apply_joint_offsets
    import jax.numpy as jnp
    params = apply_joint_offsets(ctx['params'], noise_offsets(masks, 'edges-0.05', 0), spec)
    group = flip_groups(contra, masks['ids'])[0]
    flip = union_mask(contra, masks['ids'], group['members'])
    matrix = flip_matrix(reversal, sign, flip)
    flipped = dict(ctx, fixed=ctx['fixed']._replace(synapse_reversal_mV=jnp.asarray(matrix, dtype=ctx['fixed'].synapse_reversal_mV.dtype)))
    timings = []
    for label, context, seconds in (('noise', dict(ctx), 3.), ('flip', flipped, 3.), ('noise-timed', dict(ctx), 6.)):
        t0 = time.monotonic()
        trace = sb.make_run(context, .002, .1, 0., False)(params, np.linspace(0, seconds, 121), ctx['gains'])
        timings.append(dict(label=label, seconds=seconds, wall_seconds=time.monotonic() - t0, finite=bool(np.isfinite(np.asarray(trace['dense_joints'])).all())))
    return dict(contradicting=int(contra.sum()), determined=int(determined.sum()), flip_groups=len(flip_groups(contra, masks['ids'])), probe=group, timings=timings)


def preflight(args):
    import subprocess
    run_dir = Path(args.output_dir).resolve()
    run_dir.mkdir(parents=True, exist_ok=True)
    print('PREFLIGHT', run_dir, flush=True)
    try:
        masks, contra, determined = prepare(run_dir, Path(args.vault))
    except Exception as error:
        print(f'FAIL inputs: {type(error).__name__}: {error}')
        return 1
    tasks = round1_tasks(masks, contra)
    print(f'  contradicting edges {int(contra.sum())} of {int(determined.sum())} determined (compliance {1 - contra.sum() / determined.sum():.4f}); round-1 tasks {len(tasks)}')
    result = subprocess.run([sys.executable, '-u', '-m', 'scripts.gait_subspace', 'smoke-worker', '--run-dir', str(run_dir)], cwd=REPO,
                            env=sb.worker_environment(), capture_output=True, text=True)
    if result.returncode != 0:
        print('FAIL smoke:', (result.stdout + result.stderr)[-1500:])
        return 1
    record = json.loads(result.stdout.strip().splitlines()[-1])
    timed = record['timings'][-1]
    rate = timed['wall_seconds'] / timed['seconds']
    workers = len(sb.cpu_groups(args.workers))
    per_run = rate * gs.SECONDS / 60
    print('  smoke: ' + ', '.join(f"{t['label']} {t['seconds']:.0f}s run {t['wall_seconds']:.0f}s finite {t['finite']}" for t in record['timings']))
    print(f'  steady rate {rate:.2f} s per simulated second; a 40 s run is about {per_run:.1f} min; round 1 ({len(tasks)} tasks, about {len(tasks) * per_run / workers:.0f} min on {workers} workers) plus a short round 2')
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
    print(board_markdown(report(args.run_dir)))
    return 0


if __name__ == '__main__':
    sys.exit(main())
