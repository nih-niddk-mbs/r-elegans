"""GPU batch throughput of the closed-loop behaviour rollout (measurement only; nothing trained, no parameter update).

Question (strategy change after E146-E153): how many candidate parameter sets can one accelerator simulate at once, and how does that compare with the CPU workers (one 90 s protocol run
in about 4.5 minutes on four cores, about 3.5 runs a minute for the whole server)? The per-step function of the existing liquid-medium rollout (`make_rollout(...).liquid_step`) is vmapped
over candidate parameters and sensory gains, scanned in chunks of 100 body steps (0.2 s) and only the joint angles are kept on the device. The candidates are the E146 best
configuration plus small random sparse offsets on the E151 coordinates (relative to candidate 0, which is the unperturbed base). With --check, candidate 0 of the batch is compared with
the existing single-candidate rollout over the same horizon (joint-angle difference).
Usage on the server: CUDA_VISIBLE_DEVICES=0 JAX_PLATFORMS=cuda python -m scripts.benchmark_gpu_rollout --run-dir RUN --batches 1,8,32,128 --seconds 10 --check
"""
import argparse
import json
from pathlib import Path
import sys
import time

import numpy as np


def stack_trees(trees):
    import jax
    import jax.numpy as jnp
    return jax.tree_util.tree_map(lambda *xs: jnp.stack(xs), *trees)


def broadcast_tree(tree, n):
    import jax
    import jax.numpy as jnp
    return jax.tree_util.tree_map(lambda x: jnp.broadcast_to(jnp.asarray(x), (n,) + jnp.asarray(x).shape), tree)


def batched_chunk(step, length=100, record=1):
    """jit(vmap(scan)) of `step(state, params, gains) -> (state, outputs)`; keeps outputs[record] (the joint angles) per step."""
    import jax

    def chunk(state, params, gains):
        def body(s, _):
            s, out = step(s, params, gains)
            return s, (tuple(out[i] for i in record) if isinstance(record, tuple) else out[record])
        return jax.lax.scan(body, state, None, length=length)
    return jax.jit(jax.vmap(chunk))


def run_batch(chunk, state, params, gains, n_chunks):
    import jax.numpy as jnp
    angles = []
    for _ in range(n_chunks):
        state, a = chunk(state, params, gains)
        angles.append(a)
    return state, jnp.concatenate(angles, axis=1)


def timed(fn):
    import jax
    t = time.perf_counter()
    out = fn()
    jax.block_until_ready(out)
    return out, time.perf_counter() - t


def table_row(batch, wall_s, sim_s, protocol_s=90.):
    rate = batch*sim_s/wall_s
    return dict(batch=batch, wall_s=round(wall_s, 3), candidate_sim_s_per_wall_s=round(rate, 3), candidates_per_hour_at_protocol=round(rate*3600/protocol_s, 1),
                speedup_vs_cpu_server_3p5_per_min=round(rate*60/protocol_s/3.5, 2))


def setup(run_dir):
    """E146 best configuration on the E134 base, the nominal H1.2 world, and the E151 coordinate table (server run directory required)."""
    import jax.numpy as jnp
    from r_elegans import behavior_control as bc
    from r_elegans.brain.joint_autonomous_fit import apply_joint_offsets
    from scripts import behavior_scoreboard as sb
    from scripts import gait_control as gc
    from scripts import gait_ensemble as ge
    from scripts import gait_route as gr
    from scripts import gait_hops as gp
    from scripts import gait_sensitivity as gs
    from scripts import stop_fit as sf
    import math
    ctx, jspec, masks = gs.worker_context(run_dir)
    _, sign, reversal, contra, determined = ge.polarity_arrays(run_dir)
    run_ctx, params, flip = ge.build_spec_context(ctx, dict(spec=dict(gc.load_base_spec())), masks, sign, reversal, contra, jspec)
    routes = gp.build_routes(masks)
    row = gp.make_row('bench', 'nominal', sf.BASE, routes)
    parts = [gr.edge_offsets(masks, [tuple(e) for e in g['edges']], math.log(g['scale'])) for g in row['groups']]
    parts += [gs.group_offsets(masks, 'channel', name, delta) for name, delta in sf.BASE['knobs'].items()]
    params0 = apply_joint_offsets(params, np.sum(parts, axis=0), jspec)
    gains = np.array(ctx['gains'], dtype=float)
    gains[0] = sf.BASE['gain']
    protocol = bc.case_protocol('nominal')
    world = bc.bath_schedule(protocol)
    run = sb.make_run(dict(run_ctx, world=world), .002, .1, 0., False)
    make_protocol_run = lambda name: sb.make_run(dict(run_ctx, world=bc.bath_schedule(bc.case_protocol(name))), .002, .1, 0., False)
    table = sf.coordinate_table(masks, routes)
    return dict(run=run, make_run=make_protocol_run, params0=params0, gains=gains, jspec=jspec, table=table, apply=apply_joint_offsets, jnp=jnp, masks=masks, routes=routes, run_ctx=run_ctx)


def candidates(env, n, sigma=.005, seed=1):
    rng = np.random.default_rng(seed)
    out = [env['params0']]
    for _ in range(n - 1):
        z = rng.standard_normal(len(env['table']))*sigma
        vec = np.zeros(env['jspec'].size)
        for zi, t in zip(z, env['table']):
            vec[t['index']] = zi*t['bound']
        out.append(env['apply'](env['params0'], vec, env['jspec']))
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--run-dir', type=Path, required=True)
    p.add_argument('--batches', default='1,8,32,128')
    p.add_argument('--seconds', type=float, default=10.)
    p.add_argument('--check', action='store_true')
    p.add_argument('--out', type=Path)
    a = p.parse_args()
    import jax
    import jax.numpy as jnp
    env = setup(a.run_dir)
    step = env['run'].liquid_step
    chunk = batched_chunk(step)
    n_chunks = int(round(a.seconds/.2))
    report = dict(devices=[str(d) for d in jax.devices()], x64=bool(jax.config.jax_enable_x64), seconds=a.seconds, rows=[])
    state0 = env['run'].start_state()
    reference = None
    for b in [int(x) for x in a.batches.split(',')]:
        params = stack_trees(candidates(env, b))
        gains = jnp.broadcast_to(jnp.asarray(env['gains']), (b, 3))
        state = broadcast_tree(state0, b)
        _, warm = timed(lambda: run_batch(chunk, state, params, gains, 1))
        (final, angles), wall = timed(lambda: run_batch(chunk, state, params, gains, n_chunks))
        row = table_row(b, wall, a.seconds)
        row.update(compile_and_first_chunk_s=round(warm, 2), finite=bool(jnp.isfinite(angles).all()), max_abs_joint_rad=float(jnp.max(jnp.abs(angles))))
        report['rows'].append(row)
        print(json.dumps(row), flush=True)
        if reference is None:
            reference = np.asarray(angles[0])
        else:
            row['candidate0_vs_batch1_max_abs_diff_rad'] = float(np.max(np.abs(np.asarray(angles[0]) - reference)))
    if a.check:
        times = np.arange(0., min(a.seconds, 5.) + 1e-9, .02)
        dense = env['run'](env['params0'], times, env['gains'])['dense_joints']
        steps = min(len(dense) - 1, reference.shape[0])
        report['check_vs_existing_rollout_max_abs_diff_rad'] = float(np.max(np.abs(np.asarray(dense)[1:steps + 1] - reference[:steps])))
        print(json.dumps(dict(check=report['check_vs_existing_rollout_max_abs_diff_rad'], steps=int(steps))), flush=True)
    if a.out:
        a.out.write_text(json.dumps(report, indent=1))
    return 0


if __name__ == '__main__':
    sys.exit(main())
