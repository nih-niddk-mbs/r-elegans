"""GPU gradient of a behaviour-segment loss through the closed-loop rollout (measurement only; nothing trained).

Question: can we differentiate an amplitude loss of the closed-loop liquid-medium rollout with respect to sparse log-scale coordinates (the E151 coordinate table), at what cost per
simulated second and batch size, and is the gradient correct (central finite difference along a random direction)? The loss is the mean over the 11 joints of the peak-to-peak
joint angle in the last `--window` seconds of the segment, a smooth-enough surrogate for 'the gait is running' (large) or 'the worm is at rest' (small), started from the rollout start
state with the E146 best configuration. The loop is an outer `lax.scan` over 0.2 s chunks with `jax.checkpoint` on each chunk, so memory grows with the number of chunks, not steps.
Note: `apply_joint_offsets` keeps exact identity (and zero gradient) at offset exactly 0, so coordinates start at 1e-6. Usage on the server:
CUDA_VISIBLE_DEVICES=0 python -m scripts.benchmark_gpu_gradient --run-dir RUN --seconds 4 --batches 1,8,32 --window 1
"""
import argparse
import json
from pathlib import Path
import sys
import time

import numpy as np

from scripts import benchmark_gpu_rollout as bg


def segment_loss(step, state0, gains, n_chunks, window_steps, to_params, chunk_length=100):
    """loss(theta) -> scalar: mean joint peak-to-peak over the last window_steps steps of an n_chunks x chunk_length segment."""
    import jax
    import jax.numpy as jnp

    def loss(theta):
        params = to_params(theta)

        def chunk(state, _):
            def body(s, __):
                s, out = step(s, params, gains)
                return s, out[1]
            return jax.lax.scan(body, state, None, length=chunk_length)
        _, angles = jax.lax.scan(jax.checkpoint(chunk), state0, None, length=n_chunks)
        a = angles.reshape(-1, angles.shape[-1])[-window_steps:]
        return jnp.mean(jnp.max(a, axis=0) - jnp.min(a, axis=0))
    return loss


def directional_check(value_and_grad, theta, direction, eps=1e-3):
    import jax.numpy as jnp
    v, g = value_and_grad(theta)
    plus, _ = value_and_grad(theta + eps*direction)
    minus, _ = value_and_grad(theta - eps*direction)
    return dict(loss=float(v), grad_norm=float(jnp.linalg.norm(g)), analytic=float(jnp.vdot(g, direction)), finite_difference=float((plus - minus)/(2*eps)), finite=bool(jnp.isfinite(g).all()))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--run-dir', type=Path, required=True)
    p.add_argument('--seconds', type=float, default=4.)
    p.add_argument('--window', type=float, default=1.)
    p.add_argument('--batches', default='1,8,32')
    p.add_argument('--out', type=Path)
    a = p.parse_args()
    import jax
    import jax.numpy as jnp
    env = bg.setup(a.run_dir)
    k = len(env['table'])
    index = np.asarray([t['index'] for t in env['table']])
    bound = jnp.asarray([t['bound'] for t in env['table']])

    def to_params(theta):
        vec = jnp.zeros(env['jspec'].size).at[index].set(theta*bound)
        return env['apply'](env['params0'], vec, env['jspec'])
    n_chunks = int(round(a.seconds/.2))
    loss = segment_loss(env['run'].liquid_step, env['run'].start_state(), jnp.asarray(env['gains']), n_chunks, int(round(a.window/.002)), to_params)
    vg = jax.jit(jax.value_and_grad(loss))
    rng = np.random.default_rng(1)
    theta0 = jnp.asarray(1e-6*np.ones(k))
    direction = jnp.asarray(rng.standard_normal(k))
    direction = direction/jnp.linalg.norm(direction)
    report = dict(devices=[str(d) for d in jax.devices()], coordinates=k, seconds=a.seconds, window=a.window, rows=[])
    t0 = time.perf_counter()
    jax.block_until_ready(vg(theta0))
    report['compile_and_first_gradient_s'] = round(time.perf_counter() - t0, 2)
    t0 = time.perf_counter()
    jax.block_until_ready(vg(theta0))
    report['gradient_s_batch1'] = round(time.perf_counter() - t0, 3)
    report['check'] = directional_check(vg, theta0 + 1e-3*direction, direction)
    print(json.dumps(dict(compile_s=report['compile_and_first_gradient_s'], gradient_s_batch1=report['gradient_s_batch1'], check=report['check'])), flush=True)
    for b in [int(x) for x in a.batches.split(',') if int(x) > 1]:
        bvg = jax.jit(jax.vmap(jax.value_and_grad(loss)))
        thetas = jnp.asarray(1e-6 + 1e-3*rng.standard_normal((b, k)))
        t0 = time.perf_counter()
        jax.block_until_ready(bvg(thetas))
        first = time.perf_counter() - t0
        t0 = time.perf_counter()
        values, grads = bvg(thetas)
        jax.block_until_ready(grads)
        wall = time.perf_counter() - t0
        row = dict(batch=b, compile_and_first_s=round(first, 2), gradient_s=round(wall, 3), candidate_sim_s_per_wall_s=round(b*a.seconds/wall, 3), finite=bool(jnp.isfinite(grads).all()),
                   loss_range=[float(values.min()), float(values.max())])
        report['rows'].append(row)
        print(json.dumps(row), flush=True)
    if a.out:
        a.out.write_text(json.dumps(report, indent=1))
    return 0


if __name__ == '__main__':
    sys.exit(main())
