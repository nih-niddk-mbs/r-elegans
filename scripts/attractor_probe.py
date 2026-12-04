"""E155: establish the two attractors of the E146 best network (no cue, fixed parameters), before any further fitting.

Stages (each saves JSON next to the state files; a stage that fails does not stop the others):
  persist  both attractors held for a long time with no cue: the stopped state (stop cue given, start cue blocked) and the running state (no cue), 5 s windows of joint swing, gait frequency and state change
  fixed    rest state: residual of the one-step map and the eigenvalues of its Jacobian (continuous exponent re, frequency hz); a Hopf-like weakly damped pair near the gait frequency would show here
  cycle    running state: period from zero crossings, Floquet multipliers from the Jacobian of the m-step map at m-1, m, m+1 steps (one multiplier near 1 is the phase direction), 8 phase states
  basin    outcome of 30 s no-cue runs started on the line rest + lambda (cycle phase - rest) for the 8 phases (lambda* = smallest lambda from which every larger lambda runs), and from random
           coordinate-wise perturbations of each attractor (size relative to the rest-cycle distance)
The reduced state excludes time, position and heading (frozen at their base values); the world is constant after 90 s, so the analysis is of the autonomous no-cue system.
Nothing here is fitted; it measures what the base network already does.
"""
import argparse
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np

from scripts import benchmark_gpu_rollout as bg
from scripts import gradient_fit as gf

DT, CHUNK = gf.DT, gf.CHUNK
EXCLUDE = ('time', 'position', 'heading')
LAMBDAS = (0., .005, .01, .02, .04, .07, .1, .15, .2, .3, .4, .5, .6, .7, .8, .9, 1.)
PHASES = 8
SIZES = (.01, .03, .1, .3, 1.)
REST_PTP, RUN_FRACTION = 1e-3, .5
FIXED_STEPS = 50


# ---------------------------------------------------------------- pure helpers

def float_split(state, exclude=EXCLUDE):
    """pack(state) -> flat float vector of the floating leaves not named in exclude; unpack(x, base) rebuilds a state (excluded and non-float leaves from base)."""
    import jax
    import jax.numpy as jnp
    flat, treedef = jax.tree_util.tree_flatten_with_path(state)
    names = [jax.tree_util.keystr(p) for p, _ in flat]
    leaves = [jnp.asarray(leaf) for _, leaf in flat]
    keep = [bool(jnp.issubdtype(leaf.dtype, jnp.floating)) and not any(e in n.lower() for e in exclude) for n, leaf in zip(names, leaves)]
    shapes = [leaf.shape for leaf in leaves]
    sizes = [int(np.prod(s)) if k else 0 for s, k in zip(shapes, keep)]
    if not any(keep):
        raise ValueError('No floating state leaves left to analyse')
    segments, k0 = [], 0
    for n, k, s in zip(names, keep, sizes):
        if k:
            segments.append((n, k0, k0 + s))
            k0 += s

    def pack(st):
        return jnp.concatenate([jnp.ravel(leaf) for leaf, k in zip(jax.tree_util.tree_leaves(st), keep) if k])

    def unpack(x, base):
        out, i = [], 0
        for leaf, k, s, n in zip(jax.tree_util.tree_leaves(base), keep, shapes, sizes):
            if k:
                out.append(jnp.reshape(x[i:i + n], s).astype(jnp.asarray(leaf).dtype))
                i += n
            else:
                out.append(leaf)
        return jax.tree_util.tree_unflatten(treedef, out)
    return SimpleNamespace(pack=pack, unpack=unpack, n=k0, segments=segments, shapes=[s for s, k in zip(shapes, keep) if k])


def state_map(step, params, gains, base, split):
    """F(x): the reduced state after one step."""
    def F(x):
        return split.pack(step(split.unpack(x, base), params, gains)[0])
    return F


def power_map(F, m):
    import jax

    def Fm(x):
        return jax.lax.fori_loop(0, m, lambda i, y: F(y), x)
    return Fm


def jacobian(F, x, block=256):
    """Dense Jacobian of F at x by blocks of forward-mode tangents."""
    import jax
    import jax.numpy as jnp
    n = int(x.size)

    @jax.jit
    def cols(x, idx):
        V = jax.nn.one_hot(idx, n, dtype=x.dtype)
        return jax.vmap(lambda v: jax.jvp(F, (x,), (v,))[1])(V)
    out = []
    for i in range(0, n, block):
        idx = jnp.arange(i, i + block)
        out.append(np.asarray(cols(x, jnp.where(idx < n, idx, -1))))
    return np.concatenate(out, axis=0)[:n].T


def leading_eigs(matvec, n, k, ncv=None, tol=1e-8, seed=0):
    """The k eigenvalues of largest modulus of a matrix given only by its action (ARPACK); (values, converged)."""
    from scipy.sparse.linalg import ArpackNoConvergence, LinearOperator, eigs
    op = LinearOperator((n, n), matvec=matvec, dtype=np.float64)
    v0 = np.random.default_rng(seed).normal(size=n)
    try:
        return eigs(op, k=k, which='LM', ncv=ncv or min(n - 1, max(3*k, 60)), tol=tol, v0=v0, return_eigenvectors=False), True
    except ArpackNoConvergence as e:
        return np.asarray(e.eigenvalues), False


def spectrum(Fm, x, k=40, dense_max=1500):
    """Eigenvalues of the Jacobian of Fm at x: all of them if the dimension is small, else the k of largest modulus without forming the matrix; (values, converged)."""
    import jax
    import jax.numpy as jnp
    if x.size <= dense_max:
        return np.linalg.eigvals(jacobian(Fm, x)), True
    jv = jax.jit(lambda v: jax.jvp(Fm, (x,), (v,))[1])
    return leading_eigs(lambda v: np.asarray(jv(jnp.asarray(v, dtype=x.dtype)), dtype=np.float64), int(x.size), k)


def mode_table(eigs, dt, count=12, neutral_tol=1e-6):
    mags = np.abs(eigs)
    order = np.argsort(-mags)
    s = np.log(eigs[order] + 0j)/dt
    rows = [dict(abs=float(mags[i]), re_per_s=float(s[j].real), hz=float(abs(s[j].imag)/(2*np.pi))) for j, i in enumerate(order[:count])]
    return dict(n=int(len(eigs)), neutral=int(np.sum(np.abs(mags - 1) < neutral_tol)), outside=int(np.sum(mags > 1 + neutral_tol)), leading=rows)


def floquet_table(eigs, steps, dt, count=12):
    mags = np.abs(eigs)
    order = np.argsort(-mags)
    rows = [dict(abs=float(mags[i]), arg_rad=float(np.angle(eigs[i])), exponent_per_s=float(np.log(max(mags[i], 1e-300))/(steps*dt))) for i in order[:count]]
    near = np.argsort(np.abs(eigs - 1))[:3]
    return dict(n=int(len(eigs)), closest_to_one=[dict(abs=float(mags[i]), distance=float(abs(eigs[i] - 1))) for i in near], leading=rows,
                outside_unit_circle_excluding_phase=int(np.sum(mags > 1.001) - (1 if mags[near[0]] > 1.001 else 0)))


def classify(final_ptp, ref_ptp, rest_ptp=REST_PTP, fraction=RUN_FRACTION):
    return np.where(final_ptp > fraction*ref_ptp, 'running', np.where(final_ptp < rest_ptp, 'rest', 'other'))


def lambda_star(lams, outcomes):
    """Smallest lambda from which every larger lambda ends running; None if the last one does not run."""
    star = None
    for lam, o in zip(lams[::-1], outcomes[::-1]):
        if o != 'running':
            break
        star = lam
    return star


# ---------------------------------------------------------------- stages

def window_row(a, state_vec, prev, t_end):
    import jax.numpy as jnp
    return dict(t_end_s=round(t_end, 3), ptp_max_rad=float((a.max(axis=0) - a.min(axis=0)).max()), hz=float(gf.gait_frequency(jnp.asarray(a), (0, len(a)))),
                state_change_max=None if prev is None else float(np.max(np.abs(state_vec - prev))), state_norm=float(np.linalg.norm(state_vec)))


def persist(env, out_dir, seconds):
    import jax.numpy as jnp
    gains = jnp.asarray(env['gains'])
    summary, states = {}, {}
    per = int(round(5./(CHUNK*DT)))
    for label, world in (('rest', 'start-blocked'), ('running', 'no-cue')):
        run = env['make_run'](world)
        chunk = gf.make_chunker(run.liquid_step, gains)
        state = run.start_state()
        split = float_split(state)
        rows, buf, prev = [], [], None
        for i in range(1, int(round(seconds/(CHUNK*DT))) + 1):
            state, angles, _ = chunk(state, env['params0'])
            buf.append(np.asarray(angles))
            if i % per == 0:
                x = np.asarray(split.pack(state))
                rows.append(window_row(np.concatenate(buf), x, prev, i*CHUNK*DT))
                buf, prev = [], x
                print(label, json.dumps(rows[-1]), flush=True)
        states[label] = state
        summary[label] = rows
    gf.save_states(out_dir/'attractor_states.npz', states, np.zeros(11))
    summary['state_dimension'] = split.n
    summary['excluded_leaves'] = list(EXCLUDE)
    (out_dir/'persist.json').write_text(json.dumps(summary, indent=1))
    return summary


def load_attractors(env, out_dir, names=('rest', 'running')):
    states, _ = gf.load_states(out_dir/'attractor_states.npz', env['run'].start_state(), names=names)
    return states


def fixed(env, out_dir, steps=FIXED_STEPS, k=40):
    import jax
    import jax.numpy as jnp
    base = load_attractors(env, out_dir)['rest']
    split = float_split(base)
    F = state_map(env['make_run']('start-blocked').liquid_step, env['params0'], jnp.asarray(env['gains']), base, split)
    x = split.pack(base)
    r = np.asarray(jax.jit(F)(x) - x)
    per_leaf = sorted(((float(np.max(np.abs(r[a:b]))), n) for n, a, b in split.segments), reverse=True)[:8]
    eig, converged = spectrum(power_map(F, steps), x, k)
    out = dict(dimension=split.n, residual_max=float(np.max(np.abs(r))), residual_by_leaf=per_leaf, map_steps=steps, converged=converged, modes=mode_table(eig, steps*DT))
    (out_dir/'fixed.json').write_text(json.dumps(out, indent=1))
    return out


def cycle(env, out_dir, seconds=20., k=24, floquet=True):
    import jax
    import jax.numpy as jnp
    gains = jnp.asarray(env['gains'])
    base = load_attractors(env, out_dir)['running']
    run = env['make_run']('no-cue')
    chunk = gf.make_chunker(run.liquid_step, gains)
    state, buf = base, []
    for _ in range(int(round(seconds/(CHUNK*DT)))):
        state, angles, _ = chunk(state, env['params0'])
        buf.append(np.asarray(angles))
    a = np.concatenate(buf)
    late = a[len(a)//4:]
    f = float(gf.gait_frequency(jnp.asarray(late), (0, len(late))))
    m0 = int(round(1./(f*DT)))
    split = float_split(state)
    F = state_map(run.liquid_step, env['params0'], gains, state, split)
    x0 = split.pack(state)
    out = dict(dimension=split.n, frequency_hz=f, period_steps=m0, ptp_by_joint=(late.max(axis=0) - late.min(axis=0)).tolist(), floquet={})
    for m in (m0 - 1, m0, m0 + 1) if floquet else ():
        eig, converged = spectrum(power_map(F, m), x0, k)
        out['floquet'][str(m)] = dict(floquet_table(eig, m, DT), converged=converged)
    step_j = jax.jit(lambda s: run.liquid_step(s, env['params0'], gains)[0])
    phases, s, k = {}, state, 0
    for i in range(m0):
        if i == k*m0//PHASES and k < PHASES:
            phases[f'ph{k}'] = s
            k += 1
        s = step_j(s)
    gf.save_states(out_dir/'cycle_phases.npz', phases, np.zeros(11))
    (out_dir/('cycle.json' if floquet else 'phases.json')).write_text(json.dumps(out, indent=1))
    return out


def basin(env, out_dir, seconds=30.):
    import jax
    import jax.numpy as jnp
    gains = jnp.asarray(env['gains'])
    template = env['run'].start_state()
    rest = load_attractors(env, out_dir, ('rest',))['rest']
    phases, _ = gf.load_states(out_dir/'cycle_phases.npz', template, names=tuple(f'ph{k}' for k in range(PHASES)))
    ref_ptp = json.loads((out_dir/'persist.json').read_text())['running'][-1]['ptp_max_rad']
    split = float_split(rest)
    R = np.asarray(split.pack(rest))
    Cs = [np.asarray(split.pack(phases[f'ph{k}'])) for k in range(PHASES)]
    starts, labels = [], []
    for k, C in enumerate(Cs):
        for lam in LAMBDAS:
            starts.append(R + lam*(C - R))
            labels.append(dict(kind='axis', phase=k, lam=lam))
    rng = np.random.default_rng(1)
    for kind, A, B in (('around_running', Cs[0], R), ('around_rest', R, Cs[0])):
        for s in SIZES:
            for rep in range(8):
                starts.append(A + s*(B - A)*rng.normal(size=R.size))
                labels.append(dict(kind=kind, size=s, rep=rep))
    nb = len(starts)
    run = env['make_run']('no-cue')
    state = jax.vmap(lambda x: split.unpack(x, rest))(jnp.asarray(np.stack(starts)))
    chunk = bg.batched_chunk(run.liquid_step, record=(1,))
    params = bg.broadcast_tree(env['params0'], nb)
    gains_b = jnp.broadcast_to(gains, (nb, 3))
    per = int(round(5./(CHUNK*DT)))
    buf, series = [], []
    for i in range(1, int(round(seconds/(CHUNK*DT))) + 1):
        state, o = chunk(state, params, gains_b)
        buf.append(np.asarray(o[0]))
        if i % per == 0:
            a = np.concatenate(buf, axis=1)
            series.append((a.max(axis=1) - a.min(axis=1)).max(axis=1))
            buf = []
    series = np.stack(series, axis=1)
    outcome = classify(series[:, -1], ref_ptp)
    out = dict(candidates=nb, reference_running_ptp=ref_ptp, window_s=5., axis={}, random={})
    for k in range(PHASES):
        idx = [i for i, lb in enumerate(labels) if lb['kind'] == 'axis' and lb['phase'] == k]
        out['axis'][f'ph{k}'] = dict(lambda_star=lambda_star(list(LAMBDAS), [str(outcome[i]) for i in idx]), outcomes=[str(outcome[i]) for i in idx])
    for kind in ('around_running', 'around_rest'):
        for s in SIZES:
            idx = [i for i, lb in enumerate(labels) if lb['kind'] == kind and lb['size'] == s]
            out['random'][f'{kind}@{s}'] = {c: int(sum(outcome[i] == c for i in idx)) for c in ('running', 'rest', 'other')}
    out['final_ptp'] = {str(i): float(series[i, -1]) for i in range(nb)}
    (out_dir/'basin.json').write_text(json.dumps(out, indent=1))
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--run-dir', type=Path, required=True)
    p.add_argument('--out-dir', type=Path, required=True)
    p.add_argument('--stages', default='persist,fixed,cycle,basin')
    p.add_argument('--seconds', type=float, default=300., help='persistence run length')
    p.add_argument('--basin-seconds', type=float, default=30.)
    a = p.parse_args()
    env = bg.setup(a.run_dir)
    a.out_dir.mkdir(parents=True, exist_ok=True)
    errors = {}
    for name in a.stages.split(','):
        try:
            result = dict(persist=lambda: persist(env, a.out_dir, a.seconds), fixed=lambda: fixed(env, a.out_dir), cycle=lambda: cycle(env, a.out_dir), phases=lambda: cycle(env, a.out_dir, floquet=False),
                          basin=lambda: basin(env, a.out_dir, a.basin_seconds))[name]()
            print(name, 'done', json.dumps({k: v for k, v in result.items() if k in ('modes', 'floquet', 'axis', 'random', 'frequency_hz', 'residual_max', 'dimension')})[:3000], flush=True)
        except Exception as e:
            errors[name] = repr(e)
            print(name, 'FAILED', repr(e), flush=True)
    (a.out_dir/'stage_errors.json').write_text(json.dumps(errors))
    return 1 if errors else 0


if __name__ == '__main__':
    sys.exit(main())
