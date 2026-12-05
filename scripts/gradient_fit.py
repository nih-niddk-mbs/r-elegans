"""E154: gradient training of the stop and restart behaviour on the GPU, on short segments started from saved states.

Why: after E146-E153, black-box searches over route scales, relay coordinates and class channel shifts plateaued, and restart (the open blocker, E144) never had a trainable signal. Here the
parameters (the E151 coordinate table plus the diacetyl start-route edges, each inside declared bounds: offset = bound * tanh(z)) are trained by Adam on the gradient of four
amplitude losses through the closed-loop rollout, each on a segment started from a saved state of the E146 best configuration:
  stop     from the state at 40 s with the nominal world (stop cue 40-42 s): rest window 48-58 s, loss relu(log(max joint peak-to-peak / 7e-5)), zero below 0.7e-4 rad
  restart  from the stopped state at 57.4 s, nominal world (start cue 58-60 s): peak-to-peak of every joint in 68-73 s against half its pre-cue 30-40 s value (floor 0.003 rad)
  blocked  from the running no-cue state at 57.4 s, world stop-blocked (diacetyl only): the same amplitude loss (the gait must survive)
  nocue    from the same state, no-cue world: the same amplitude loss
  startblocked  from the stopped state at 57.4 s, world start-blocked (stop cue only): the stop loss on 68-73 s (the rest must hold without the start cue)
Amplitude losses are mean over joints of relu(log(target / peak-to-peak)). The saved states come from the unperturbed E146 best, so a segment started from a changed network is an approximation
(shooting); every candidate is validated on the real 90 s protocols (nominal, stop-blocked, no-cue; `validate`) with the existing H1.2 metrics. The gait band 1.62-1.98 Hz is not in the loss
(only amplitudes are differentiable) and is checked in validation. Nothing here claims restart, H1.2 or biological fidelity until validation says so.
E154i adds restartv: a graded part on the restart segment, the mean-square distance of the window-mean (63-68 s) voltage vector from the mean voltage vector of the running no-cue state (30-40 s),
scaled so the unperturbed stopped network scores 1; it has a slope where the amplitude part has none (E154g/h: restart amplitude stayed at 8.4 because a quiescent network has no amplitude gradient toward a running one).
Sub-commands: snapshot (saves the three states and the reference amplitudes), fit (gradient descent with a batched line search, resumable, allowance in minutes), validate (full-protocol batched forward and H1.2 metrics).
fit: each step takes the exact gradient, then evaluates 8 step sizes (a geometric ladder, --lr is the first centre, in z-norm) along the normalised gradient in one batched forward and accepts the best only if it lowers the total loss
and no guard part (stop, blocked, nocue, startblocked) exceeds 1.1 x its starting value + 0.05 (ceilings.json).
The first line-search run (E154c, without startblocked or guards) moved z by 0.025 and traded the stop away (stop 1.37 -> 6.27) for restart 11.6 -> 0.29: the cycle simply no longer stopped and revived by itself.
The first Adam run (lr 0.05) moved every coordinate by the same amount and silenced the network (control losses 0.25 -> 10), which is why this step is checked rather than trusted.
"""
import argparse
import json
import math
from pathlib import Path
import sys
import time

import numpy as np

from scripts import benchmark_gpu_rollout as bg

DT, CHUNK = .002, 100
STOP_FLOOR = 7e-5
JOINT_FLOOR = .003
START_BOUND = math.log(1000.)
SEGMENTS = dict(
    stop=dict(world='nominal', start='n40', t0=40., t1=58., window=(48., 58.)),
    restart=dict(world='nominal', start='n57', t0=57.4, t1=73., window=(68., 73.), voltage_window=(63., 68.)),
    blocked=dict(world='stop-blocked', start='c57', t0=57.4, t1=73., window=(68., 73.)),
    nocue=dict(world='no-cue', start='c57', t0=57.4, t1=73., window=(68., 73.), freq_window=(62., 73.)),
    startblocked=dict(world='start-blocked', start='n57', t0=57.4, t1=73., window=(68., 73.)))
WEIGHTS = dict(stop=1., restart=0., restartv=5., blocked=0., nocue=0., nocuef=0., startblocked=0.)
NONDIFF = ('nocuef',)
FREQ_BAND = (.985, 1.01)
MAX_STEP = .05
ZMAX = .3
REST_SLACK = 1.15
GUARDS = ('stop', 'blocked', 'nocue', 'startblocked')
GUARD_SLACK = (1.1, .05)
L2 = .01


# ---------------------------------------------------------------- pure helpers

def window_slice(t0, a, b, n_steps, dt=DT):
    """Static (start, end) step indices of the window [a, b) for a segment whose step i ends at time t0 + (i + 1) dt."""
    times = t0 + (np.arange(n_steps) + 1)*dt
    return int(np.searchsorted(times, a - 1e-9)), int(np.searchsorted(times, b - 1e-9))


def stop_loss(angles, sl, floor=STOP_FLOOR):
    import jax.numpy as jnp
    w = angles[sl[0]:sl[1]]
    ptp = jnp.max(jnp.max(w, axis=0) - jnp.min(w, axis=0))
    return jnp.maximum(0., jnp.log(ptp/floor + 1e-12))


def amplitude_loss(angles, sl, target):
    import jax.numpy as jnp
    w = angles[sl[0]:sl[1]]
    ptp = jnp.max(w, axis=0) - jnp.min(w, axis=0)
    return jnp.mean(jnp.maximum(0., jnp.log(target/(ptp + 1e-9))))


def gait_frequency(angles, sl, dt=DT):
    """Interpolated upward-zero-crossing frequency (Hz) of the joint with the largest swing in the window; no gradient (0 if fewer than two crossings)."""
    import jax
    import jax.numpy as jnp
    w = jax.lax.stop_gradient(angles[sl[0]:sl[1]])
    x = w[:, jnp.argmax(jnp.max(w, axis=0) - jnp.min(w, axis=0))]
    x = x - (jnp.max(x) + jnp.min(x))/2
    up = (x[:-1] < 0) & (x[1:] >= 0)
    t = (jnp.arange(x.size - 1) - x[:-1]/(x[1:] - x[:-1] + 1e-30))*dt
    n = jnp.sum(up)
    first = jnp.min(jnp.where(up, t, jnp.inf))
    last = jnp.max(jnp.where(up, t, -jnp.inf))
    return jnp.where(n > 1, (n - 1)/jnp.where(n > 1, last - first, 1.), 0.)


def voltage_loss(volt, sl, ref, scale):
    """Graded progress toward the running state: mean-square distance of the window-mean voltage vector from the running one, in units where the unperturbed stopped network scores 1."""
    import jax.numpy as jnp
    m = jnp.mean(volt[sl[0]:sl[1]], axis=0)
    return jnp.mean((m - ref)**2)/scale


def targets_from_reference(ref_ptp, fraction=.5, floor=JOINT_FLOOR):
    return np.maximum(fraction*np.asarray(ref_ptp, float), floor)


def adam_init(n):
    return dict(m=np.zeros(n), v=np.zeros(n), t=0)


def adam_step(z, g, state, lr=.02, b1=.9, b2=.999, eps=1e-8):
    m = b1*state['m'] + (1 - b1)*g
    v = b2*state['v'] + (1 - b2)*g**2
    t = state['t'] + 1
    z = z - lr*(m/(1 - b1**t))/(np.sqrt(v/(1 - b2**t)) + eps)
    return z, dict(m=m, v=v, t=t)


def ladder(scale, k_low=-5, k_high=2):
    return scale*2.**np.arange(k_low, k_high + 1)


def constrained_direction(d, guard_grads):
    """Euclidean projection of d onto {x: g.x <= 0 for every guard gradient g} (dual NNLS), so no guard part rises to first order and -grad stays a descent direction for the total loss."""
    from scipy.optimize import nnls
    d = np.array(d, float)
    G = np.array([g/np.linalg.norm(g) for g in guard_grads if np.linalg.norm(g) > 0.])
    if len(G) == 0:
        return d
    lam, _ = nnls(G.T, d)
    return d - G.T@lam


def line_search(evaluate, z, grad, loss0, scale, ceilings=None, bands=None, max_shrinks=3, max_step=None, zmax=None):
    """Evaluate a ladder of steps along -grad/|grad| in one batch; return (z, loss, parts, scale, tried) for the best admissible one, or the unchanged z.

    Admissible: finite, below loss0, and every part named in ceilings at or below its ceiling (a part may not trade away a behaviour that already works).
    evaluate(Z) -> (losses, parts) for a batch of z. The next ladder is centred on the chosen step; with no admissible step the ladder shrinks 32-fold and is evaluated again."""
    direction = -grad/(np.linalg.norm(grad) + 1e-30)
    tried = []
    for _ in range(max_shrinks + 1):
        if max_step is not None:
            scale = min(scale, max_step/4)
        sizes = ladder(scale)
        Z = z[None, :] + sizes[:, None]*direction[None, :]
        losses, parts = evaluate(Z)
        losses = np.asarray(losses)
        ok = np.isfinite(losses) & (losses < loss0)
        if zmax is not None:
            ok &= np.linalg.norm(Z, axis=1) <= zmax
        for k, c in (ceilings or {}).items():
            ok &= np.asarray(parts[k]) <= c
        for k, (lo, hi) in (bands or {}).items():
            ok &= (np.asarray(parts[k]) >= lo) & (np.asarray(parts[k]) <= hi)
        tried.append(dict(sizes=sizes.tolist(), losses=losses.tolist(), admissible=ok.tolist(), parts={k: np.asarray(v).tolist() for k, v in parts.items()}))
        if ok.any():
            i = int(np.argmin(np.where(ok, losses, np.inf)))
            return Z[i], float(losses[i]), {k: float(np.asarray(v)[i]) for k, v in parts.items()}, float(sizes[i]), tried
        scale = float(sizes[0])
    return z, loss0, None, scale, tried


def validation_ok(report, baseline, rest_slack=REST_SLACK):
    """Real-protocol check of a candidate against the unperturbed start: gait windows that passed at the start still pass (no-cue, stop-blocked, nominal pre-cue) and the rest ranges (nominal, start-blocked) have not grown by more than rest_slack."""
    by = {r['protocol']: r for r in report}
    base = {r['protocol']: r for r in baseline}
    why = []
    for name in ('no-cue', 'stop-blocked'):
        if all(w['passed'] for w in base[name]['windows']) and not all(w['passed'] for w in by[name]['windows']):
            why.append(f'{name}: a gait window failed')
    if base['nominal']['windows'][0]['passed'] and not by['nominal']['windows'][0]['passed']:
        why.append('nominal: pre-cue gait window failed')
    for name in ('nominal', 'start-blocked'):
        r, b = max(by[name]['rest_range_rad']), max(base[name]['rest_range_rad'])
        if r > rest_slack*b:
            why.append(f'{name}: rest range {r:.3g} above {rest_slack} x {b:.3g}')
    return not why, why


def validation_summary(report):
    return {r['protocol']: dict(control_passed=r['control_passed'], rest_max=max(r['rest_range_rad']) if r['rest_range_rad'] else None, windows_passed=[w['passed'] for w in r['windows']]) for r in report}


def start_coordinates(masks, routes, existing, bound=START_BOUND):
    """Chemical edges of the diacetyl routes to RIS, RIVR, RMDL and RMDR not already in the table (joint-fit vector indices)."""
    chem = np.asarray(masks['chemical'], bool)
    n_chan = int(np.asarray(masks['channels'], bool).sum())
    ei = np.nonzero(chem)
    lookup = {(int(p), int(q)): k for k, (p, q) in enumerate(zip(*ei))}
    ids = list(masks['ids'])
    seen = {t['index'] for t in existing}
    out = []
    for target in ('RIS', 'RIVR', 'RMDL', 'RMDR'):
        route = routes.get(target)
        if not route:
            continue
        for post, pre in list(route['hop1']) + list(route['later']):
            index = n_chan + lookup[(int(post), int(pre))]
            if index not in seen:
                seen.add(index)
                out.append(dict(kind='edge', index=index, bound=bound, label=f'start:{ids[pre]}->{ids[post]}'))
    return out


def save_states(path, states, reference, extras=None):
    import jax
    arrays = {'reference_ptp': np.asarray(reference)}
    for name, value in (extras or {}).items():
        arrays[f'extra__{name}'] = np.asarray(value)
    for name, state in states.items():
        for i, leaf in enumerate(jax.tree_util.tree_leaves(state)):
            arrays[f'{name}__{i}'] = np.asarray(leaf)
    np.savez_compressed(path, **arrays)


def load_extras(path):
    with np.load(path) as z:
        return {k[len('extra__'):]: np.asarray(z[k]) for k in z.files if k.startswith('extra__')}


def load_states(path, template, names=('n40', 'n57', 'c57')):
    import jax
    import jax.numpy as jnp
    leaves, treedef = jax.tree_util.tree_flatten(template)
    out = {}
    with np.load(path) as z:
        for name in names:
            out[name] = jax.tree_util.tree_unflatten(treedef, [jnp.asarray(z[f'{name}__{i}']) if f'{name}__{i}' in z.files else leaf for i, leaf in enumerate(leaves)])
        return out, np.asarray(z['reference_ptp'])


def rollout_outputs(step, state0, params, gains, n_chunks, chunk_length=CHUNK, indices=(1,)):
    import jax

    def chunk(state, _):
        def body(s, __):
            s, out = step(s, params, gains)
            return s, tuple(out[i] for i in indices)
        return jax.lax.scan(body, state, None, length=chunk_length)
    _, outs = jax.lax.scan(jax.checkpoint(chunk), state0, None, length=n_chunks)
    return tuple(o.reshape(-1, o.shape[-1]) for o in outs)


def rollout_angles(step, state0, params, gains, n_chunks, chunk_length=CHUNK):
    return rollout_outputs(step, state0, params, gains, n_chunks, chunk_length)[0]


def rollout_gate(step, state0, params, gains, n_chunks, index, column, chunk_length=CHUNK):
    """Joint angles and the gate gates[index, column] of the brain state at every step."""
    import jax

    def chunk(state, _):
        def body(s, __):
            s, out = step(s, params, gains)
            return s, (out[1], s.brain_body.brain.gates[index, column])
        return jax.lax.scan(body, state, None, length=chunk_length)
    _, (a, h) = jax.lax.scan(jax.checkpoint(chunk), state0, None, length=n_chunks)
    return a.reshape(-1, a.shape[-1]), h.reshape(-1)


def gate_loss(h, sl, kind, target, block=50):
    """Hinge on a gate trace over the window sl: floor_mean/floor_min need the window mean/minimum (of 0.1 s block means) to reach target, ceil_mean/ceil_max need it not to exceed target."""
    import jax.numpy as jnp
    w = h[sl[0]:sl[1]]
    m = (w.shape[0]//block)*block
    blocks = w[:m].reshape(-1, block).mean(axis=1) if m else w
    if kind == 'floor_mean':
        return jnp.maximum(0., target - jnp.mean(w))
    if kind == 'floor_min':
        return jnp.maximum(0., target - jnp.min(blocks))
    if kind == 'ceil_mean':
        return jnp.maximum(0., jnp.mean(w) - target)
    if kind == 'ceil_max':
        return jnp.maximum(0., jnp.max(blocks) - target)
    raise ValueError(kind)


def make_total_loss(steps, states, gains, targets, to_params, segments=SEGMENTS, weights=WEIGHTS, chunk_length=CHUNK, l2=L2, volt=None, probe=None):
    """total(z) -> (loss, parts); steps maps world name -> per-step function, states maps start name -> saved state; volt = (running mean voltage vector, scale) for segments with a voltage_window."""
    import jax.numpy as jnp

    def total(z, st=states):
        params = to_params(z)
        parts = {}
        for key, sp in segments.items():
            n_chunks = int(round((sp['t1'] - sp['t0'])/(chunk_length*DT)))
            if sp.get('gate') is not None:
                g = sp['gate']
                _, h = rollout_gate(steps[sp['world']], st[sp['start']], params, gains, n_chunks, probe['index'], probe['column'], chunk_length)
                parts[key] = gate_loss(h, window_slice(sp['t0'], *g['window'], n_chunks*chunk_length), g['kind'], g['target'])
                continue
            vw = sp.get('voltage_window')
            outs = rollout_outputs(steps[sp['world']], st[sp['start']], params, gains, n_chunks, chunk_length, indices=(1,) if vw is None else (1, 2))
            angles = outs[0]
            sl = window_slice(sp['t0'], *sp['window'], n_chunks*chunk_length)
            parts[key] = stop_loss(angles, sl) if key in ('stop', 'startblocked') else amplitude_loss(angles, sl, targets)
            if vw is not None:
                parts[key + 'v'] = voltage_loss(outs[1], window_slice(sp['t0'], *vw, n_chunks*chunk_length), volt[0], volt[1])
            if sp.get('freq_window') is not None:
                parts[key + 'f'] = gait_frequency(angles, window_slice(sp['t0'], *sp['freq_window'], n_chunks*chunk_length))
        loss = sum(weights[k]*parts[k] for k in parts) + l2*jnp.mean(z**2)
        return loss, parts
    return total


# ---------------------------------------------------------------- stages (server, GPU)

def table_for(env):
    from scripts import stop_fit as sf
    table = list(env['table'])
    return table + start_coordinates(env['masks'], env['routes'], table)


def make_to_params(env, table):
    import jax.numpy as jnp
    index = np.asarray([t['index'] for t in table])
    bound = jnp.asarray([t['bound'] for t in table])

    def to_params(z):
        vec = jnp.zeros(env['jspec'].size).at[index].set(bound*jnp.tanh(z))
        return env['apply'](env['params0'], vec, env['jspec'])
    return to_params


def make_chunker(step, gains):
    import jax
    import jax.numpy as jnp

    @jax.jit
    def chunk(state, params):
        def body(s, _):
            s, o = step(s, params, gains)
            return s, (o[1], o[2])
        state, (a, v) = jax.lax.scan(body, state, None, length=CHUNK)
        return state, a, jnp.mean(v, axis=0)
    return chunk


def anchor_states(starts, chunkers, params):
    """True states at 40 s and 57.4 s (nominal) and 57.4 s (no-cue) under params, from the start of the protocol."""
    states = {}
    for world, marks in (('nominal', {200: 'n40', 287: 'n57'}), ('no-cue', {287: 'c57'})):
        state = starts[world]
        for i in range(1, max(marks) + 1):
            state = chunkers[world](state, params)[0]
            if i in marks:
                states[marks[i]] = state
    return states


def make_batched_stepper(step, gains):
    import jax

    def one(state, params):
        return jax.lax.scan(lambda s, _: (step(s, params, gains)[0], None), state, None, length=CHUNK)[0]
    return jax.jit(jax.vmap(one, in_axes=(0, 0)))


def anchor_states_batched(starts, steppers, params_b, b):
    """Per-candidate versions of the same three states for a batch of b parameter sets (leading axis)."""
    states = {}
    for world, marks in (('nominal', {200: 'n40', 287: 'n57'}), ('no-cue', {287: 'c57'})):
        state = bg.broadcast_tree(starts[world], b)
        for i in range(1, max(marks) + 1):
            state = steppers[world](state, params_b)
            if i in marks:
                states[marks[i]] = state
    return states


def snapshot(env, out):
    import jax.numpy as jnp
    gains = jnp.asarray(env['gains'])
    states, nocue_angles, volts = {}, [], {}
    for world, marks, end in (('nominal', {200: 'n40', 287: 'n57'}, 340), ('no-cue', {287: 'c57'}, 287)):
        run = env['make_run'](world)
        chunk = make_chunker(run.liquid_step, gains)
        state = run.start_state()
        volts[world] = []
        for i in range(1, end + 1):
            state, angles, vmean = chunk(state, env['params0'])
            volts[world].append(np.asarray(vmean))
            if world == 'no-cue':
                nocue_angles.append(np.asarray(angles))
            if i in marks:
                states[marks[i]] = state
    a = np.concatenate(nocue_angles)
    t = (np.arange(len(a)) + 1)*DT
    window = a[(t >= 30.) & (t < 40.)]
    reference = window.max(axis=0) - window.min(axis=0)
    volt_ref = np.mean(volts['no-cue'][150:200], axis=0)
    volt_base = np.mean(volts['nominal'][315:340], axis=0)
    volt_scale = max(float(np.mean((volt_base - volt_ref)**2)), 1e-12)
    save_states(out, states, reference, extras=dict(volt_ref=volt_ref, volt_scale=volt_scale))
    return dict(reference_ptp=reference.tolist(), states=sorted(states), volt_scale=volt_scale, volt_neurons=int(volt_ref.size))


def fit(env, snapshots, out_dir, minutes, lr, max_steps, vweight=WEIGHTS['restartv'], rweight=WEIGHTS['restart'], validate_every=10, zmax=ZMAX, validate_fn=None, problem=None, max_step=MAX_STEP):
    import jax
    import jax.numpy as jnp
    table = problem['table'] if problem else table_for(env)
    validate_fn = validate_fn or (lambda e, zs: validate(e, zs, table=table))
    segments = problem['segments'] if problem else SEGMENTS
    guards = problem['guards'] if problem else GUARDS
    probe = problem.get('probe') if problem else None
    to_params = make_to_params(env, table)
    gains = jnp.asarray(env['gains'])
    template = env['run'].start_state()
    states, reference = load_states(snapshots, template)
    extras = load_extras(snapshots)
    volt = (jnp.asarray(extras['volt_ref']), float(extras['volt_scale'])) if 'volt_ref' in extras else None
    weights = problem['weights'] if problem else dict(WEIGHTS, restartv=vweight, restart=rweight)
    targets = jnp.asarray(targets_from_reference(reference))
    steps = {w: env['make_run'](w).liquid_step for w in ('nominal', 'stop-blocked', 'no-cue', 'start-blocked')}
    total = make_total_loss(steps, states, gains, targets, to_params, segments=segments, weights=weights, volt=volt, probe=probe)
    seg_jac = {}
    for k, sp in segments.items():
        names = [k] + ([k + 'v'] if sp.get('voltage_window') is not None else [])
        seg_total = make_total_loss(steps, states, gains, targets, to_params, segments={k: sp}, weights=dict.fromkeys(weights, 1.), l2=0., volt=volt, probe=probe)

        def vec(z, st, seg_total=seg_total, names=names):
            parts = seg_total(z, st)[1]
            return jnp.stack([parts[n] for n in names]), parts
        seg_jac[k] = (names, jax.jit(jax.jacrev(vec, has_aux=True)))
    batched = jax.jit(jax.vmap(total, in_axes=(0, 0)))
    gains_j = jnp.asarray(env['gains'])
    chunkers = {w: make_chunker(env['make_run'](w).liquid_step, gains_j) for w in ('nominal', 'no-cue')}
    steppers = {w: make_batched_stepper(env['make_run'](w).liquid_step, gains_j) for w in ('nominal', 'no-cue')}
    to_params_b = jax.jit(jax.vmap(to_params))
    starts = {w: env['make_run'](w).start_state() for w in ('nominal', 'no-cue')}
    anchored = 1e-6*np.ones(len(table))

    def evaluate(Z):
        Zj = jnp.asarray(Z)
        st = anchor_states_batched(starts, steppers, to_params_b(Zj), len(Z))
        losses, parts = batched(Zj, st)
        return np.asarray(losses), {k: np.asarray(v) for k, v in parts.items()}
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir/'coordinates.json').write_text(json.dumps(table))
    state_path = out_dir/'fit_state.npz'
    if state_path.exists():
        with np.load(state_path) as f:
            z, t, scale = f['z'], int(f['t']), float(f['scale'])
            z_good = f['z_good'] if 'z_good' in f.files else z.copy()
    else:
        z, t, scale = 1e-6*np.ones(len(table)), 0, lr
        z_good = z.copy()
    started = time.monotonic()
    history = out_dir/'history.jsonl'
    loss_new = None
    ceilings = None
    ceiling_path = out_dir/'ceilings.json'
    if ceiling_path.exists():
        ceilings = json.loads(ceiling_path.read_text())
    baseline = None
    baseline_path = out_dir/'baseline_validation.json'
    if validate_every:
        if baseline_path.exists():
            baseline = json.loads(baseline_path.read_text())
        else:
            baseline = validate_fn(env, [1e-6*np.ones(len(table))])
            baseline_path.write_text(json.dumps(baseline))

    def log(row):
        with history.open('a') as h:
            h.write(json.dumps(row) + '\n')
        print(json.dumps(row), flush=True)

    def checkpoint(z, scale, z_good):
        """Validate z on the real protocols; keep it as the last good vector or roll back to the last good one."""
        try:
            rep = validate_fn(env, [z])
            ok, why = validation_ok(rep, baseline)
            (out_dir/f'validation_step{t}.json').write_text(json.dumps(rep))
            summary = validation_summary(rep)
        except Exception as e:
            ok, why, summary = False, [f'validation error: {e!r}'], None
        log(dict(step=t, validation_ok=ok, reasons=why, summary=summary, rolled_back=not ok))
        if ok:
            return z, scale, z.copy()
        return z_good.copy(), scale/4, z_good
    last_validated = t if validate_every else None
    while t < max_steps and (time.monotonic() - started)/60. < minutes:
        t0 = time.perf_counter()
        if not np.array_equal(z, anchored):
            states = anchor_states(starts, chunkers, to_params(jnp.asarray(z)))
            anchored = z.copy()
        parts, grads = {}, {}
        for k, (names, jf) in seg_jac.items():
            jac, aux = jf(jnp.asarray(z), states)
            parts.update({p: float(x) for p, x in aux.items()})
            grads.update({n: g for n, g in zip(names, np.asarray(jac))})
        loss = sum(weights[p]*parts[p] for p in parts) + L2*float(np.mean(z**2))
        grad = sum(weights[p]*g for p, g in grads.items()) + 2*L2*z/len(z)
        if not np.isfinite(grad).all():
            raise RuntimeError('Nonfinite gradient')
        if ceilings is None:
            ceilings = dict(ceilings={k: GUARD_SLACK[0]*parts[k] + GUARD_SLACK[1] for k in guards}, bands={'nocuef': [FREQ_BAND[0]*parts['nocuef'], FREQ_BAND[1]*parts['nocuef']]} if 'nocuef' in parts else {})
            ceiling_path.write_text(json.dumps(ceilings))
        d = constrained_direction(-grad, [grads[k] for k in guards])
        slopes = {k: float(grads[k]@d/(np.linalg.norm(grads[k])*np.linalg.norm(d) + 1e-30)) for k in guards}
        if np.linalg.norm(d) < 1e-30:
            print('constrained direction is zero', flush=True)
            break
        if -grad@d < -1e-9*np.linalg.norm(grad)*np.linalg.norm(d):
            raise RuntimeError('direction is not a descent direction')
        z_new, loss_new, parts_new, scale_new, tried = line_search(evaluate, z, -d, float(loss), scale, ceilings['ceilings'], ceilings['bands'], max_step=max_step, zmax=zmax)
        row = dict(step=t, loss=float(loss), parts=parts, grad_norm=float(np.linalg.norm(grad)), direction_cos_with_gradient=float(-grad@d/(np.linalg.norm(grad)*np.linalg.norm(d))), guard_slopes=slopes,
                   part_grad_norms={n: float(np.linalg.norm(g)) for n, g in grads.items()}, direction_max_share=float(np.max(np.abs(d))/np.linalg.norm(d)),
                   direction_top=[[table[i]['label'], round(float(d[i]/np.linalg.norm(d)), 3)] for i in np.argsort(-np.abs(d))[:3]],
                   z_norm=float(np.linalg.norm(z)),
                   accepted=parts_new is not None, loss_after=loss_new, parts_after=parts_new, scale=scale_new, tried=tried, wall_s=round(time.perf_counter() - t0, 2))
        log(row)
        z, scale, t = z_new, scale_new, t + 1
        if validate_every and parts_new is not None and t % validate_every == 0:
            z, scale, z_good = checkpoint(z, scale, z_good)
            last_validated = t
        np.savez(state_path, z=z, t=t, scale=scale, loss=loss_new, z_good=z_good)
        if parts_new is None and scale < 1e-6:
            break
    if validate_every and last_validated != t:
        z, scale, z_good = checkpoint(z, scale, z_good)
        np.savez(state_path, z=z, t=t, scale=scale, loss=loss_new, z_good=z_good)
    np.savez(out_dir/'last.npz', z=z, loss=loss_new)
    np.savez(out_dir/'best.npz', z=z_good if validate_every else z, loss=loss_new)
    return dict(steps=t, loss=loss_new, validated=bool(validate_every))


def validate(env, z_list, out_path=None, table=None):
    """Full 90 s protocols (nominal, stop-blocked, no-cue) for a batch of candidates; the existing H1.2 metrics per candidate."""
    import jax
    import jax.numpy as jnp
    from r_elegans import behavior_control as bc
    table = table if table is not None else table_for(env)
    to_params = make_to_params(env, table)
    b = len(z_list)
    params = bg.stack_trees([to_params(jnp.asarray(z)) for z in z_list])
    gains = jnp.broadcast_to(jnp.asarray(env['gains']), (b, 3))
    report = []
    for name in ('nominal', 'stop-blocked', 'no-cue', 'start-blocked'):
        run = env['make_run'](name)
        chunk = bg.batched_chunk(run.liquid_step, record=(1, 6, 7))
        state = bg.broadcast_tree(run.start_state(), b)
        protocol = bc.case_protocol(name)
        n_chunks = int(round(protocol.duration/(CHUNK*DT)))
        outs = []
        for _ in range(n_chunks):
            state, o = chunk(state, params, gains)
            outs.append(o)
        angles, position, heading = (np.asarray(jnp.concatenate([o[i] for o in outs], axis=1)) for i in range(3))
        t = (np.arange(angles.shape[1]) + 1)*DT
        for i in range(b):
            trace = dict(dense_time_s=t, dense_joints=angles[i], dense_position=position[i], dense_heading=heading[i])
            m = bc.metrics(trace, protocol)
            report.append(dict(candidate=i, protocol=name, control_passed=m['control_passed'], rest_range_rad=[w['maximum_raw_joint_range_rad'] for w in m['off']],
                               windows=[dict(window=w['window'], passed=w['passed'], hz=w['frequency_hz'], amplitudes=w['amplitudes']) for w in m['on']],
                               latencies=m['transition_latencies']))
            print(json.dumps(report[-1]), flush=True)
    if out_path:
        Path(out_path).write_text(json.dumps(report, indent=1))
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('command', choices=['snapshot', 'fit', 'validate'])
    p.add_argument('--run-dir', type=Path, required=True)
    p.add_argument('--out-dir', type=Path, required=True)
    p.add_argument('--minutes', type=float, default=180.)
    p.add_argument('--lr', type=float, default=.02)
    p.add_argument('--max-steps', type=int, default=100000)
    p.add_argument('--vweight', type=float, default=WEIGHTS['restartv'], help='weight of the voltage-progress part of restart')
    p.add_argument('--rweight', type=float, default=WEIGHTS['restart'], help='weight of the restart amplitude part (0: monitor only)')
    p.add_argument('--validate-every', type=int, default=10, help='real-protocol validation and rollback every N steps (0: off)')
    p.add_argument('--zmax', type=float, default=ZMAX, help='largest allowed |z|')
    p.add_argument('--z', type=Path, help='npz with z (or best_z) for validate; the unperturbed base is validated as well')
    a = p.parse_args()
    env = bg.setup(a.run_dir)
    a.out_dir.mkdir(parents=True, exist_ok=True)
    snaps = a.out_dir/'snapshots.npz'
    if a.command == 'snapshot':
        print(json.dumps(snapshot(env, snaps)))
    elif a.command == 'fit':
        print(json.dumps(fit(env, snaps, a.out_dir, a.minutes, a.lr, a.max_steps, a.vweight, a.rweight, a.validate_every, a.zmax)))
    else:
        table = table_for(env)
        zs = [np.zeros(len(table)) + 1e-6]
        if a.z:
            with np.load(a.z) as f:
                zs.append(f['z'] if 'z' in f.files else f['best_z'])
        validate(env, zs, a.out_dir/'validation.json')
    return 0


if __name__ == '__main__':
    sys.exit(main())
