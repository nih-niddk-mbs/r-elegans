"""E222: titrate every cord cell to a sustained oscillation (user, 2026-12-07: sustained rhythms are driven by individual cells).

Cells are isolated (every chemical edge and gap junction off, log offset -30) and driven by a staircase of imposed excitatory conductance (reversal at the model's excitatory reversal potential): 0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1 nS, 8 s per step, the last 5 s measured
(100 Hz samples of the cell voltage). Because the cells are independent, one network rollout evaluates a different parameter vector for every cell: a candidate carries a log-scale for each of the 16 voltage-gated channel types of each of the 50 cord cells
(DA, VA, DB, VB, AS; the leak is not changed; GABAergic DD/VD cells are left alone), and every cell has its own CMA-ES (16 coordinates, log scale between -2 and +6, i.e. x0.14 to x403, population 64, start x30 with sigma 0.2 of the range). Per cell and drive step:
swing = voltage range; the normalized autocorrelation r at its best lag between 0.25 and 2 s gives the period (frequency 0.5-4 Hz); a step oscillates if swing >= 10 mV and r >= 0.5. Fitness (lower is better) = -(L + 0.25 (n - L)) - 0.3 s0 - 0.2 s1 + 0.03 mean|z|, with L the longest run of
consecutive oscillating steps, n the number of oscillating steps, s0 = clip((log10 max swing + 2)/3, 0, 1) (shaping from 0.01 mV to 10 mV), s1 = min(1, mean swing of the oscillating steps/20 mV) and z the log-scales (a mild preference for small changes: titration, not maximal scaling).
After the time allowance (the allowance ends the search, not the validation) the best vector of every cell is combined in one parameter set and re-run with 20 s steps; the table of per-cell log-scales is written to `titration-s<k>.json` and the offset vector to `titration-vector-s<k>.npz`.
This is an imposed, literature-motivated construction (A-class oscillation through UNC-2, Gao et al. 2018; distributed B-cell oscillators, Xu et al. 2018, Fouad et al. 2018), not an emergent result; coupling, proprioception and the body are not part of it.
"""
import argparse
import json
from pathlib import Path
import sys
import time

import numpy as np

from scripts import benchmark_gpu_rollout as bg
from scripts import cord_operating_point as op
from scripts import gradient_fit as gf
from scripts import isolated_cells as ic
from scripts import jazz_map as jm
from scripts import peptide_evolve as pe

LEVELS = (.005, .01, .02, .05, .1, .2, .5, 1.)
STEP_S = 8.
FINAL_STEP_S = 20.
MEASURE_S = 5.
TITRATE_CLASSES = ('DA', 'VA', 'DB', 'VB', 'AS')
N_CHANNELS = 16
Z_LO, Z_HI = -2., 6.
Z_START = np.log(30.)
SIGMA0 = .2
BATCH = 64
SAMPLE_HZ = 100.
SWING_MV, R_MIN = 10., .5
LAG_RANGE_S = (.25, 2.)


def decode(u):
    """Unit cube -> log-scales."""
    return Z_LO + (Z_HI - Z_LO)*np.asarray(u, float)


def encode(z):
    return (np.asarray(z, float) - Z_LO)/(Z_HI - Z_LO)


def step_metrics(v, hz=SAMPLE_HZ):
    """(swing in mV, normalized autocorrelation r at its best lag in LAG_RANGE_S, frequency in Hz at that lag) of one voltage window."""
    v = np.asarray(v, float)
    swing = float(v.max() - v.min())
    x = v - v.mean()
    n = len(x)
    power = float(np.dot(x, x))
    if power < 1e-12:
        return swing, 0., 0.
    acf = np.fft.irfft(np.abs(np.fft.rfft(x, 2*n))**2)[:n]/power
    lo, hi = int(round(LAG_RANGE_S[0]*hz)), min(int(round(LAG_RANGE_S[1]*hz)), n - 1)
    lag = lo + int(np.argmax(acf[lo:hi + 1]))
    return swing, float(acf[lag]), hz/lag


def oscillates(swing, r):
    return swing >= SWING_MV and r >= R_MIN


def longest_run(flags):
    best = run = 0
    for f in flags:
        run = run + 1 if f else 0
        best = max(best, run)
    return best


def cell_fitness(swings, flags, z):
    """Fitness of one cell candidate from its per-step swings (mV) and oscillation flags and its log-scales z."""
    flags = list(flags)
    n, run = sum(flags), longest_run(flags)
    s0 = float(np.clip((np.log10(max(max(swings), 1e-3)) + 2.)/3., 0., 1.))
    osc = [s for s, f in zip(swings, flags) if f]
    s1 = min(1., float(np.mean(osc))/20.) if osc else 0.
    return -(run + .25*(n - run)) - .3*s0 - .2*s1 + .03*float(np.mean(np.abs(z)))


def entry_index(masks, cells):
    """[len(cells), N_CHANNELS] indices of the free (cell, channel) entries in the density part of the joint-fit vector."""
    ci = np.nonzero(masks['channels'])
    lookup = {(int(a), int(b)): k for k, (a, b) in enumerate(zip(*ci))}
    return np.array([[lookup[(int(c), ch)] for ch in range(N_CHANNELS)] for c in cells])


def build_vector(masks, index, z):
    """Isolation vector (synapses off) with the log-scales z [cells, N_CHANNELS] on the entries `index`."""
    v = ic.isolation_vector(masks)
    v[index] = z
    return v


def series_chunk(step, cells):
    import jax
    import jax.numpy as jnp
    idx = jnp.asarray(cells)

    def chunk(state, params, gains):
        def body(s, _):
            s, o = step(s, params, gains)
            return s, o[2][idx]
        s, v = jax.lax.scan(body, state, None, length=gf.CHUNK)
        return s, v[::5]
    return jax.jit(jax.vmap(chunk))


def rollout(env, run, chunk, vecs, rows):
    import jax.numpy as jnp
    n = len(vecs)
    params = bg.stack_trees([env['apply'](env['params0'], v, env['jspec']) for v in vecs])
    gains = jnp.broadcast_to(jnp.asarray(env['gains']), (n, 3))
    state = bg.broadcast_tree(run.start_state(), n)
    parts = []
    for _ in range(int(round(rows[-1][4]/(gf.CHUNK*gf.DT)))):
        state, v = chunk(state, params, gains)
        parts.append(np.asarray(v))
    return np.concatenate(parts, axis=1)          # [batch, samples, cells]


def measure(series, rows, measure_s=MEASURE_S):
    """Per candidate and cell: (swings, r, frequencies) over the drive steps; series is [batch, samples, cells]."""
    b, _, k = series.shape
    out = np.zeros((b, k, len(rows), 3))
    for s, (_, _, _, a, e) in enumerate(rows):
        lo, hi = int(round((e - measure_s)*SAMPLE_HZ)), int(round(e*SAMPLE_HZ))
        for i in range(b):
            for j in range(k):
                out[i, j, s] = step_metrics(series[i, lo:hi, j])
    return out


def setup(a):
    import numpy as _np
    from r_elegans import behavior_control as bc
    from scripts import behavior_scoreboard as sb
    from scripts import breadth_evolve as be
    env = bg.setup(a.run_dir)
    ids = list(env['masks']['ids'])
    members = op.class_members(ids)
    cells = _np.concatenate([members[c] for c in TITRATE_CLASSES])
    index = entry_index(env['masks'], cells)
    reversal = float(env['run_ctx']['sc'].excitatory_reversal_mV)
    return env, ids, cells, index, reversal, (bc, sb, be)


def make_run(env, reversal, mods, rows, n_cells):
    bc, sb, be = mods
    return sb.make_run(dict(env['run_ctx'], world=bc.bath_schedule(be.GaitFull())), .002, .1, 0., False, diagnostic_membrane=jm.make_probe(rows, np.ones(len(env['masks']['ids'])), reversal))


def evolve(a):
    env, ids, cells, index, reversal, mods = setup(a)
    rows = ic.staircase(LEVELS, STEP_S)
    run = make_run(env, reversal, mods, rows, len(cells))
    chunk = series_chunk(run.liquid_step, cells)
    k = len(cells)
    state_path = a.out_dir/('evo-s%d.json' % a.shard)
    if state_path.exists():
        st = json.loads(state_path.read_text())
        cmas = [pe.CMA.from_dict(d) for d in st['cmas']]
    else:
        start = encode(np.full(N_CHANNELS, Z_START + (np.log(a.start_factor/30.) if a.start_factor else 0.)))
        cmas = [pe.CMA(start, SIGMA0, BATCH) for _ in range(k)]
        st = dict(elapsed=0., gen=0, best=[dict(fitness=1e9, z=None, n_osc=0, run=0, swing=0., hz=0.) for _ in range(k)])
    while st['elapsed'] < a.hours*3600. and (a.max_gen is None or st['gen'] < a.max_gen):
        t0 = time.time()
        xs = np.stack([np.clip(cmas[c].ask(np.random.default_rng([a.seed, a.shard, c, st['gen']])), 0., 1.) for c in range(k)], axis=1)     # [BATCH, cells, 16]
        zs = decode(xs)
        vecs = [build_vector(env['masks'], index, zs[i]) for i in range(BATCH)]
        res = measure(rollout(env, run, chunk, vecs, rows), rows)                       # [BATCH, cells, steps, 3]
        for c in range(k):
            f = np.zeros(BATCH)
            for i in range(BATCH):
                sw, r = res[i, c, :, 0], res[i, c, :, 1]
                flags = [oscillates(s_, r_) for s_, r_ in zip(sw, r)]
                f[i] = cell_fitness(sw, flags, zs[i, c])
                if f[i] < st['best'][c]['fitness']:
                    osc_sw = [s_ for s_, fl in zip(sw, flags) if fl]
                    st['best'][c] = dict(fitness=float(f[i]), z=zs[i, c].tolist(), n_osc=int(sum(flags)), run=longest_run(flags), swing=float(np.mean(osc_sw)) if osc_sw else 0.,
                                         hz=float(np.median([res[i, c, s_, 2] for s_, fl in enumerate(flags) if fl])) if osc_sw else 0.)
            cmas[c].tell(xs[:, c], f)
        st.update(gen=st['gen'] + 1, elapsed=st['elapsed'] + time.time() - t0, cmas=[m.to_dict() for m in cmas])
        runs = np.array([b['run'] for b in st['best']])
        print('shard %d gen %d %.0fs (elapsed %.2f h): cells with an oscillating step %d of %d, with a run of at least 3 steps %d, median best run %.0f' % (
            a.shard, st['gen'] - 1, time.time() - t0, st['elapsed']/3600., int((runs > 0).sum()), k, int((runs >= 3).sum()), float(np.median(runs))), flush=True)
        state_path.write_text(json.dumps(st))
    final(a, env, ids, cells, index, reversal, mods, st)


def final(a, env, ids, cells, index, reversal, mods, st):
    """Combine the best vector of every cell, re-run with 20 s steps and write the table and the offset vector."""
    z = np.stack([np.array(b['z']) if b['z'] is not None else np.zeros(N_CHANNELS) for b in st['best']])
    vec = build_vector(env['masks'], index, z)
    rows = ic.staircase(LEVELS, FINAL_STEP_S)
    run = make_run(env, reversal, mods, rows, len(cells))
    chunk = series_chunk(run.liquid_step, cells)
    res = measure(rollout(env, run, chunk, [vec], rows), rows)[0]                       # [cells, steps, 3]
    table = {}
    for c, cell in enumerate(cells):
        flags = [oscillates(res[c, s, 0], res[c, s, 1]) for s in range(len(rows))]
        table[ids[int(cell)]] = dict(z=z[c].tolist(), search=st['best'][c], validated_steps=[bool(f) for f in flags], run=longest_run(flags),
                                     swing_mV=[float(x) for x in res[c, :, 0]], hz=[float(x) for x in res[c, :, 2]])
    (a.out_dir/('titration-s%d.json' % a.shard)).write_text(json.dumps(table))
    np.savez(a.out_dir/('titration-vector-s%d.npz' % a.shard), vector=vec, cells=np.array([ids[int(c)] for c in cells]), z=z)
    by_class = {}
    for name in TITRATE_CLASSES:
        members = [n for n in table if n in {ids[int(i)] for i in op.class_members(ids)[name]}]
        by_class[name] = members
    print('final validation (20 s steps, combined vector): cells with a validated run of at least 3 steps, per class: %s' % ', '.join(
        '%s %d/%d' % (name, sum(1 for n in members if table[n]['run'] >= 3), len(members)) for name, members in by_class.items()), flush=True)
    print('cells with at least one validated oscillating step: %d of %d' % (sum(1 for t in table.values() if t['run'] >= 1), len(table)), flush=True)


def summary(a):
    for path in sorted(a.out_dir.glob('titration-s*.json')):
        table = json.loads(path.read_text())
        print('== %s' % path.name)
        for name, t in table.items():
            sw = [s for s, f in zip(t['swing_mV'], t['validated_steps']) if f]
            hz = [h for h, f in zip(t['hz'], t['validated_steps']) if f]
            print('  %-5s run %d steps oscillating %d  swing %s mV  %s Hz  mean|z| %.2f' % (
                name, t['run'], sum(t['validated_steps']), '%.0f' % np.mean(sw) if sw else '-', '%.2f' % np.median(hz) if hz else '-', float(np.mean(np.abs(t['z'])))))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--run-dir', type=Path, required=True)
    p.add_argument('--out-dir', type=Path, required=True)
    p.add_argument('--hours', type=float, default=2.)
    p.add_argument('--shard', type=int, default=0)
    p.add_argument('--seed', type=int, default=222)
    p.add_argument('--start-factor', type=float, default=0., help='uniform start factor (default x30)')
    p.add_argument('--max-gen', type=int, default=None, help='stop the search after this many generations (smoke test); the final validation still runs')
    p.add_argument('--summary', action='store_true')
    a = p.parse_args()
    a.out_dir.mkdir(parents=True, exist_ok=True)
    if a.summary:
        summary(a)
        return 0
    evolve(a)
    return 0


if __name__ == '__main__':
    sys.exit(main())
