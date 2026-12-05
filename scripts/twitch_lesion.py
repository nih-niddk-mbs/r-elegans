"""E185: which cell is necessary for the NaCl-evoked transient at rest? Lesion screen of every cell (outputs scaled down), NaCl pulse 58-60 s on the resting worm, 8 s runs from the saved rest state.

E184 (cue_cascade): the NaCl cue at rest drives ASEL (0.01 s), OLLR (0.06 s), ASGL, RIAR (0.08 s), AIYL (hyperpolarised) and then SMDDR/SMDDL/SMDVL/SMDVR (0.15-0.17 s); the body moves by 3.9e-2 rad.
Each lesion scales all chemical edges leaving one cell and all gap junctions of that cell by --scale (default 0.01, a 100-fold reduction; the cell's own voltage and its inputs are untouched). The twitch amplitude is the largest joint
range in the 3.5 s after the cue onset; the baseline range (57.5-58.0 s, before the cue) shows whether a lesion itself moves the resting body. The base network (E146 best), the rest state of the E154 snapshots (57.4 s), no peptide proxy.
A lesion that removes the twitch shows that the cell's outputs are necessary for it in this model; it does not show sufficiency, nor what the lesion would do to the stop, the start or the gait. Forward runs; nothing is fitted.
"""
import argparse
import json
import math
from pathlib import Path
import sys

import numpy as np

CUE_ON, CUE_OFF, T0 = 58., 60., 57.4


def cell_lesion_vector(chem_idx, gap_idx, sizes, cell, delta):
    """Joint-fit offset vector scaling the chemical edges leaving `cell` and its gap junctions by exp(delta); chem_idx = nonzero(chemical mask) as (post, pre), gap_idx = nonzero(triu(gap mask, 1))."""
    n_channels, n_chem, n_gap = sizes
    chem = np.where(np.asarray(chem_idx[1]) == cell, delta, 0.)
    gap = np.where((np.asarray(gap_idx[0]) == cell) | (np.asarray(gap_idx[1]) == cell), delta, 0.)
    return np.concatenate([np.zeros(n_channels), chem, gap])


def twitch_rows(names, t, angles, volt, ids, cue_on=CUE_ON, baseline=(57.5, 58.0), response_s=3.5, watch=('SMDDR', 'RIAR')):
    """Per candidate: twitch amplitude, baseline range, and the largest voltage change of the watched cells in the response window."""
    w = (t >= cue_on - 1e-9) & (t < cue_on + response_s - 1e-9)
    b = (t >= baseline[0] - 1e-9) & (t < baseline[1] - 1e-9)
    rows = []
    for i, name in enumerate(names):
        base = volt[i][b].mean(axis=0)
        dv = {c: float(np.abs(volt[i][w][:, ids.index(c)] - base[ids.index(c)]).max()) for c in watch}
        rows.append(dict(cell=name, twitch=float(np.ptp(angles[i][w], axis=0).max()), baseline=float(np.ptp(angles[i][b], axis=0).max()), dv=dv))
    return rows


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--run-dir', type=Path, required=True)
    p.add_argument('--snapshots', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--scale', type=float, default=.01)
    p.add_argument('--batch', type=int, default=64)
    p.add_argument('--seconds', type=float, default=8.)
    p.add_argument('--cells', default='', help='comma-separated cells to lesion (default: all)')
    p.add_argument('--base', default='', help='comma-separated cells lesioned in every run (second-order screen)')
    p.add_argument('--watch', default='SMDDR,SMDVL,RMDDL,RIAR', help='cells whose largest voltage change is reported')
    p.add_argument('--top', type=int, default=40)
    a = p.parse_args()
    import jax.numpy as jnp
    from r_elegans.body.embodied_sensory import ChemicalBathSchedule, validate_chemical_world
    from scripts import behavior_scoreboard as sb
    from scripts import benchmark_gpu_rollout as bg
    from scripts import gradient_fit as gf
    env = bg.setup(a.run_dir)
    ids = list(env['masks']['ids'])
    masks = env['masks']
    chem_idx = np.nonzero(masks['chemical'])
    gap_idx = np.nonzero(np.triu(np.asarray(masks['gap']), 1))
    sizes = (int(np.asarray(masks['channels']).sum()), chem_idx[0].size, gap_idx[0].size)
    cells = a.cells.split(',') if a.cells else ids
    base = [c for c in a.base.split(',') if c]
    watch = tuple(a.watch.split(','))
    base_vec = sum((cell_lesion_vector(chem_idx, gap_idx, sizes, ids.index(c), math.log(a.scale)) for c in base), np.zeros(sum(sizes)))
    names = ['control' if not base else 'base:' + '+'.join(base)] + [c for c in cells if c not in base]
    vecs = [base_vec] + [base_vec + cell_lesion_vector(chem_idx, gap_idx, sizes, ids.index(c), math.log(a.scale)) for c in cells if c not in base]
    times = [0., CUE_ON, CUE_OFF, 90.]
    world = ChemicalBathSchedule(jnp.asarray(times), jnp.asarray([[0., 0., 50000.], [0., 0., 60000.], [0., 0., 50000.], [0., 0., 50000.]]))
    validate_chemical_world(world)
    run = sb.make_run(dict(env['run_ctx'], world=world), .002, .1, 0., False)
    chunk = bg.batched_chunk(run.liquid_step, record=(1, 2))
    state0, _ = gf.load_states(a.snapshots, run.start_state(), names=('n57',))
    gains = jnp.asarray(env['gains'])
    rows = []
    for s in range(0, len(names), a.batch):
        idx = list(range(s, min(s + a.batch, len(names))))
        pad = idx + [idx[-1]]*(a.batch - len(idx))
        params = bg.stack_trees([env['apply'](env['params0'], vecs[i], env['jspec']) for i in pad])
        state = bg.broadcast_tree(state0['n57'], len(pad))
        g = jnp.broadcast_to(gains, (len(pad), 3))
        angles, volts = [], []
        for _ in range(int(round(a.seconds/(gf.CHUNK*gf.DT)))):
            state, (q, v) = chunk(state, params, g)
            angles.append(np.asarray(q))
            volts.append(np.asarray(v))
        angles, volts = np.concatenate(angles, axis=1), np.concatenate(volts, axis=1)
        t = T0 + (np.arange(angles.shape[1]) + 1)*gf.DT
        rows.extend(twitch_rows([names[i] for i in idx], t, angles[:len(idx)], volts[:len(idx)], ids, watch=watch))
        print('batch %d-%d done' % (s, s + len(idx)), flush=True)
    a.out.write_text(json.dumps(rows, indent=1))
    ctrl = rows[0]
    print('%s: twitch %.2e rad, baseline %.1e rad, max dV %s' % (ctrl['cell'], ctrl['twitch'], ctrl['baseline'], ', '.join('%s %.1f mV' % (w_, ctrl['dv'][w_]) for w_ in watch)))
    print('lesion (outputs x %g) | twitch (rad) | fraction of the first row | baseline range | max dV %s (mV)' % (a.scale, ' / '.join(watch)))
    for r in sorted(rows[1:], key=lambda r: r['twitch'])[:a.top]:
        print('  %-7s %.2e  %5.2f  %.1e  %s' % (r['cell'], r['twitch'], r['twitch']/ctrl['twitch'], r['baseline'], ' / '.join('%5.1f' % r['dv'][w_] for w_ in watch)))
    print('number of lesions with twitch below 50%% of the first row: %d of %d' % (sum(1 for r in rows[1:] if r['twitch'] < .5*ctrl['twitch']), len(rows) - 1))
    return 0


if __name__ == '__main__':
    sys.exit(main())
