"""E219: isolated-cell excitability of the cord and head cells: can any cell oscillate on its own, and which channel changes would make it?

Every chemical edge and gap junction of the parent is switched off (log offset -30), so all 302 neurons are isolated; the gait state is the start. A staircase of imposed excitatory conductance (reversal at the model's excitatory reversal
potential) is applied to all cells at once, 0 to 1 nS in 10 s steps (the last 5 s of every step are measured); a cell oscillates in a step if its voltage range exceeds 1 mV. The batch holds the unmodified channel complement and, for every channel type present in the model,
the density of that channel in all cells scaled by x4 and by x1/4. Reported: for the unmodified cells the number of oscillating cells per class and the largest swing at every step (RMDR/RMDL are the positive control: they oscillate in the network);
for each scaled channel the classes and drive levels at which cells oscillate. Read-only; nothing is fitted. The drive is a probe of the single-cell response, not a model of AVB.
"""
import argparse
import json
from pathlib import Path
import sys

import numpy as np

from scripts import benchmark_gpu_rollout as bg
from scripts import cord_operating_point as op
from scripts import gradient_fit as gf
from scripts import jazz_map as jm

LEVELS = (0., .002, .005, .01, .02, .05, .1, .2, .5, 1.)
STEP_S = 10.
MEASURE_S = 5.
SWING_MV = 1.
SCALES = (4., .25)
FACTORS = (3., 10., 30., 100., 300.)
CORD_CLASSES = ('DB', 'VB', 'DA', 'VA', 'AS', 'DD', 'VD')
OFF = -30.


def staircase(levels=LEVELS, step_s=STEP_S):
    """[(label, phase, drive_nS, start_s, end_s)] for `jazz_map.drive_at`: one step per level."""
    return [('%.3f nS' % g, 'step', g, k*step_s, (k + 1)*step_s) for k, g in enumerate(levels)]


def isolation_vector(masks, scales=None):
    """Joint-fit offset vector with every chemical edge and gap junction switched off and the density of channel type c scaled by scales[c] in every cell."""
    ci = np.nonzero(masks['channels'])
    n_chem = int(np.asarray(masks['chemical']).sum())
    n_gap = int(np.triu(np.asarray(masks['gap']), 1).sum())
    dens = np.zeros(len(ci[0]))
    for c, s in (scales or {}).items():
        dens[ci[1] == c] = np.log(s)
    return np.concatenate([dens, np.full(n_chem, OFF), np.full(n_gap, OFF)])


def class_scale_vector(masks, cells, factor):
    """Isolation vector in which every free channel entry of the listed cells is scaled by `factor` (the leak is not a free entry)."""
    ci = np.nonzero(masks['channels'])
    v = isolation_vector(masks)
    v[:len(ci[0])][np.isin(ci[0], np.asarray(cells, int))] = np.log(factor)
    return v


def oscillating(vmin, vmax, threshold=SWING_MV):
    """Boolean per cell: voltage range above the threshold; vmin, vmax are [cells]."""
    return (np.asarray(vmax) - np.asarray(vmin)) > threshold


def step_windows(rows, measure_s=MEASURE_S):
    """Chunk index range [a, b) of the last `measure_s` seconds of every step."""
    return [jm.chunk_window(r[3], r[4], measure_s) for r in rows]


def main():
    import jax.numpy as jnp
    from r_elegans import behavior_control as bc
    from scripts import behavior_scoreboard as sb
    from scripts import breadth_evolve as be
    from scripts import gait_sensitivity as gs
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--run-dir', type=Path, required=True)
    p.add_argument('--out-dir', type=Path, required=True)
    p.add_argument('--class-scale', action='store_true', help='instead of single channels, scale all free channels of the cord classes (DB, VB, DA, VA, AS, DD, VD) together by 3 ... 300')
    a = p.parse_args()
    a.out_dir.mkdir(parents=True, exist_ok=True)
    env = bg.setup(a.run_dir)
    masks = env['masks']
    ids = list(masks['ids'])
    members = op.class_members(ids)
    ci = np.nonzero(masks['channels'])
    channels = sorted(set(int(c) for c in ci[1]))
    names = {c: gs.CHANNEL_NAMES[c] for c in channels}
    cord = np.concatenate([members[k] for k in CORD_CLASSES if len(members[k])])
    if a.class_scale:
        cands = [('unmodified', None, None)] + [('cord x%g' % f, 'cls', f) for f in FACTORS]
    else:
        cands = [('unmodified', None, None)] + [(names[c], c, s) for c in channels for s in SCALES]
    rows = staircase()
    reversal = float(env['run_ctx']['sc'].excitatory_reversal_mV)
    run = sb.make_run(dict(env['run_ctx'], world=bc.bath_schedule(be.GaitFull())), .002, .1, 0., False, diagnostic_membrane=jm.make_probe(rows, np.ones(len(ids)), reversal))
    chunk = op.mean_chunk(run.liquid_step)
    n = len(cands)
    params = bg.stack_trees([env['apply'](env['params0'], class_scale_vector(masks, cord, s) if c == 'cls' else isolation_vector(masks, None if c is None else {c: s}), env['jspec']) for _, c, s in cands])
    gains = jnp.broadcast_to(jnp.asarray(env['gains']), (n, 3))
    state = bg.broadcast_tree(run.start_state(), n)
    parts = []
    for _ in range(int(round(rows[-1][4]/(gf.CHUNK*gf.DT)))):
        state, o = chunk(state, params, gains)
        parts.append([np.asarray(x) for x in o])
    vmean = np.stack([p_[0] for p_ in parts], axis=1)
    vmin = np.stack([p_[1] for p_ in parts], axis=1)
    vmax = np.stack([p_[2] for p_ in parts], axis=1)
    windows = step_windows(rows)
    result = dict(reversal_mV=reversal, levels=LEVELS, candidates=[])
    print('isolated cells (all synapses off); %d candidates; drive steps %s nS' % (n, LEVELS), flush=True)
    for k, (label, c, s) in enumerate(cands):
        per_step = []
        for (lab, _, g, _, _), (wa, wb) in zip(rows, windows):
            lo, hi = vmin[k][wa:wb].min(axis=0), vmax[k][wa:wb].max(axis=0)
            osc = oscillating(lo, hi)
            per_class = {name: dict(n=int(len(idx)), n_osc=int(osc[idx].sum()), max_swing=float((hi - lo)[idx].max()), v_median=float(np.median(vmean[k][wa:wb].mean(axis=0)[idx])))
                         for name, idx in members.items() if len(idx)}
            per_step.append(dict(drive_nS=g, classes=per_class, n_osc_total=int(osc.sum())))
        result['candidates'].append(dict(label=label, channel=names.get(c), scale=s, steps=per_step))
    if a.class_scale:
        for cand in result['candidates'][1:]:
            print('== %s: oscillating cells per cord class (largest swing mV) by drive step' % cand['label'], flush=True)
            for st in cand['steps']:
                hits = ['%s %d/%d (%.1f)' % (name, d['n_osc'], d['n'], d['max_swing']) for name, d in st['classes'].items() if name in CORD_CLASSES and d['n_osc']]
                print('   %.3f nS: %s' % (st['drive_nS'], '; '.join(hits) if hits else '-'), flush=True)
        (a.out_dir/'isolated-cells-class.json').write_text(json.dumps(result))
        return 0
    base = result['candidates'][0]
    print('== unmodified cells: oscillating cells per class (largest swing, mV) at each drive step', flush=True)
    for st in base['steps']:
        print('   %.3f nS: ' % st['drive_nS'] + '; '.join('%s %d/%d (%.2f)' % (name, d['n_osc'], d['n'], d['max_swing']) for name, d in st['classes'].items() if d['n_osc'] or name in ('RMD', 'DB', 'VB', 'DA', 'VA')), flush=True)
    print('== scaled channels: classes with oscillating cells (drive nS: cells oscillating/class size)', flush=True)
    for cand in result['candidates'][1:]:
        hits = []
        for st in cand['steps']:
            for name, d in st['classes'].items():
                if d['n_osc'] and name in ('DB', 'VB', 'DA', 'VA', 'AS', 'AVB'):
                    hits.append('%s@%.3f %d/%d' % (name, st['drive_nS'], d['n_osc'], d['n']))
        print('   %-10s x%-5g %s' % (cand['channel'], cand['scale'], ', '.join(hits) if hits else 'no cord-cell oscillation'), flush=True)
    (a.out_dir/'isolated-cells.json').write_text(json.dumps(result))
    return 0


if __name__ == '__main__':
    sys.exit(main())
