"""E234: do the titrated cord cells oscillate under the drive of AVB? (user, 2026-12-09: the problem is the neurons)

E222 titrated the cord cells to oscillate in isolation under an imposed excitatory conductance; in the network (E223-E232) they did not keep that rhythm. This read-only assay (nothing is fitted) drives the cells the way the real ones are driven, from AVB:
every chemical edge and gap junction is switched off except those between the AVB cells (AVBL, AVBR) and the cord cells (AVB -> cord chemical edges; AVB-cord gap junctions, both directions), which are kept with a strength multiplier (1, 4, 16; the E228 winners used 2-9 for the B-interneuron gap junctions);
the cord cells carry their E222 titration (best validated run of at least 3 steps per cell, 39 cells); an imposed excitatory conductance on the AVB cells only steps through 0, 0.05, 0.1, 0.2, 0.5, 1, 2, 5 nS (12 s per step, the last 6 s measured). There is no cord-cord coupling, no head, no body feedback in the cells' inputs.
A fourth condition runs the untitrated cord (parent densities) at multiplier 4 as a control. Per condition, step and class (DA, VA, DB, VB, AS): the cells that receive AVB (a kept chemical edge or gap junction), how many oscillate (swing at least 10 mV and autocorrelation at least 0.5, the E222 criterion), their median frequency
and mean swing, and the voltage of the AVB cells (mean and swing). Question: does the E222 titration transfer to the AVB drive, and at what frequencies?
"""
import argparse
import json
from pathlib import Path
import sys

import numpy as np

from scripts import cord_coupled as cc
from scripts import cord_operating_point as op
from scripts import cord_titrate as ct
from scripts import gradient_fit as gf
from scripts import isolated_cells as ic
from scripts import jazz_map as jm

LEVELS = (0., .05, .1, .2, .5, 1., 2., 5.)
STEP_S = 12.
MEASURE_S = 6.
SCALES = (1., 4., 16.)


def avb_vector(masks, cords, avb, titration, scale, titrate=1.):
    """Isolation vector with the channel titration and with the AVB -> cord chemical edges and the AVB-cord gap junctions restored at strength `scale`."""
    v = ic.isolation_vector(masks)
    n_dens = int(np.asarray(masks['channels']).sum())
    v[:n_dens] += titrate*np.asarray(titration, float)
    post, pre = np.nonzero(masks['chemical'])
    n_chem = len(post)
    v[n_dens:n_dens + n_chem][np.isin(post, cords) & np.isin(pre, avb)] = np.log(scale)
    p, q = np.nonzero(np.triu(np.asarray(masks['gap']), 1))
    pair = (np.isin(p, cords) & np.isin(q, avb)) | (np.isin(p, avb) & np.isin(q, cords))
    v[n_dens + n_chem:][pair] = np.log(scale)
    return v


def receivers(masks, cords, avb):
    """Boolean per cord cell: it has a chemical edge from, or a gap junction with, an AVB cell."""
    post, pre = np.nonzero(masks['chemical'])
    p, q = np.nonzero(np.triu(np.asarray(masks['gap']), 1))
    hit = set(post[np.isin(pre, avb) & np.isin(post, cords)]) | set(p[np.isin(q, avb) & np.isin(p, cords)]) | set(q[np.isin(p, avb) & np.isin(q, cords)])
    return np.array([int(c) in hit for c in cords])


def main():
    from scripts import cord_evolve as ce
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--run-dir', type=Path, required=True)
    p.add_argument('--titration-dir', type=Path, required=True)
    p.add_argument('--out-dir', type=Path, required=True)
    a = p.parse_args()
    a.out_dir.mkdir(parents=True, exist_ok=True)
    env, ids, cords, index, reversal, (bc, sb, be) = ct.setup(a)
    members = op.class_members(ids)
    avb = np.asarray(members['AVB'], int)
    tables = [json.loads(path.read_text()) for path in sorted(a.titration_dir.glob('titration-s*.json'))]
    used = {n: v for n, v in cc.select_best(tables).items() if v[1] >= 3}
    layout = cc.TitratedLayout(env['masks'], used)
    rcv = receivers(env['masks'], cords, avb)
    classes = {name: np.array([k for k, c in enumerate(cords) if int(c) in set(int(i) for i in members[name])]) for name in ct.TITRATE_CLASSES}
    print('AVB cells %s; cord cells receiving AVB (chemical edge or gap junction): %s' % ([ids[int(i)] for i in avb], ', '.join('%s %d/%d' % (n, int(rcv[k].sum()), len(k)) for n, k in classes.items())), flush=True)
    conds = [('titrated, AVB x%g' % s, s, 1.) for s in SCALES] + [('untitrated, AVB x4', 4., 0.)]
    vecs = [avb_vector(env['masks'], cords, avb, layout.titration, s, t) for _, s, t in conds]
    rows = ic.staircase(LEVELS, STEP_S)
    mask = np.zeros(len(ids))
    mask[avb] = 1.
    run = sb.make_run(dict(env['run_ctx'], world=bc.bath_schedule(be.GaitFull())), .002, .1, 0., False, diagnostic_membrane=jm.make_probe(rows, mask, reversal))
    watched = np.concatenate([cords, avb])
    series = ct.rollout(env, run, ct.series_chunk(run.liquid_step, watched), vecs, rows)          # [conditions, samples, cells]
    res = ct.measure(series[:, :, :len(cords)], rows, MEASURE_S)                                    # [conditions, cells, steps, 3]
    out = []
    for i, (name, _, _) in enumerate(conds):
        print('== %s' % name)
        for s, row in enumerate(rows):
            lo, hi = int(round((row[4] - MEASURE_S)*ct.SAMPLE_HZ)), int(round(row[4]*ct.SAMPLE_HZ))
            vavb = series[i, lo:hi][:, len(cords):]
            cells = []
            for cls, k in classes.items():
                osc = [j for j in k if rcv[j] and ct.oscillates(res[i, j, s, 0], res[i, j, s, 1])]
                n_rcv = int(rcv[k].sum())
                cells.append('%s %d/%d%s' % (cls, len(osc), n_rcv, '' if not osc else ' %.2fHz %.0fmV' % (np.median([res[i, j, s, 2] for j in osc]), np.mean([res[i, j, s, 0] for j in osc]))))
            print('   %-9s AVB %.0f mV (swing %.0f): %s' % (row[0], float(vavb.mean()), float(np.mean(vavb.max(axis=0) - vavb.min(axis=0))), '; '.join(cells)), flush=True)
            out.append(dict(condition=name, level=row[2], avb_mean=float(vavb.mean()), cells={ids[int(cords[j])]: [float(x) for x in res[i, j, s]] for j in range(len(cords))}))
    (a.out_dir/'avb-drive-assay.json').write_text(json.dumps(out))
    return 0


if __name__ == '__main__':
    sys.exit(main())
