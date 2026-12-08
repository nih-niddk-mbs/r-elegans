"""E216: operating point of the cord cells (AVB, DB, VB, DA, VA, AS, DD, VD and the command and head classes) in the intact parent and in the head-silenced preparation of E215.

Read-only measurement, nothing fitted. For a handful of conditions (the parent intact, the head circuit silenced as in E215, and silenced with stronger AVB/interneuron input to B cells and more B excitability) the parent is run for 50 s from the saved gait state and,
over 30-50 s, the per-class mean voltage, release at the mean voltage and at the voltage maximum, and the voltage swing of every cell class are printed, together with the named cells AVBL, AVBR, DB01, VB01, DA01, VA01, AS01. It answers what E215 could not: whether the B cells rest
hyperpolarized, near their release threshold, or depolarized; whether AVB is active when the head is silenced; whether any cord cell has any voltage swing. Release = sigmoid((V - threshold)/slope) with the model's per-cell threshold and slope.
"""
import argparse
import json
import re
from pathlib import Path
import sys

import numpy as np

from scripts import benchmark_gpu_rollout as bg
from scripts import cord_evolve as ce
from scripts import gradient_fit as gf

CLASSES = (('AVB', r'^AVB[LR]$'), ('AVA/AVD/AVE', r'^(AVA|AVD|AVE)[LR]$'), ('PVC', r'^PVC[LR]$'), ('RIM/RIB', r'^(RIM|RIB)[LR]$'), ('DB', r'^DB\d+$'), ('VB', r'^VB\d+$'),
           ('DA', r'^DA\d+$'), ('VA', r'^VA\d+$'), ('AS', r'^AS\d+$'), ('DD', r'^DD\d+$'), ('VD', r'^VD\d+$'), ('RMD', r'^RMD'), ('SMD', r'^SMD'))
NAMED = ('AVBL', 'AVBR', 'DB01', 'VB01', 'DA01', 'VA01', 'AS01')
CONDITIONS = (('intact parent', False, {}),
              ('head silenced', True, {}),
              ('silenced, B<-I x16', True, dict(blk_BI=16.)),
              ('silenced, B<-I x64, B excitability x4', True, dict(blk_BI=64., exc_B=4.)),
              ('silenced, B<-I x64, B excitability x4, bend gain x100', True, dict(blk_BI=64., exc_B=4., prop_B=100.)),
              ('silenced, B-interneuron gap junctions x16', True, dict(gap_BI=16.)),
              ('silenced, B-interneuron gap junctions x16, B excitability x4', True, dict(gap_BI=16., exc_B=4.)))
WINDOW = (30., 50.)


def class_members(ids):
    """{class name: indices of the cells whose id matches}."""
    return {name: np.array([i for i, n in enumerate(ids) if re.match(pattern, n)], int) for name, pattern in CLASSES}


def release(v, threshold, slope):
    return 1./(1. + np.exp(-(np.asarray(v, float) - threshold)/slope))


def class_row(members, vmean, vmin, vmax, threshold, slope):
    """Summary of one class from per-cell window statistics (arrays over cells): mean voltage (min/median/max over cells), release at the mean voltage, release at the maximum, voltage swing."""
    if len(members) == 0:
        return None
    m = np.asarray(vmean)[members]
    t, s = np.asarray(threshold)[members], np.asarray(slope)[members]
    swing = np.asarray(vmax)[members] - np.asarray(vmin)[members]
    return dict(n=int(len(members)), v_min=float(m.min()), v_median=float(np.median(m)), v_max=float(m.max()), threshold_median=float(np.median(t)), release_at_mean=float(np.median(release(m, t, s))),
                release_at_max=float(np.median(release(np.asarray(vmax)[members], t, s))), swing_max=float(swing.max()), swing_median=float(np.median(swing)))


def gap_report(env, layout, ids, limit=14):
    """Counts of electrical pairs by kind and the raw parameter of the AVB-to-B pairs (the model's own value, before the network's transform)."""
    gi = np.nonzero(np.triu(np.asarray(env['masks']['gap']), 1))
    kinds = layout.gap_kind
    print('gap junction pairs: %d in total, B-B %d, B-interneuron %d' % (len(kinds), int((kinds == 1).sum()), int((kinds == 2).sum())), flush=True)
    raw = np.asarray(env['params0'].raw_gap)
    avb = [k for k, (p, q) in enumerate(zip(*gi)) if kinds[k] == 2 and ('AVB' in ids[p] or 'AVB' in ids[q])]
    print('AVB-B gap pairs: %d; raw parameter of the first %d: %s' % (len(avb), min(limit, len(avb)), ', '.join('%s~%s %.3g' % (ids[gi[0][k]], ids[gi[1][k]], raw[gi[0][k], gi[1][k]]) for k in avb[:limit])), flush=True)
    others = [k for k, (p, q) in enumerate(zip(*gi)) if kinds[k] == 1][:6]
    print('first B-B pairs: %s' % ', '.join('%s~%s %.3g' % (ids[gi[0][k]], ids[gi[1][k]], raw[gi[0][k], gi[1][k]]) for k in others), flush=True)


def mean_chunk(step):
    """Batched chunk returning per-cell voltage mean, minimum and maximum over the chunk and the joint peak-to-peak."""
    import jax

    def chunk(state, params, gains):
        def body(s, _):
            s, o = step(s, params, gains)
            return s, (o[2], o[1])
        s, (v, q) = jax.lax.scan(body, state, None, length=gf.CHUNK)
        return s, (v.mean(axis=0), v.min(axis=0), v.max(axis=0), q.max(axis=0) - q.min(axis=0))
    return jax.jit(jax.vmap(chunk))


def run_conditions(env, layout, conditions, silence):
    import jax.numpy as jnp
    run, _ = ce.make_run(env, layout, silence)
    chunk = mean_chunk(run.liquid_step)
    values = [dict(ce.neutral(), **over) for _, _, over in conditions]
    n = len(values)
    params = bg.stack_trees([env['apply'](env['params0'], layout.vector(v), env['jspec']) for v in values])
    gains = np.tile(np.asarray(env['gains'], float), (n, 1))
    gains[:, 1] *= [v['prop_B'] for v in values]
    state = bg.broadcast_tree(run.start_state(), n)
    parts = []
    for _ in range(int(round(WINDOW[1]/(gf.CHUNK*gf.DT)))):
        state, o = chunk(state, params, jnp.asarray(gains))
        parts.append([np.asarray(x) for x in o])
    a, b = int(round(WINDOW[0]/(gf.CHUNK*gf.DT))), len(parts)
    vmean = np.stack([p[0] for p in parts[a:b]], axis=1).mean(axis=1)
    vmin = np.stack([p[1] for p in parts[a:b]], axis=1).min(axis=1)
    vmax = np.stack([p[2] for p in parts[a:b]], axis=1).max(axis=1)
    ptp = np.stack([p[3] for p in parts[a:b]], axis=1).max(axis=1).max(axis=1)
    return vmean, vmin, vmax, ptp


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--run-dir', type=Path, required=True)
    p.add_argument('--out-dir', type=Path, required=True)
    a = p.parse_args()
    a.out_dir.mkdir(parents=True, exist_ok=True)
    env = bg.setup(a.run_dir)
    layout = ce.CordLayout(env['masks'])
    ids = list(env['masks']['ids'])
    members = class_members(ids)
    fixed = env['run_ctx']['fixed']
    threshold, slope = np.asarray(fixed.release_threshold_mV), np.asarray(fixed.release_slope_mV)
    results = []
    gap_report(env, layout, ids)
    for silence in (False, True):
        conds = [c for c in CONDITIONS if c[1] == silence]
        vmean, vmin, vmax, ptp = run_conditions(env, layout, conds, silence)
        for k, (label, _, over) in enumerate(conds):
            print('== %s (joint peak-to-peak %.4f rad)' % (label, ptp[k]), flush=True)
            rows = {}
            for name, idx in members.items():
                r = class_row(idx, vmean[k], vmin[k], vmax[k], threshold, slope)
                if r is None:
                    continue
                rows[name] = r
                print('   %-12s n %2d  mean V %7.1f / %7.1f / %7.1f mV (min/median/max)  threshold %6.1f  release at mean %.3f at max %.3f  swing median %.2f max %.2f mV' % (
                    name, r['n'], r['v_min'], r['v_median'], r['v_max'], r['threshold_median'], r['release_at_mean'], r['release_at_max'], r['swing_median'], r['swing_max']), flush=True)
            named = {n: dict(v_mean=float(vmean[k][ids.index(n)]), swing=float(vmax[k][ids.index(n)] - vmin[k][ids.index(n)]), threshold=float(threshold[ids.index(n)]), slope=float(slope[ids.index(n)]))
                     for n in NAMED if n in ids}
            print('   named: ' + ', '.join('%s %.1f mV (thr %.1f, swing %.2f)' % (n, d['v_mean'], d['threshold'], d['swing']) for n, d in named.items()), flush=True)
            results.append(dict(condition=label, silenced=silence, overrides=over, joint_ptp_rad=float(ptp[k]), classes=rows, named=named))
    (a.out_dir/'operating-point.json').write_text(json.dumps(results))
    return 0


if __name__ == '__main__':
    sys.exit(main())
