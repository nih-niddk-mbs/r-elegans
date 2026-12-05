"""E184: which cells carry the NaCl-evoked transient at rest, and in what order? Per-cell voltage response to one cue of a protocol case (default: the NaCl cue at 52-54 s of the redundant case).

E182: the second NaCl cue of the redundant protocol, given to the resting worm, moves the body by a transient of running-gait size (3.9e-2 rad in the second 52-53 s) in the unmodified network and in the E181
candidates, while the RMDR gate hardly changes. This records all neuron voltages and lists, for the unmodified network and optional E181 candidates, the cells with the largest voltage change in the 3.5 s after the cue
relative to the 1.8 s before it, the cells ordered by onset time of the response, and a fixed list of interneurons and motor neurons. Forward runs of existing parameter sets; nothing is fitted.
"""
import argparse
import json
from pathlib import Path
import sys

import numpy as np

WATCH = ('ASEL', 'ASER', 'RIAL', 'RIAR', 'AIBL', 'AIBR', 'AIYL', 'AIYR', 'AIZL', 'AIZR', 'RIML', 'RIMR', 'RIBL', 'RIBR', 'SMDDL', 'SMDDR', 'SMDVL', 'SMDVR',
         'RMDDL', 'RMDDR', 'RMDVL', 'RMDVR', 'RMDL', 'RMDR', 'RMEL', 'RMER', 'RMED', 'RMEV', 'SMBDL', 'SMBDR', 'SMBVL', 'SMBVR', 'AVBL', 'AVBR', 'PVCL', 'PVCR', 'DB01', 'VB01', 'DA01', 'VA01')


def cascade(t, volt, names, t_cue, baseline_s=1.8, response_s=3.5, threshold_mV=1.):
    """Per cell (name, largest |dV| in the response window, signed dV at that point, onset time after the cue or None); volt [steps, cells]."""
    base = volt[(t >= t_cue - baseline_s - 1e-9) & (t < t_cue - .2 - 1e-9)].mean(axis=0)
    w = (t >= t_cue - 1e-9) & (t < t_cue + response_s - 1e-9)
    dv = volt[w] - base
    tw = t[w]
    rows = []
    for j, name in enumerate(names):
        k = int(np.argmax(np.abs(dv[:, j])))
        over = np.nonzero(np.abs(dv[:, j]) >= threshold_mV)[0]
        rows.append((name, float(abs(dv[k, j])), float(dv[k, j]), float(tw[over[0]] - t_cue) if len(over) else None))
    return rows


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--run-dir', type=Path, required=True)
    p.add_argument('--scan-dir', type=Path, help='E181 output directory with stage2-candidates.json (needed with --ids)')
    p.add_argument('--ids', default='', help='comma-separated E181 candidate ids; the unmodified network is always included')
    p.add_argument('--case', default='redundant')
    p.add_argument('--cue', type=float, default=52.)
    p.add_argument('--seconds', type=float, default=58.)
    p.add_argument('--threshold', type=float, default=1.)
    p.add_argument('--top', type=int, default=25)
    a = p.parse_args()
    import jax.numpy as jnp
    from r_elegans import behavior_control as bc
    from r_elegans.brain import peptide_bank as pb
    from scripts import behavior_scoreboard as sb
    from scripts import benchmark_gpu_rollout as bg
    from scripts import gait_route as gr
    from scripts import gradient_fit as gf
    from scripts import peptide_scan as ps
    env = bg.setup(a.run_dir)
    ids = list(env['masks']['ids'])
    fixed = env['run_ctx']['fixed']
    bank = pb.build_bank(ids, np.asarray(fixed.release_threshold_mV), np.asarray(fixed.release_slope_mV), ps.GROUPS)
    offsets = [np.asarray(gr.edge_offsets(env['masks'], [(ids.index(post), ids.index(pre))], 1.)) for post, pre in (('RMDR', 'RIAR'), ('RIAR', 'ASEL'))]
    runner = ps.Runner(env, bank, offsets)
    names = ['control']
    vals = [ps.reference_values()[0]]
    if a.ids:
        cands = {c['id']: c for c in json.loads((a.scan_dir/'stage2-candidates.json').read_text())}
        for i in a.ids.split(','):
            names.append(i)
            vals.append(cands[i]['values'])
    protocol = bc.case_protocol(a.case)
    run = sb.make_run(dict(env['run_ctx'], world=bc.bath_schedule(protocol)), .002, .1, 0., False, peptide=bank)
    chunk = bg.batched_chunk(run.liquid_step, record=(1, 2))
    g, tau = ps.candidate_arrays(vals, bank.entry_group)
    state = pb.with_candidates(bg.broadcast_tree(run.start_state(), len(vals)), g, tau)
    params = bg.stack_trees(runner.params(vals))
    gains = jnp.broadcast_to(jnp.asarray(env['gains']), (len(vals), 3))
    angles, volts = [], []
    for _ in range(int(round(a.seconds/(gf.CHUNK*gf.DT)))):
        state, (q, v) = chunk(state, params, gains)
        angles.append(np.asarray(q))
        volts.append(np.asarray(v))
    volt = np.concatenate(volts, axis=1)
    angles = np.concatenate(angles, axis=1)
    t = (np.arange(volt.shape[1]) + 1)*gf.DT
    print('case %s, cue at %.1f s; response = largest voltage change within 3.5 s after the cue relative to the 1.8 s before it; onset = first time |dV| >= %.1f mV' % (a.case, a.cue, a.threshold))
    for n, name in enumerate(names):
        rows = cascade(t, volt[n], ids, a.cue, threshold_mV=a.threshold)
        w = (t >= a.cue) & (t < a.cue + 3.5)
        print('== %s: largest joint range in the 3.5 s after the cue %.2e rad; cells with |dV| >= %.1f mV: %d' % (name, float(np.ptp(angles[n][w], axis=0).max()), a.threshold, sum(1 for r in rows if r[1] >= a.threshold)))
        print('   largest responses (cell, max |dV| mV, signed dV, onset s):')
        for r in sorted(rows, key=lambda r: -r[1])[:a.top]:
            print('     %-7s %7.1f %+7.1f  %s' % (r[0], r[1], r[2], '-' if r[3] is None else '%.2f' % r[3]))
        early = sorted([r for r in rows if r[3] is not None], key=lambda r: (r[3], -r[1]))[:a.top]
        print('   earliest onsets:  ' + ' '.join('%s@%.2f' % (r[0], r[3]) for r in early))
        by_name = {r[0]: r for r in rows}
        print('   watch list (max |dV| / onset):  ' + ' '.join('%s %.1f/%s' % (w_, by_name[w_][1], '-' if by_name[w_][3] is None else '%.2f' % by_name[w_][3]) for w_ in WATCH if w_ in by_name))
    return 0


if __name__ == '__main__':
    sys.exit(main())
