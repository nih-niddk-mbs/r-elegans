"""E178: where do the 10.6 s of the stop go? Time course of the nominal protocol around the NaCl stop (cue 40-42 s): RMDR gate and voltage, joint swing, per second.

E177: in every positive case the rest window (48-58 s, 1e-4 rad) is failed with a maximum joint range of 2.8e-4 to 3.1e-4 rad and a settled-stop latency of 10.6 s counted from 40 s, also for the unmodified network, so the
body is still above 1e-4 rad until 50.6 s. This prints, for each second from 38 s, the RMDR gate (index 4), RMDR voltage and the largest joint range within that second, to see whether the neural switch or the body
decay takes the time. Optional live peptide proxy as in E176 (G = 0: none). Forward run of one parameter set, nothing fitted.
"""
import argparse
import json
from pathlib import Path
import sys

import numpy as np

from scripts import gradient_fit as gf
from scripts import latch_scan as ls


def per_second(t, angles, h, v, start=38., stop=60.):
    """Rows (second, mean gate, mean voltage, largest joint range in that second, largest joint range in the rest of the run from that second on)."""
    rows = []
    for s in np.arange(start, stop, 1.):
        w = (t >= s - 1e-9) & (t < s + 1. - 1e-9)
        late = t >= s - 1e-9
        rows.append((float(s), float(h[w].mean()), float(v[w].mean()), float(np.ptp(angles[w], axis=0).max()), float(np.ptp(angles[late], axis=0).max())))
    return rows


def settled_time(t, angles, threshold=1e-4, after=40.):
    """First time after which the joint range to the end of the run stays below the threshold."""
    m = t >= after - 1e-9
    tt, a = t[m], angles[m]
    smax = np.maximum.accumulate(a[::-1], axis=0)[::-1]
    smin = np.minimum.accumulate(a[::-1], axis=0)[::-1]
    quiet = np.nonzero((smax - smin).max(axis=1) <= threshold)[0]
    return float(tt[quiet[0]]) if len(quiet) else None


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--run-dir', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--g', default='0,0.3')
    p.add_argument('--tau', type=float, default=5.)
    p.add_argument('--senders', default='AWAL,AWAR')
    p.add_argument('--receivers', default='RIS,URXR,IL2L,RMFL')
    p.add_argument('--seconds', type=float, default=62.)
    a = p.parse_args()
    import jax.numpy as jnp
    from r_elegans import behavior_control as bc
    from r_elegans.brain.peptide_coupling import build_coupling
    from scripts import behavior_scoreboard as sb
    from scripts import benchmark_gpu_rollout as bg
    env = bg.setup(a.run_dir)
    ids = list(env['masks']['ids'])
    fixed = env['run_ctx']['fixed']
    thr, slope = np.asarray(fixed.release_threshold_mV), np.asarray(fixed.release_slope_mV)
    idx = ids.index('RMDR')
    out = []
    for g in (float(x) for x in a.g.split(',')):
        coupling = build_coupling(ids, thr, slope, a.senders.split(','), a.receivers.split(','), g, a.tau, 0.)
        run = sb.make_run(dict(env['run_ctx'], world=bc.bath_schedule(bc.case_protocol('nominal'))), .002, .1, 0., False, peptide=coupling)
        chunk = ls.h_chunk(run.liquid_step, idx)
        params = bg.stack_trees([env['params0']])
        gains = jnp.broadcast_to(jnp.asarray(env['gains']), (1, 3))
        state = bg.broadcast_tree(run.start_state(), 1)
        parts = []
        for _ in range(int(round(a.seconds/(gf.CHUNK*gf.DT)))):
            state, o = chunk(state, params, gains)
            parts.append([np.asarray(x)[0] for x in o])
        angles, h, v = (np.concatenate([q[i] for q in parts], axis=0) for i in range(3))
        t = (np.arange(len(h)) + 1)*gf.DT
        rows = per_second(t, angles, h, v)
        settled = settled_time(t, angles)
        print('G %g: settled (joint range to the end of the run <= 1e-4 rad) at %s s' % (g, None if settled is None else round(settled, 2)))
        print('   t(s)   gate    V(mV)  joint range in this second (rad)  joint range from here to the end (rad)')
        for r in rows:
            print('  %5.0f  %.3f  %6.1f   %.2e   %.2e' % r)
        out.append(dict(g=g, settled_s=settled, rows=rows))
    a.out.write_text(json.dumps(out, indent=1))
    return 0


if __name__ == '__main__':
    sys.exit(main())
