"""E178/E179: where do the 10.6 s of the stop go, and does a stronger NaCl input shorten them? Time course of the nominal protocol around the NaCl stop (cue 40-42 s).

E177: in every positive case the rest window (48-58 s, 1e-4 rad) is failed with a maximum joint range of 2.8e-4 to 3.1e-4 rad, also for the unmodified network. This prints, per second from 38 s, the RMDR gate (index 4),
RMDR voltage and the largest joint range within that second (--detail), and per run the settled time and the rest-window range. Optional live peptide proxy as in E176 (G = 0: none) and an optional scale on one
existing edge (--edge PRE,POST --scales ...), for example ASEL,RIAR, the input that carries NaCl and not diacetyl (E169/E172). Forward runs of parameter sets, nothing fitted.
"""
import argparse
import json
import math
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


def rest_range(t, angles, a=48., b=58.):
    """Largest joint range over the rest window [a, b), the H1.2 rest criterion (1e-4 rad)."""
    w = (t >= a - 1e-10) & (t < b - 1e-10)
    return float(np.ptp(angles[w], axis=0).max())


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--run-dir', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--g', default='0,0.3')
    p.add_argument('--tau', type=float, default=5.)
    p.add_argument('--senders', default='AWAL,AWAR')
    p.add_argument('--receivers', default='RIS,URXR,IL2L,RMFL')
    p.add_argument('--seconds', type=float, default=62.)
    p.add_argument('--edge', help='PRE,POST: existing edge scaled by --scales')
    p.add_argument('--scales', default='1')
    p.add_argument('--detail', action='store_true', help='per-second table for every run')
    a = p.parse_args()
    import jax.numpy as jnp
    from r_elegans import behavior_control as bc
    from r_elegans.brain.peptide_coupling import build_coupling
    from scripts import behavior_scoreboard as sb
    from scripts import benchmark_gpu_rollout as bg
    from scripts import gait_route as gr
    env = bg.setup(a.run_dir)
    ids = list(env['masks']['ids'])
    fixed = env['run_ctx']['fixed']
    thr, slope = np.asarray(fixed.release_threshold_mV), np.asarray(fixed.release_slope_mV)
    idx = ids.index('RMDR')
    pre, post = (a.edge.split(',') if a.edge else (None, None))
    print('G      scale | settled(s) | rest range 48-58 s (rad) | gate at 42 44 46 48 50 s | V at 44 s (mV)')
    out = []
    for g in (float(x) for x in a.g.split(',')):
        for scale in (float(x) for x in a.scales.split(',')):
            params = env['params0']
            if a.edge and scale != 1.:
                vec = np.asarray(gr.edge_offsets(env['masks'], [(ids.index(post), ids.index(pre))], math.log(scale)))
                params = env['apply'](env['params0'], vec, env['jspec'])
            coupling = build_coupling(ids, thr, slope, a.senders.split(','), a.receivers.split(','), g, a.tau, 0.)
            run = sb.make_run(dict(env['run_ctx'], world=bc.bath_schedule(bc.case_protocol('nominal'))), .002, .1, 0., False, peptide=coupling)
            chunk = ls.h_chunk(run.liquid_step, idx)
            gains = jnp.broadcast_to(jnp.asarray(env['gains']), (1, 3))
            state = bg.broadcast_tree(run.start_state(), 1)
            parts = []
            for _ in range(int(round(a.seconds/(gf.CHUNK*gf.DT)))):
                state, o = chunk(state, bg.stack_trees([params]), gains)
                parts.append([np.asarray(x)[0] for x in o])
            angles, h, v = (np.concatenate([q[i] for q in parts], axis=0) for i in range(3))
            t = (np.arange(len(h)) + 1)*gf.DT
            rows = per_second(t, angles, h, v)
            settled, rr = settled_time(t, angles), rest_range(t, angles)
            gate = {int(r[0]): r[1] for r in rows}
            volt = {int(r[0]): r[2] for r in rows}
            print('%-6g %5g | %10s | %.2e | %.3f %.3f %.3f %.3f %.3f | %.1f' % (g, scale, None if settled is None else round(settled, 2), rr, gate[42], gate[44], gate[46], gate[48], gate[50], volt[44]), flush=True)
            if a.detail:
                print('   t(s)   gate    V(mV)  joint range in this second (rad)  joint range from here to the end (rad)')
                for r in rows:
                    print('  %5.0f  %.3f  %6.1f   %.2e   %.2e' % r)
            out.append(dict(g=g, scale=scale, edge=a.edge, settled_s=settled, rest_range_rad=rr, rows=rows))
    a.out.write_text(json.dumps(out, indent=1))
    return 0


if __name__ == '__main__':
    sys.exit(main())
