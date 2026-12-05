"""E182: why does the redundant protocol fail? Per-second RMDR gate, RMDR voltage and joint range of chosen E181 candidates (and the unmodified network) in one protocol case.

E181: no candidate passes the redundant case (diacetyl 32-34 s on the running worm, NaCl stop 40-42 s, NaCl 52-54 s at rest, diacetyl 58-60 s and 74-76 s), also not the unmodified network (no stop: rest range 3.9e-2 rad).
This prints, for each second of a window, the mean RMDR gate (index 4), the mean RMDR voltage and the largest joint range, for the unmodified network and the listed candidates, to see whether the gate
falls with the stop cue and re-rises, or never falls. Forward runs of existing parameter sets; nothing is fitted.
"""
import argparse
import json
from pathlib import Path
import sys

import numpy as np

from scripts import peptide_scan as ps
from scripts import stop_timecourse as st


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--run-dir', type=Path, required=True)
    p.add_argument('--scan-dir', type=Path, required=True, help='E181 output directory with stage2-candidates.json')
    p.add_argument('--ids', required=True, help='comma-separated candidate ids (for example s1b139i57)')
    p.add_argument('--case', default='redundant')
    p.add_argument('--start', type=float, default=28.)
    p.add_argument('--stop', type=float, default=62.)
    a = p.parse_args()
    import jax.numpy as jnp
    from r_elegans import behavior_control as bc
    from r_elegans.brain import peptide_bank as pb
    from scripts import behavior_scoreboard as sb
    from scripts import benchmark_gpu_rollout as bg
    from scripts import gait_route as gr
    from scripts import gradient_fit as gf
    from scripts import latch_scan as ls
    env = bg.setup(a.run_dir)
    ids = list(env['masks']['ids'])
    fixed = env['run_ctx']['fixed']
    bank = pb.build_bank(ids, np.asarray(fixed.release_threshold_mV), np.asarray(fixed.release_slope_mV), ps.GROUPS)
    offsets = [np.asarray(gr.edge_offsets(env['masks'], [(ids.index(post), ids.index(pre))], 1.)) for post, pre in (('RMDR', 'RIAR'), ('RIAR', 'ASEL'))]
    runner = ps.Runner(env, bank, offsets)
    cands = {c['id']: c for c in json.loads((a.scan_dir/'stage2-candidates.json').read_text())}
    names = ['control'] + a.ids.split(',')
    vals = [ps.reference_values()[0]] + [cands[i]['values'] for i in a.ids.split(',')]
    protocol = bc.case_protocol(a.case)
    run = sb.make_run(dict(env['run_ctx'], world=bc.bath_schedule(protocol)), .002, .1, 0., False, peptide=bank)
    chunk = ls.h_chunk(run.liquid_step, ids.index('RMDR'))
    g, tau = ps.candidate_arrays(vals, bank.entry_group)
    state = pb.with_candidates(bg.broadcast_tree(run.start_state(), len(vals)), g, tau)
    params = bg.stack_trees(runner.params(vals))
    gains = jnp.broadcast_to(jnp.asarray(env['gains']), (len(vals), 3))
    parts = []
    for _ in range(int(round(a.stop/(gf.CHUNK*gf.DT)))):
        state, o = chunk(state, params, gains)
        parts.append([np.asarray(x) for x in o])
    angles, h, v = (np.concatenate([q[i] for q in parts], axis=1) for i in range(3))
    t = (np.arange(h.shape[1]) + 1)*gf.DT
    tables = [st.per_second(t, angles[i], h[i], v[i], start=a.start, stop=a.stop) for i in range(len(vals))]
    print('case %s; events: %s' % (a.case, [(x, y, k) for x, y, k in protocol.events()]))
    print('columns per candidate: RMDR gate / joint range in the second (rad)')
    print('  t(s) ' + ' '.join('%-16s' % n for n in names))
    for k in range(len(tables[0])):
        print('  %4.0f ' % tables[0][k][0] + ' '.join('%.3f/%.1e   ' % (tb[k][1], tb[k][3]) for tb in tables))
    return 0


if __name__ == '__main__':
    sys.exit(main())
