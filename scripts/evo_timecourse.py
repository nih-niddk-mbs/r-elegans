"""E191: why do the redundant windows fail? Window by window and second by second view of chosen evolution candidates (and the unmodified network) in one protocol case.

E190: the best candidates pass nominal control and nearly the redundant rest window (1.5e-4 rad) but fail redundant windows 1 (30-40 s) and 2 (68-78 s), the windows that contain a diacetyl cue given to the
running worm (32-34 s, 74-76 s). This runs the candidates through the case with the existing H1.2 metrics and prints, per active window, whether it passed, the dominant frequency of each body region,
the amplitude of each region against its floor and the longest interpeak gap (the rhythm criterion needs a gap of at most 1 s), the rest windows' joint range, and per second the RMDR gate and the
largest joint range in chosen time windows. Forward runs of existing parameter sets; nothing is fitted.
"""
import argparse
from pathlib import Path
import sys

import numpy as np

from scripts import peptide_evolve as pe
from scripts import peptide_scan as ps
from scripts import stop_timecourse as st


def describe_windows(m):
    """Lines describing the active and rest windows of a metrics() result."""
    lines = []
    for w in m['on']:
        hz = ['-' if f is None else '%.2f' % f for f in w['frequency_hz']]
        amp = ' '.join('%.3f/%.3f' % (a, f) for a, f in zip(w['amplitudes'], w['amplitude_floor']))
        lines.append('   active %5.0f-%-4.0f %-4s hz %s | amplitude/floor %s | longest interpeak gap %.2f s' % (w['window'][0], w['window'][1], 'PASS' if w['passed'] else 'FAIL', '/'.join(hz), amp, max(w['maximum_interpeak_gap_s'])))
    for w in m['off']:
        lines.append('   rest   %5.0f-%-4.0f %-4s joint range %.2e rad' % (w['window'][0], w['window'][1], 'PASS' if w['passed'] else 'FAIL', w['maximum_raw_joint_range_rad']))
    return lines


def control_values(space):
    """Unmodified-network coordinates of a space: gains 0, scales 1, time constants 2 s, reversal coordinates 12."""
    vals = {}
    for name, lo, hi in space.dims:
        vals[name] = 0. if name.startswith('g_') else (1. if name.startswith('s_') else (12. if name.startswith('neg_e') else 2.))
    return vals


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--run-dir', type=Path, required=True)
    p.add_argument('--evo-dir', type=Path, required=True)
    p.add_argument('--space', choices=sorted(pe.SPACES), default='e190')
    p.add_argument('--ids', required=True, help='comma-separated candidate ids of the evolution files')
    p.add_argument('--case', default='redundant')
    p.add_argument('--windows', default='28:46,70:90', help='time windows for the per-second table, start:stop,...')
    a = p.parse_args()
    import jax.numpy as jnp
    from r_elegans import behavior_control as bc
    from r_elegans.brain import peptide_bank as pb
    from scripts import behavior_scoreboard as sb
    from scripts import benchmark_gpu_rollout as bg
    from scripts import gradient_fit as gf
    from scripts import latch_scan as ls
    space = pe.SPACES[a.space]
    env = bg.setup(a.run_dir)
    runner = pe.make_runner(env, space)
    bank = runner.bank
    ids = list(env['masks']['ids'])
    rows = {r['id']: r for r in ps.load_rows(a.evo_dir, 'evo-s*-i*-g*.jsonl')}
    names = ['control'] + a.ids.split(',')
    vals = [control_values(space)] + [rows[i]['values'] for i in a.ids.split(',')]
    protocol = bc.case_protocol(a.case)
    run = sb.make_run(dict(env['run_ctx'], world=bc.bath_schedule(protocol)), .002, .1, 0., False, peptide=bank)
    chunk = ls.h_chunk(run.liquid_step, ids.index('RMDR'))
    g, tau = ps.candidate_arrays(vals, bank.entry_group, space.gain_dims, space.tau_names)
    rev = ps.candidate_reversals(vals, space.rev_names, np.asarray(bank.reversal_mV)) if space.rev_names else None
    state = pb.with_candidates(bg.broadcast_tree(run.start_state(), len(vals)), g, tau, rev)
    params = bg.stack_trees(runner.params(vals))
    gains = jnp.broadcast_to(jnp.asarray(env['gains']), (len(vals), 3))
    parts = []
    for _ in range(int(round(protocol.duration/(gf.CHUNK*gf.DT)))):
        state, o = chunk(state, params, gains)
        parts.append([np.asarray(x) for x in o])
    angles, h, v = (np.concatenate([q[i] for q in parts], axis=1) for i in range(3))
    t = (np.arange(h.shape[1]) + 1)*gf.DT
    print('case %s; events %s' % (a.case, [(x, y, k) for x, y, k in protocol.events()]))
    tables = []
    for n, name in enumerate(names):
        m = bc.metrics(dict(dense_time_s=t, dense_joints=angles[n], dense_position=np.zeros((len(t), 2)), dense_heading=np.zeros(len(t))), protocol)
        print('== %s: control %s' % (name, m['control_passed']))
        print('\n'.join(describe_windows(m)))
        tables.append(st.per_second(t, angles[n], h[n], v[n], start=0., stop=protocol.duration))
    for w in a.windows.split(','):
        lo, hi = (float(x) for x in w.split(':'))
        print('per second %g-%g s: RMDR gate / largest joint range per candidate (%s)' % (lo, hi, ', '.join(names)))
        for k in range(len(tables[0])):
            if lo <= tables[0][k][0] < hi:
                print('  %4.0f ' % tables[0][k][0] + ' '.join('%.3f/%.1e  ' % (tb[k][1], tb[k][3]) for tb in tables))
    return 0


if __name__ == '__main__':
    sys.exit(main())
