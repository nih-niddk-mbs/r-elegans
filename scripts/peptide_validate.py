"""E177: H1.2 protocol cases for the closed-loop peptide proxy (E176), one coupling per run: full 90 s (140 s repeated) protocols with the existing metrics.

For each case the base network (E146 best, E134 base) starts from its protocol start state, the live peptide level of the senders is added as in E176, and the H1.2 metrics of r_elegans/behavior_control.py are computed:
active windows (rhythm and amplitude floors), rest windows (maximum joint range, criterion 1e-4 rad, not relaxed), transition latencies. G = 0 is the unmodified control (same code path, no conductance).
Positive cases should pass control; the negative controls (no cue, start blocked, stop blocked) should not. This is a forward check of one parameter set, not a fit, and it does not include the chemical-blocked,
held-voltage or control-interneuron cases of the full qualification.
"""
import argparse
import json
from pathlib import Path
import sys

import numpy as np

from scripts import gradient_fit as gf

POSITIVE = ('nominal', 'repeat', 'long-rest', 'onset-shift', 'dose-low', 'dose-high', 'redundant')
NEGATIVE = ('no-cue', 'start-blocked', 'stop-blocked')
E_MV = dict(inh=-85., exc=0.)


def summarize_case(m):
    """Compact view of one metrics() result."""
    return dict(control_passed=bool(m['control_passed']),
                on=[dict(window=w['window'], passed=bool(w['passed']), hz=w['frequency_hz'], amplitudes=[round(x, 4) for x in w['amplitudes']]) for w in m['on']],
                rest_range_rad=[w['maximum_raw_joint_range_rad'] for w in m['off']], rest_passed=[bool(w['passed']) for w in m['off']],
                stop_latency_s=[r['settled_stop_latency_s'] for r in m['transition_latencies']],
                start_latency_s=[r['first_detectable_movement_latency_s'] for r in m['transition_latencies']])


def line(g, tau, case, s):
    on = ''.join('P' if w['passed'] else 'F' for w in s['on'])
    rest = ' '.join('%.1e' % r for r in s['rest_range_rad'])
    lat = ' '.join('%s/%s' % (('%.1f' % a) if a is not None else '-', ('%.1f' % b) if b is not None else '-') for a, b in zip(s['stop_latency_s'], s['start_latency_s']))
    return '%5g %4g %-12s | control %-5s | active windows %-5s | rest range (rad) %-18s | stop/start latency (s) %s' % (g, tau, case, s['control_passed'], on, rest, lat)


def run_case(env, name, coupling):
    import jax.numpy as jnp
    from r_elegans import behavior_control as bc
    from scripts import behavior_scoreboard as sb
    from scripts import benchmark_gpu_rollout as bg
    protocol = bc.case_protocol(name)
    run = sb.make_run(dict(env['run_ctx'], world=bc.bath_schedule(protocol)), .002, .1, 0., False, peptide=coupling)
    chunk = bg.batched_chunk(run.liquid_step, record=(1, 6, 7))
    params = bg.stack_trees([env['params0']])
    gains = jnp.broadcast_to(jnp.asarray(env['gains']), (1, 3))
    state = bg.broadcast_tree(run.start_state(), 1)
    outs = []
    for _ in range(int(round(protocol.duration/(gf.CHUNK*gf.DT)))):
        state, o = chunk(state, params, gains)
        outs.append(o)
    angles, position, heading = (np.asarray(jnp.concatenate([o[i] for o in outs], axis=1))[0] for i in range(3))
    t = (np.arange(angles.shape[0]) + 1)*gf.DT
    return bc.metrics(dict(dense_time_s=t, dense_joints=angles, dense_position=position, dense_heading=heading), protocol)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--run-dir', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--senders', default='AWAL,AWAR')
    p.add_argument('--receivers', default='RIS,URXR,IL2L,RMFL')
    p.add_argument('--kind', choices=('inh', 'exc'), default='exc')
    p.add_argument('--g', default='0,0.3', help='comma-separated conductances per unit level (nS); 0 is the unmodified control')
    p.add_argument('--tau', default='5')
    p.add_argument('--cases', default=','.join(POSITIVE + NEGATIVE))
    a = p.parse_args()
    from scripts import benchmark_gpu_rollout as bg
    from r_elegans.brain.peptide_coupling import build_coupling
    env = bg.setup(a.run_dir)
    ids = list(env['masks']['ids'])
    fixed = env['run_ctx']['fixed']
    thr, slope = np.asarray(fixed.release_threshold_mV), np.asarray(fixed.release_slope_mV)
    report = []
    for tau in (float(x) for x in a.tau.split(',')):
        for g in (float(x) for x in a.g.split(',')):
            coupling = build_coupling(ids, thr, slope, a.senders.split(','), a.receivers.split(','), g, tau, E_MV[a.kind])
            for case in a.cases.split(','):
                s = summarize_case(run_case(env, case, coupling))
                print(line(g, tau, case, s), flush=True)
                report.append(dict(g=g, tau=tau, case=case, senders=a.senders, receivers=a.receivers, kind=a.kind, **s))
                a.out.write_text(json.dumps(report, indent=1))
    return 0


if __name__ == '__main__':
    sys.exit(main())
