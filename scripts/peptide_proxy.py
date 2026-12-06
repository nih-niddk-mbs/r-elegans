"""E174: can a slow peptide-like conductance locked to the diacetyl sensors start the worm without stopping it? Open-loop proxy, forward scan, no fitting.

E172/E173: AWAL/AWAR release rises by about +0.7 in the first 2.5 s of the diacetyl cue and not with NaCl; the peptide asset has AWA -> RMDR (FLP-10/16/4), AWA -> RIS (FLP-20), AWA -> URXR/IL2L/RMFL pairs.
The extrasynaptic term of the model is not part of the embodied worm, so this proxy imposes it from outside: the release of the sender cells recorded in each protocol world of the base network (cue_paths.npz) is
low-passed with a time constant tau (the model's peptide level), summed over senders, and applied as a conductance G x level (nS per unit of summed level) on the receiver cells with the inhibitory (-85 mV) or
excitatory (0 mV) reversal, through the diagnostic membrane hook. The sender trace is that of the unmodified network (open loop); gains and signs are not measured. Conditions and criteria as in latch_scan:
start at rest (diacetyl), no cue at rest, diacetyl on the running worm, NaCl stop cue on the running worm.
"""
import argparse
import json
from pathlib import Path
import sys

import numpy as np

from scripts import attractor_probe as ap
from scripts import gradient_fit as gf
from scripts import latch_scan as ls
from scripts import cue_specificity as cs

DT_REC = cs.DT_REC
E_MV = dict(inh=-85., exc=0.)
CONDITIONS = (('start_at_rest', 'nominal', 'n57', 'start'), ('start_blocked', 'start-blocked', 'n57', 'start'),
              ('on_running', 'stop-blocked', 'c57', 'on_running'), ('stop', 'nominal', 'n40', 'stop'))


def sender_series(volt, thr, slope, sender_idx, tau_s, dt=DT_REC):
    """Summed low-passed release of the sender cells; volt [steps, cells]; returns (times_s, level) with times (arange + 1) x dt."""
    r = cs.release(np.asarray(volt)[:, sender_idx], np.asarray(thr)[sender_idx], np.asarray(slope)[sender_idx])
    a = float(np.exp(-dt/tau_s))
    p = np.empty_like(r)
    p[0] = r[0]
    for i in range(1, len(r)):
        p[i] = a*p[i - 1] + (1. - a)*r[i]
    return (np.arange(len(r)) + 1)*dt, p.sum(axis=1)


def make_membrane(times, level, receivers, g_nS, kind, n_cells=302):
    import jax.numpy as jnp
    from r_elegans.brain.conductance_network import MembraneConductanceInput
    t_tab, s_tab, rec, e = jnp.asarray(times), jnp.asarray(level), jnp.asarray(receivers), E_MV[kind]

    def fn(time):
        g = jnp.zeros(n_cells).at[rec].set(g_nS*jnp.interp(time, t_tab, s_tab))
        return MembraneConductanceInput(g, g*e)
    return fn


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--run-dir', type=Path, required=True)
    p.add_argument('--attractor-dir', type=Path, required=True)
    p.add_argument('--snapshots', type=Path, required=True)
    p.add_argument('--senders', default='AWAL,AWAR')
    p.add_argument('--receivers', default='RMDR')
    p.add_argument('--kind', choices=('inh', 'exc'), default='inh')
    p.add_argument('--reversal', type=float, help='reversal potential (mV) of the proxy conductance, overriding --kind (live mode only)')
    p.add_argument('--g', default='0.03,0.1,0.3,1', help='comma-separated conductance per unit of summed sender level (nS)')
    p.add_argument('--tau', default='3,10', help='comma-separated peptide time constants (s)')
    p.add_argument('--seconds', type=float, default=40.)
    p.add_argument('--tag', default='')
    p.add_argument('--closed', action='store_true', help='E176: live peptide level in the embodied step instead of the recorded open-loop sender traces')
    a = p.parse_args()
    from scripts import benchmark_gpu_rollout as bg
    from scripts import behavior_scoreboard as sb
    from r_elegans import behavior_control as bc
    env = bg.setup(a.run_dir)
    ids = list(env['masks']['ids'])
    fixed = env['run_ctx']['fixed']
    thr, slope = np.asarray(fixed.release_threshold_mV), np.asarray(fixed.release_slope_mV)
    senders = [ids.index(n) for n in a.senders.split(',')]
    receivers = [ids.index(n) for n in a.receivers.split(',')]
    z = np.load(a.attractor_dir/'cue_paths.npz')
    from r_elegans.brain.peptide_coupling import build_coupling
    sender_names, receiver_names = a.senders.split(','), a.receivers.split(',')

    def coupling(g, tau):
        return build_coupling(ids, thr, slope, sender_names, receiver_names, g, tau, E_MV[a.kind] if a.reversal is None else a.reversal)

    def make_run(name, **kw):
        return sb.make_run(dict(env['run_ctx'], world=bc.bath_schedule(bc.case_protocol(name))), .002, .1, 0., False, **kw)
    template = make_run('nominal', peptide=coupling(0., 5.)).start_state() if a.closed else env['run'].start_state()
    states, _ = gf.load_states(a.snapshots, template, names=('n40', 'n57', 'c57'))
    ref = json.loads((a.attractor_dir/'persist.json').read_text())['running'][-1]['ptp_max_rad']
    idx = ids.index('RMDR')
    print('senders', a.senders, 'receivers', a.receivers, a.kind, flush=True)
    print('tau    G (nS) | start at rest: h@60 hmax hend V@60 outcome | no cue: hmax hend outcome | on running: hmin hmax hend outcome | stop cue: h@50-52 outcome')
    res = []
    for tau in (float(x) for x in a.tau.split(',')):
        series = {} if a.closed else {w: sender_series(z[w + '_volt'], thr, slope, senders, tau) for w in ('nominal', 'start-blocked', 'stop-blocked')}
        for g in (float(x) for x in a.g.split(',')):
            row = dict(tau=tau, g=g)
            for key, world, state_key, kind in CONDITIONS:
                if a.closed:
                    env2 = dict(env, make_run=lambda name, c=coupling(g, tau): make_run(name, peptide=c))
                else:
                    t_tab, level = series[world]
                    fn = make_membrane(t_tab, level, receivers, g, a.kind)
                    env2 = dict(env, make_run=lambda name, fn=fn: make_run(name, diagnostic_membrane=fn))
                secs, t0 = (14., 40.) if key == 'stop' else (a.seconds, ls.T0)
                row[key] = ls.run_condition(env2, world, states[state_key], [env['params0']], idx, ref, secs, kind, t0=t0)[0]
            r, b, o, s = row['start_at_rest'], row['start_blocked'], row['on_running'], row['stop']
            print('%5g %7g | %.3f %.3f %.3f %6.1f %-8s | %.3f %.3f %-8s | %.3f %.3f %.3f %-8s | %.3f %-8s' % (tau, g, r['h_at_60'], r['h_max'], r['h_end'], r['v_at_60'], r['outcome'],
                  b['h_max'], b['h_end'], b['outcome'], o['h_min'], o['h_max'], o['h_end'], o['outcome'], s['h_52'], s['outcome']), flush=True)
            res.append(row)
    name = 'peptide_%s_%s_%s_%s%s.json' % ('closed' if a.closed else 'proxy', a.kind, a.senders.replace(',', '-'), a.receivers.replace(',', '-'), a.tag)
    (a.attractor_dir/name).write_text(json.dumps(res, indent=1))
    return 0


if __name__ == '__main__':
    sys.exit(main())
