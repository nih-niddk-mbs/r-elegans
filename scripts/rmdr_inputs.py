"""E161: what drives RMDR? Its synaptic partners, and how each cue changes the drive onto it.

E160 showed that the start cue leaves RMDR (voltage, slow gate) unchanged at rest, while the diacetyl cue on the running worm lowers the gate to 0.604, just above the stop threshold of about 0.60.
This reads the saved neuron voltages of the E157 worlds (cue_paths.npz) and the network's chemical conductances to list, for RMDR:
  partners   the strongest excitatory and inhibitory chemical inputs (conductance weight in nS and model reversal potential)
  effects    mean change of excitatory and inhibitory conductance onto RMDR in each cue window, and the presynaptic cells that contribute most (release change times weight), for
             start_at_rest (nominal - start-blocked, 58-66 s), start_on_running (stop-blocked - no-cue, 58-66 s), stop_on_running (start-blocked - no-cue, 40-48 s)
Release is sigmoid((V - threshold) / slope) as in the model. Nothing is simulated or fitted.
"""
import argparse
import json
from pathlib import Path
import sys

import numpy as np

from scripts import evoked_drive as ed

DT_REC = .2
EFFECTS = {'start_at_rest': ('nominal', 'start-blocked', (58., 66.)), 'start_on_running': ('stop-blocked', 'no-cue', (58., 66.)), 'stop_on_running': ('start-blocked', 'no-cue', (40., 48.))}


def partner_table(weights, reversals, ids, k=12):
    """Strongest excitatory and inhibitory presynaptic partners of one cell: weights [pre] in nS, reversals [pre] in mV."""
    w, e = np.asarray(weights, float), np.asarray(reversals, float)
    pre = [j for j in range(len(w)) if w[j] > 0]
    exc = sorted((j for j in pre if e[j] > ed.EXC_MV), key=lambda j: -w[j])[:k]
    inh = sorted((j for j in pre if e[j] < ed.INH_MV), key=lambda j: -w[j])[:k]
    row = lambda j: dict(name=ids[j], weight_nS=float(w[j]), reversal_mV=float(e[j]))
    return dict(excitatory=[row(j) for j in exc], inhibitory=[row(j) for j in inh], other=int(len(pre) - len([j for j in pre if e[j] > ed.EXC_MV]) - len([j for j in pre if e[j] < ed.INH_MV])))


def partner_effects(volt_cue, volt_ref, weights, reversals, threshold, slope, window, ids, dt=DT_REC, k=6):
    """Mean change in excitatory and inhibitory conductance onto one cell over window, and the presynaptic cells with the largest change (weight x release change)."""
    t = (np.arange(len(volt_cue)) + 1)*dt
    m = (t >= window[0]) & (t < window[1])
    d_rel = ed.release(volt_cue[m], threshold, slope) - ed.release(volt_ref[m], threshold, slope)
    w, e = np.asarray(weights, float), np.asarray(reversals, float)
    contrib = d_rel.mean(axis=0)*w
    d_exc = float(np.sum(contrib*(e > ed.EXC_MV)))
    d_inh = float(np.sum(contrib*(e < ed.INH_MV)))
    order = np.argsort(-np.abs(contrib))[:k]
    return dict(delta_g_exc_nS=d_exc, delta_g_inh_nS=d_inh, top=[dict(name=ids[j], delta_conductance_nS=float(contrib[j]), reversal_mV=float(e[j]), delta_release=float(d_rel.mean(axis=0)[j])) for j in order])


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--run-dir', type=Path, required=True)
    p.add_argument('--attractor-dir', type=Path, required=True)
    p.add_argument('--neuron', default='RMDR')
    a = p.parse_args()
    from scripts import benchmark_gpu_rollout as bg
    from r_elegans.brain.conductance_network import network_synapses
    env = bg.setup(a.run_dir)
    ids = list(env['masks']['ids'])
    target = ids.index(a.neuron)
    fixed, config = env['run_ctx']['fixed'], env['run_ctx']['config']
    chemical = np.asarray(network_synapses(env['params0'], fixed, config)[0])
    rev = np.asarray(fixed.synapse_reversal_mV)
    rev_row = rev[target] if rev.ndim == 2 else rev
    thr, slope = np.asarray(fixed.release_threshold_mV), np.asarray(fixed.release_slope_mV)
    out = dict(partners=partner_table(chemical[target], rev_row, ids), effects={})
    print('excitatory partners', [(r['name'], round(r['weight_nS'], 4)) for r in out['partners']['excitatory']])
    print('inhibitory partners', [(r['name'], round(r['weight_nS'], 4)) for r in out['partners']['inhibitory']])
    z = np.load(a.attractor_dir/'cue_paths.npz')
    for name, (w1, w0, win) in EFFECTS.items():
        out['effects'][name] = partner_effects(z[f'{w1}_volt'], z[f'{w0}_volt'], chemical[target], rev_row, thr, slope, win, ids)
        e = out['effects'][name]
        print(name, 'delta g_exc %.4f nS, delta g_inh %.4f nS' % (e['delta_g_exc_nS'], e['delta_g_inh_nS']), [(r['name'], round(r['delta_conductance_nS'], 4)) for r in e['top']])
    (a.attractor_dir/f'{a.neuron.lower()}_inputs.json').write_text(json.dumps(out, indent=1))
    return 0


if __name__ == '__main__':
    sys.exit(main())
