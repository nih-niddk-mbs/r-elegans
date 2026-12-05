"""E166: which edges carry a cue-specific signal? Release at rest versus release during the diacetyl cue, per presynaptic cell, and the edges onto RMDR's inhibitory partners.

E165 (RIS chain): scaling the edges of a chain raised the gate also without the cue, because the chain's intermediate cells are active at rest, so the scaled edges amplify tonic drive as well as the cue.
For a cue-specific start an edge should come from a cell that is nearly silent at rest and driven by the cue. From the saved neuron voltages of the E157 worlds (cue_paths.npz) and the model's release curve
(sigmoid((V - threshold) / slope)):
  r_rest   mean release in 50-57 s of the start-blocked world (before any start cue)
  d_rel    maximum release in 58-66 s of the nominal world minus r_rest (cue-driven increase)
For each target cell (RMDR's inhibitory partners and RMDR) the excitatory edges onto it are listed with their weight w, r_rest and d_rel of the presynaptic cell, the cue drive w x d_rel and the tonic drive w x r_rest (nS),
and specificity = cue drive / (tonic drive + 1e-6 nS). Scaling an edge by k multiplies both drives by k. Nothing is simulated or fitted.
"""
import argparse
import json
from pathlib import Path
import sys

import numpy as np

EXC_MV = -40.
DT_REC = .2
TARGETS = ('RIVR', 'RIS', 'RMDL', 'RMFL', 'URXR', 'IL2L', 'RMDR')


def release(v, thr, slope):
    return 1./(1. + np.exp(-(np.asarray(v, float) - np.asarray(thr, float))/np.asarray(slope, float)))


def window_mean_max(volt, window, thr, slope, dt=DT_REC):
    t = (np.arange(len(volt)) + 1)*dt
    m = (t >= window[0]) & (t < window[1])
    r = release(volt[m], thr, slope)
    return r.mean(axis=0), r.max(axis=0)


def edge_table(weights_row, reversal_row, r_rest, d_rel, ids, k=8, min_cue=0., signed=False):
    """Excitatory presynaptic partners of one cell ranked by cue drive (weight x release increase); weights_row/reversal_row are [pre].
    signed: also inhibitory partners, release decreases kept, ranked by the size of the cue drive (kind E or I)."""
    rows = []
    for j in range(len(weights_row)):
        exc = reversal_row[j] > EXC_MV
        if weights_row[j] <= 0 or (not exc and not signed):
            continue
        cue, tonic = float(weights_row[j]*d_rel[j]), float(weights_row[j]*r_rest[j])
        if (abs(cue) if signed else cue) < min_cue:
            continue
        rows.append(dict(pre=ids[j], kind='E' if exc else 'I', weight_nS=float(weights_row[j]), r_rest=float(r_rest[j]), d_rel=float(d_rel[j]), cue_drive_nS=cue, tonic_drive_nS=tonic, specificity=cue/(tonic + 1e-6)))
    return sorted(rows, key=lambda r: -abs(r['cue_drive_nS']) if signed else -r['cue_drive_nS'])[:k]


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--run-dir', type=Path, required=True)
    p.add_argument('--attractor-dir', type=Path, required=True)
    p.add_argument('--top', type=int, default=6)
    p.add_argument('--cue', choices=('start', 'stop'), default='start', help='stop: NaCl cue, change of mean release in 40.2-48 s of the nominal world relative to the stop-blocked world (running worm)')
    p.add_argument('--targets', default=','.join(TARGETS))
    p.add_argument('--causal', action='store_true', help='release change of the nominal world against the world with that cue blocked, in the first 2.5 s after cue onset (before the gait changes), signed, both polarities')
    a = p.parse_args()
    from scripts import benchmark_gpu_rollout as bg
    from r_elegans.brain.conductance_network import network_synapses
    env = bg.setup(a.run_dir)
    ids = list(env['masks']['ids'])
    fixed, config = env['run_ctx']['fixed'], env['run_ctx']['config']
    chemical = np.asarray(network_synapses(env['params0'], fixed, config)[0])
    rev = np.asarray(fixed.synapse_reversal_mV)
    rev = rev if rev.ndim == 2 else np.broadcast_to(rev[None, :], chemical.shape)
    thr, slope = np.asarray(fixed.release_threshold_mV), np.asarray(fixed.release_slope_mV)
    z = np.load(a.attractor_dir/'cue_paths.npz')
    r_rest, _ = window_mean_max(z['start-blocked_volt'], (50., 57.4), thr, slope)
    r_cue_mean, r_cue_max = window_mean_max(z['nominal_volt'], (58., 66.), thr, slope)
    d_rel = r_cue_max - r_rest
    d_diacetyl = d_rel
    if a.cue == 'stop':
        r_rest, _ = window_mean_max(z['stop-blocked_volt'], (40.2, 48.), thr, slope)
        d_rel, _ = window_mean_max(z['nominal_volt'], (40.2, 48.), thr, slope)
        d_rel = d_rel - r_rest
    if a.causal:
        def causal(ref_world, win):
            ref, _ = window_mean_max(z[ref_world + '_volt'], win, thr, slope)
            cue, _ = window_mean_max(z['nominal_volt'], win, thr, slope)
            return ref, cue - ref
        d_diacetyl = causal('start-blocked', (58., 60.5))[1]
        r_rest, d_rel = causal('stop-blocked', (40.2, 42.5)) if a.cue == 'stop' else causal('start-blocked', (58., 60.5))
    out = dict(cells={}, targets={})
    top = np.argsort(-np.abs(d_rel) if a.causal else -d_rel)[:15]
    print('largest cue-driven release changes (cell, r_rest, d_rel):', [(ids[i], round(float(r_rest[i]), 3), round(float(d_rel[i]), 3)) for i in top], flush=True)
    for name in a.targets.split(','):
        t = ids.index(name)
        rows = edge_table(chemical[t], rev[t], r_rest, d_rel, ids, k=a.top, signed=a.causal)
        for r in rows:
            r['d_rel_diacetyl'] = float(d_diacetyl[ids.index(r['pre'])])
        out['targets'][name] = dict(r_rest_self=float(r_rest[t]), edges=rows)
        print('==', name, 'own release at rest %.3f' % r_rest[t])
        for r in rows:
            print('   %-6s %s w=%.4f r_rest=%.3f d_rel=%+.3f cue=%+.5f tonic=%.5f spec=%.1f d_diacetyl=%+.3f' % (r['pre'], r.get('kind', 'E'), r['weight_nS'], r['r_rest'], r['d_rel'], r['cue_drive_nS'], r['tonic_drive_nS'], r['specificity'], r['d_rel_diacetyl']))
    out['cells'] = {ids[i]: dict(r_rest=float(r_rest[i]), d_rel=float(d_rel[i])) for i in range(len(ids))}
    suffix = ('_causal' if a.causal else '') + ('' if a.cue == 'start' else '_stop')
    (a.attractor_dir/('cue_specificity%s.json' % suffix)).write_text(json.dumps(out))
    return 0


if __name__ == '__main__':
    sys.exit(main())
