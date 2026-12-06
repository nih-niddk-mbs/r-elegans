"""E188: which cells can signal the worm's state? Release at rest against release while running, per cell, from the stored voltages of the protocol worlds (cue_paths.npz, no simulation).

H* (state-dependent gating is missing): a cue's effect should depend on the state, so something has to carry the state. This lists the cells that are most active at rest and least active while running
(candidate senders of a rest tone) and the reverse (candidate senders of a run tone), using the model's release curve sigmoid((V - threshold) / slope). Running = no-cue world 20-38 s (mean and range of the
instantaneous release over the gait cycle), rest = start-blocked world 50-57.4 s (mean). The number of peptide sender pairs of each cell in the extrasynaptic asset is shown for orientation only.
Base network (E146 best) at its two attractors; whether a cell could actually gate a given target is not tested here.
"""
import argparse
from pathlib import Path
import sys

import numpy as np

from scripts import cue_specificity as cs

DT_REC = cs.DT_REC
WATCH = ('RMDR', 'RMDL', 'RIS', 'RIAR', 'RIAL', 'AVBL', 'AVBR', 'PVCL', 'PVCR', 'AVAL', 'AVAR', 'RIML', 'RIMR', 'SMDDR', 'SMDVL', 'ASEL', 'ASER', 'AWAL', 'AWAR')


def window_release(volt, window, thr, slope, dt=DT_REC):
    """Release [steps, cells] of the voltages within the time window (steps at (arange + 1) x dt)."""
    t = (np.arange(len(volt)) + 1)*dt
    m = (t >= window[0]) & (t < window[1])
    return cs.release(np.asarray(volt)[m], thr, slope)


def state_table(r_run, r_rest):
    """Per cell: run mean, run min, run max, rest mean and the differences rest - run mean; r_run [steps, cells], r_rest [steps, cells]."""
    run_mean, rest_mean = r_run.mean(axis=0), r_rest.mean(axis=0)
    return dict(run_mean=run_mean, run_min=r_run.min(axis=0), run_max=r_run.max(axis=0), rest_mean=rest_mean, rest_minus_run=rest_mean - run_mean)


def selective(table, names, top=15, margin=.3):
    """(rest-selective, run-selective): cells ranked by rest - run mean (descending) and by run - rest mean, keeping those beyond the margin and not overlapping the other state's range."""
    d = table['rest_minus_run']
    rest = [i for i in np.argsort(-d) if d[i] >= margin and table['rest_mean'][i] >= table['run_max'][i] - .05][:top]
    run = [i for i in np.argsort(d) if -d[i] >= margin and table['rest_mean'][i] <= table['run_min'][i] + .05][:top]
    return [names[i] for i in rest], [names[i] for i in run]


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--run-dir', type=Path, required=True)
    p.add_argument('--attractor-dir', type=Path, required=True)
    p.add_argument('--margin', type=float, default=.3)
    p.add_argument('--top', type=int, default=15)
    a = p.parse_args()
    from scripts import benchmark_gpu_rollout as bg
    from r_elegans.brain.extrasynaptic import load_extrasynaptic_asset
    env = bg.setup(a.run_dir)
    ids = list(env['masks']['ids'])
    fixed = env['run_ctx']['fixed']
    thr, slope = np.asarray(fixed.release_threshold_mV), np.asarray(fixed.release_slope_mV)
    z = np.load(a.attractor_dir/'cue_paths.npz')
    table = state_table(window_release(z['no-cue_volt'], (20., 38.), thr, slope), window_release(z['start-blocked_volt'], (50., 57.4), thr, slope))
    senders = np.asarray(load_extrasynaptic_asset()['sender']).sum(axis=0)
    asset_ids = [str(x) for x in load_extrasynaptic_asset()['neuron_ids']]
    pairs = {n: int(senders[asset_ids.index(n)]) if n in asset_ids else 0 for n in ids}
    rest, run = selective(table, ids, a.top, a.margin)

    def show(names):
        print('   cell     rest   run mean (min-max)   rest - run   peptide sender pairs')
        for n in names:
            i = ids.index(n)
            print('   %-7s %.3f  %.3f (%.3f-%.3f)    %+.3f      %d' % (n, table['rest_mean'][i], table['run_mean'][i], table['run_min'][i], table['run_max'][i], table['rest_minus_run'][i], pairs[n]))
    print('rest-selective cells (active at rest, silent while running; margin %.2f):' % a.margin)
    show(rest)
    print('run-selective cells (silent at rest, active while running):')
    show(run)
    print('watch list:')
    show([n for n in WATCH if n in ids])
    return 0


if __name__ == '__main__':
    sys.exit(main())
