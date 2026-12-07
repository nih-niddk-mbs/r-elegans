"""How many neurons actually move in an exported trace (E200): voltage and calcium-indicator ranges per neuron in a time window, with the most active cells.

Counts neurons whose peak-to-peak voltage exceeds 1, 5 and 20 mV and whose indicator range exceeds 1, 10 and 50 % of the largest indicator range; lists the top cells; reports how many of the neurons with a
head position (atlas) are among the active ones. Reads the .npz files of scripts/trace_export.py; numpy only.
"""
import argparse
from pathlib import Path
import sys

import numpy as np


def activity_counts(volt, ind):
    """Counts of cells above voltage-range and indicator-range thresholds; volt and ind are [steps, cells]."""
    vr, ir = np.ptp(volt, axis=0), np.ptp(ind, axis=0)
    top = max(float(ir.max()), 1e-12)
    return dict(v1=int((vr > 1).sum()), v5=int((vr > 5).sum()), v20=int((vr > 20).sum()), i1=int((ir > .01*top).sum()), i10=int((ir > .1*top).sum()), i50=int((ir > .5*top).sum()), max_indicator_range=top), vr, ir


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('traces', nargs='+', type=Path)
    p.add_argument('--t0', type=float, default=28.)
    p.add_argument('--t1', type=float, default=46.)
    p.add_argument('--top', type=int, default=16)
    p.add_argument('--atlas', type=Path)
    a = p.parse_args()
    placed = set()
    if a.atlas:
        placed = {str(x) for x in np.load(a.atlas)['names']}
    for path in a.traces:
        z = np.load(path)
        ids = [str(x) for x in z['ids']]
        w = (z['t'] >= a.t0) & (z['t'] < a.t1)
        counts, vr, ir = activity_counts(z['voltage'].astype(float)[w], z['indicator'].astype(float)[w])
        print('== %s, %g-%g s, %d neurons' % (path.name, a.t0, a.t1, len(ids)))
        print('   voltage range above 1 / 5 / 20 mV: %d / %d / %d; indicator range above 1 / 10 / 50 %% of the largest (%.3f): %d / %d / %d' % (
            counts['v1'], counts['v5'], counts['v20'], counts['max_indicator_range'], counts['i1'], counts['i10'], counts['i50']))
        if placed:
            active = [i for i in range(len(ids)) if ir[i] > .1*counts['max_indicator_range']]
            print('   of the %d cells above 10 %% of the largest indicator range, %d have a head position' % (len(active), sum(1 for i in active if ids[i] in placed)))
        print('   largest indicator ranges: ' + ', '.join('%s %.3f' % (ids[i], ir[i]) for i in np.argsort(-ir)[:a.top]))
        print('   largest voltage ranges (mV): ' + ', '.join('%s %.0f' % (ids[i], vr[i]) for i in np.argsort(-vr)[:a.top]))
    return 0


if __name__ == '__main__':
    sys.exit(main())
