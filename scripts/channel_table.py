"""E220: channel complement of the cell classes: which channel types each class has in the parent, and how large they are, next to RMD (the cells that oscillate in isolation, E219).

Read-only. For every class (AVB, AVA/AVD/AVE, PVC, RIM/RIB, DB, VB, DA, VA, AS, DD, VD, RMD, SMD) and every channel type of the model: the fraction of the class's cells in which that channel is a free (trainable, `masks['channels']`) entry, the fraction of cells that
have the channel at all (effective conductance above zero) and the median effective conductance in nS over the class. Effective conductance = the base conductance of the cell (`fixed.cells.conductances_nS`) times exp of the parent's `log_channel_scale`, as in `advance_network`.
A multiplicative density change cannot create a channel that a class does not have, so this table decides which E219 scalings could matter.
"""
import argparse
import json
from pathlib import Path
import sys

import numpy as np

from scripts import benchmark_gpu_rollout as bg
from scripts import cord_operating_point as op


def class_channel_table(members, free, conductance):
    """{class: {channel index: (fraction of cells with a free entry, fraction of cells with the channel, median conductance over the class)}}; free and conductance are [cells, channels]."""
    out = {}
    for name, idx in members.items():
        if len(idx) == 0:
            continue
        out[name] = {c: (float(np.mean(free[idx, c])), float(np.mean(conductance[idx, c] > 0)), float(np.median(conductance[idx, c]))) for c in range(free.shape[1])}
    return out


def main():
    from scripts import gait_sensitivity as gs
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--run-dir', type=Path, required=True)
    p.add_argument('--out-dir', type=Path, required=True)
    a = p.parse_args()
    a.out_dir.mkdir(parents=True, exist_ok=True)
    env = bg.setup(a.run_dir)
    ids = list(env['masks']['ids'])
    members = op.class_members(ids)
    free = np.asarray(env['masks']['channels'], bool)
    scale = np.asarray(env['params0'].log_channel_scale, float)
    base = np.asarray(env['run_ctx']['fixed'].cells.conductances_nS, float)
    conductance = base*np.exp(scale)
    print('channel masks %s, log_channel_scale %s, base conductances %s; channels: %s' % (free.shape, scale.shape, base.shape, ', '.join(gs.CHANNEL_NAMES)), flush=True)
    table = class_channel_table(members, free, conductance)
    classes = list(table)
    print('%-12s ' % 'channel' + ' '.join('%-18s' % c[:18] for c in classes) + '   (free fraction / present fraction / median nS)', flush=True)
    for c, name in enumerate(gs.CHANNEL_NAMES):
        print('%-12s ' % name + ' '.join('%-18s' % ('%.2f/%.2f/%.3g' % table[k][c]) for k in classes), flush=True)
    named = {n: [(gs.CHANNEL_NAMES[c], bool(free[ids.index(n), c]), float(conductance[ids.index(n), c])) for c in range(free.shape[1])] for n in ('RMDR', 'DA02', 'VA05', 'DB03', 'VB02') if n in ids}
    for n, rows in named.items():
        print('%s: ' % n + ', '.join('%s %s%.3g' % (nm, 'F' if f else '-', g) for nm, f, g in rows), flush=True)
    (a.out_dir/'channel-table.json').write_text(json.dumps(dict(channels=list(gs.CHANNEL_NAMES), table={k: {str(c): v for c, v in d.items()} for k, d in table.items()}, named=named)))
    return 0


if __name__ == '__main__':
    sys.exit(main())
