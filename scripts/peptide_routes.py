"""E173: which cue-driven cells have peptide (extrasynaptic) routes to RMDR and its inhibitory partners?

The wired edges onto these cells carry no cue-specific signal (E166, E169, E171). The imaging fits gave an extrasynaptic peptide term (r_elegans/brain/extrasynaptic.py, 269 sender/receiver pairs from the
Beets EC50 table and CeNGEN expression) that the embodied worm does not use. Here, for each target cell, the senders of every pair that has the target as receiver are listed with the release change they undergo
in the first 2.5 s of the diacetyl cue and of the NaCl cue (cue_specificity.py --causal, nominal against the cue-blocked world, signed) and the most potent (lowest EC50) peptide of the pair set.
A route is cue-specific when its sender responds to one cue and not to the other. Nothing is simulated; gains, signs and time constants of the peptide term are not measured here.
"""
import argparse
import json
from pathlib import Path
import sys

import numpy as np

TARGETS = ('RMDR', 'RIVR', 'RIS', 'RMDL', 'RMFL', 'URXR', 'IL2L')


def route_table(sender, receiver, ec50, ids, d_start, d_stop, target, min_drive=.02):
    """Rows (sender cell, pairs, best EC50 nM, diacetyl change, NaCl change, peptides) for the pairs received by target; sender/receiver are [pairs, cells] 0/1 arrays."""
    t = ids.index(target)
    rows = {}
    for k in np.where(np.asarray(receiver)[:, t] > 0)[0]:
        for j in np.where(np.asarray(sender)[k] > 0)[0]:
            if ids[j] == target:
                continue
            row = rows.setdefault(ids[j], dict(cell=ids[j], pairs=0, best_ec50_nM=np.inf, d_start=float(d_start[ids[j]]), d_stop=float(d_stop[ids[j]]), pairs_idx=[]))
            row['pairs'] += 1
            row['best_ec50_nM'] = min(row['best_ec50_nM'], float(ec50[k]))
            row['pairs_idx'].append(int(k))
    keep = [r for r in rows.values() if max(abs(r['d_start']), abs(r['d_stop'])) >= min_drive]
    return sorted(keep, key=lambda r: -max(abs(r['d_start']), abs(r['d_stop'])))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--attractor-dir', type=Path, required=True)
    p.add_argument('--start-json', default='cue_specificity_causal.json')
    p.add_argument('--stop-json', default='cue_specificity_causal_stop.json')
    p.add_argument('--targets', default=','.join(TARGETS))
    p.add_argument('--min-drive', type=float, default=.02)
    p.add_argument('--top', type=int, default=12)
    a = p.parse_args()
    from r_elegans.brain.extrasynaptic import load_extrasynaptic_asset
    asset = load_extrasynaptic_asset()
    ids = [str(x) for x in asset['neuron_ids']]
    labels = asset['metadata']['pair_labels']
    start = json.loads((a.attractor_dir/a.start_json).read_text())['cells']
    stop = json.loads((a.attractor_dir/a.stop_json).read_text())['cells']
    d_start = {n: start[n]['d_rel'] if n in start else 0. for n in ids}
    d_stop = {n: stop[n]['d_rel'] if n in stop else 0. for n in ids}
    out = {}
    for target in a.targets.split(','):
        rows = route_table(asset['sender'], asset['receiver'], asset['ec50_nM'], ids, d_start, d_stop, target, a.min_drive)[:a.top]
        for r in rows:
            r['peptides'] = sorted({labels[k]['peptide'].split('-')[0] + '-' + labels[k]['peptide'].split('-')[1] if '-' in labels[k]['peptide'] else labels[k]['peptide'] for k in r.pop('pairs_idx')})
        out[target] = rows
        print('==', target)
        for r in rows:
            print('   %-6s pairs=%2d best_ec50=%7.2f nM  d_diacetyl=%+.3f  d_nacl=%+.3f  %s' % (r['cell'], r['pairs'], r['best_ec50_nM'], r['d_start'], r['d_stop'], ','.join(r['peptides'])[:60]))
    (a.attractor_dir/'peptide_routes.json').write_text(json.dumps(out, indent=1))
    return 0


if __name__ == '__main__':
    sys.exit(main())
