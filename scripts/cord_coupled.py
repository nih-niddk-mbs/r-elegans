"""E223: the titrated cord cells inside the network (synapses on), head silenced and intact.

The per-cell channel log-scales of E222 (best of the two shards per cell: longest validated run, then more oscillating steps, then smaller mean |z|) are added to the density part of the parent's joint-fit vector; chemical edges and gap junctions are those of the parent, scaled by the
E215 coordinates gap_BI (B-interneuron gap junctions, including AVB-B), blk_BI (chemical input to B cells from interneurons) and prop_B (B-bend gain); a control candidate (titrate = 0: the parent's cord densities, all coordinates 1) is included. Two preparations, one batch each:
the head circuit silenced as in E215, and the intact head. 50 s from the saved gait state, windows 30-40 and 40-50 s; per candidate the body rhythm (band 0.5-4 Hz: peak frequency, power, flux/power = phase lag between neighbouring joints, peak-to-peak) and the number of body motor cells with a voltage range above 5 mV.
Read-only; nothing is fitted. The titration is an imposed, literature-motivated construction (E222).
"""
import argparse
import json
from pathlib import Path
import sys

import numpy as np

from scripts import benchmark_gpu_rollout as bg
from scripts import cord_evolve as ce
from scripts import cord_titrate as ctt

GRID = [dict(gap_BI=g, blk_BI=b, prop_B=p) for g in (1., 4., 16.) for b in (1., 4., 16.) for p in (1., 30.)]


def select_best(tables):
    """{cell id: (z, run, validated steps)}: over the shard tables the entry with the longest validated run, then the most validated steps, then the smaller mean |z|."""
    best = {}
    for table in tables:
        for name, t in table.items():
            key = (t['run'], sum(t['validated_steps']), -float(np.mean(np.abs(t['z']))))
            if name not in best or key > best[name][0]:
                best[name] = (key, np.array(t['z'], float), t['run'], int(sum(t['validated_steps'])))
    return {n: (z, run, n_steps) for n, (_, z, run, n_steps) in best.items()}


class TitratedLayout(ce.CordLayout):
    """CordLayout whose vector also carries the per-cell titration (scaled by values['titrate'], default 1) in the density part."""

    def __init__(self, masks, ids_z):
        super().__init__(masks)
        ids = list(masks['ids'])
        names = list(ids_z)
        cells = [ids.index(n) for n in names]
        index = ctt.entry_index(masks, cells)
        self.titration = np.zeros(int(np.asarray(masks['channels']).sum()))
        self.titration[index] = np.stack([ids_z[n][0] for n in names])

    def vector(self, v):
        out = super().vector(v)
        out[:len(self.titration)] += v.get('titrate', 1.)*self.titration
        return out


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--run-dir', type=Path, required=True)
    p.add_argument('--titration-dir', type=Path, required=True)
    p.add_argument('--out-dir', type=Path, required=True)
    a = p.parse_args()
    a.out_dir.mkdir(parents=True, exist_ok=True)
    tables = [json.loads(path.read_text()) for path in sorted(a.titration_dir.glob('titration-s*.json'))]
    best = select_best(tables)
    env = bg.setup(a.run_dir)
    layout = TitratedLayout(env['masks'], {n: v for n, v in best.items() if v[1] >= 3})
    print('titration tables %d; cells with a validated run of at least 3 steps: %d of %d (the others keep the parent densities); head cells %d, body motor cells %d' % (
        len(tables), sum(1 for v in best.values() if v[1] >= 3), len(best), int((layout.group == 2).sum()), int((layout.group == 3).sum())), flush=True)
    grid = [dict(ce.neutral(), titrate=0.)] + [dict(ce.neutral(), **g) for g in GRID]
    out = {}
    for silence in (True, False):
        run, chunk = ce.make_run(env, layout, silence)
        rows = ce.evaluate(env, run, chunk, layout, grid, 50., ce.SEARCH_WINDOWS, size=len(grid))
        print('== head %s' % ('silenced' if silence else 'intact'), flush=True)
        for r in rows:
            v = r['values']
            print('titrate %d gap_BI %2.0f blk_BI %2.0f prop_B %2.0f | %s' % (int(v.get('titrate', 1.)), v['gap_BI'], v['blk_BI'], v['prop_B'], ce.describe_row(r)), flush=True)
        ok = [r for r in rows if r['values'].get('titrate', 1.) and all(w['summary'] and w['summary']['band_power'] > 1e-6 for w in r['windows'])]
        cells = [r for r in rows if r['values'].get('titrate', 1.) and all(w['n_b_v5'] >= 20 for w in r['windows'])]
        print('   titrated candidates with body power above 1e-6 in both windows: %d of %d; with at least 20 body motor cells above 5 mV in both windows: %d' % (len(ok), len(rows) - 1, len(cells)), flush=True)
        out['silenced' if silence else 'intact'] = rows
    (a.out_dir/'coupled.json').write_text(json.dumps(out))
    return 0


if __name__ == '__main__':
    sys.exit(main())
