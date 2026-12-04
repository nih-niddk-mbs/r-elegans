"""E158: which state variables distinguish the rest fixed point from the running cycle?

Per floating leaf of the reduced state (E155 definition: time, position, heading excluded): the number of elements, the distance between the rest state and the cycle centroid, the share of the total squared distance,
the mean distance from rest to each of the 8 phase states, and the spread across phases (cycle oscillation inside the leaf). Large share with small spread = a slow variable that sits at a different value on the cycle;
large spread = a fast oscillating variable. Reads attractor_states.npz and cycle_phases.npz; nothing is simulated.
"""
import argparse
import json
from pathlib import Path
import sys

import numpy as np

from scripts import attractor_probe as ap
from scripts import gradient_fit as gf


def leaf_table(segments, R, Cs):
    """One row per leaf: size, distance rest -> centroid, share of squared distance, mean rest -> phase distance, rms spread across phases, spread / distance."""
    Cs = np.asarray(Cs)
    c = Cs.mean(axis=0)
    total = float(np.sum((c - R)**2)) + 1e-300
    rows = []
    for name, a, b in segments:
        dist = float(np.linalg.norm(c[a:b] - R[a:b]))
        spread = float(np.sqrt(np.mean(np.sum((Cs[:, a:b] - c[a:b])**2, axis=1))))
        rows.append(dict(leaf=name, size=b - a, distance=dist, share=dist**2/total, mean_phase_distance=float(np.mean(np.linalg.norm(Cs[:, a:b] - R[a:b], axis=1))), phase_spread=spread,
                         spread_over_distance=spread/(dist + 1e-300), max_abs_shift=float(np.max(np.abs(c[a:b] - R[a:b]))) if b > a else 0.))
    return sorted(rows, key=lambda r: -r['share'])


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--run-dir', type=Path, required=True)
    p.add_argument('--attractor-dir', type=Path, required=True)
    p.add_argument('--top', type=int, default=20)
    a = p.parse_args()
    from scripts import benchmark_gpu_rollout as bg
    env = bg.setup(a.run_dir)
    template = env['run'].start_state()
    d = a.attractor_dir
    rest = gf.load_states(d/'attractor_states.npz', template, names=('rest',))[0]['rest']
    phases = gf.load_states(d/'cycle_phases.npz', template, names=tuple(f'ph{k}' for k in range(ap.PHASES)))[0]
    split = ap.float_split(rest)
    R = np.asarray(split.pack(rest))
    Cs = [np.asarray(split.pack(phases[f'ph{k}'])) for k in range(ap.PHASES)]
    rows = leaf_table(split.segments, R, Cs)
    (d/'state_difference.json').write_text(json.dumps(rows, indent=1))
    print('dimension', split.n, 'leaves', len(rows))
    for r in rows[:a.top]:
        print('%-52s n=%5d dist=%9.3g share=%6.3f spread/dist=%7.3f maxshift=%9.3g' % (r['leaf'][:52], r['size'], r['distance'], r['share'], r['spread_over_distance'], r['max_abs_shift']))
    return 0


if __name__ == '__main__':
    sys.exit(main())
