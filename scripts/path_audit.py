"""E164: polarity-aware widest excitatory chains from the diacetyl sensors to RMDR's inhibitory partners.

The E162 scan scaled every edge of the shortest diacetyl routes to RIS and RIVR, which include both signs. Here, for each target cell, the excitatory chain (edges whose model reversal is above the excitatory
class limit) from AWA* with the largest bottleneck conductance within a few hops is found, with its edge weights at the E146 best parameters, so that a chain of edges that all push the same way can be scaled.
Weights are the effective chemical conductances (nS) of the model; paths may use any existing edge, none can be created. Nothing is simulated or fitted.
"""
import argparse
import json
from pathlib import Path
import sys

import numpy as np

EXC_MV = -40.
SOURCES = ('AWA',)
TARGETS = ('RIVR', 'RIS', 'RMDL', 'RMFL', 'URXR', 'IL2L', 'RMDR')


def widest_paths(weights, excitatory, sources, max_hops=4):
    """Widest-bottleneck excitatory path from the source set to every cell: weights [post, pre], excitatory [post, pre] bool.
    Returns a list per cell of dict(width, hops, path) (path = cell indices from a source to the cell), or None if unreachable within max_hops."""
    w = np.where((np.asarray(weights, float) > 0) & np.asarray(excitatory, bool), np.asarray(weights, float), 0.)
    n = w.shape[0]
    cur = np.zeros(n)
    cur[list(sources)] = np.inf
    layers, preds = [cur], [None]
    for _ in range(max_hops):
        cand = np.minimum(cur[None, :], w)
        preds.append(cand.argmax(axis=1))
        cur = cand.max(axis=1)
        layers.append(cur)
    out = []
    for t in range(n):
        widths = [layers[k][t] for k in range(1, max_hops + 1)]
        if t in sources or max(widths) <= 0:
            out.append(None)
            continue
        k = 1 + int(np.argmax(widths))
        path, node = [t], t
        for j in range(k, 0, -1):
            node = int(preds[j][node])
            path.append(node)
        out.append(dict(width=float(widths[k - 1]), hops=k, path=path[::-1]))
    return out


def describe(path, weights, ids):
    return dict(names=[ids[i] for i in path], edge_weights_nS=[float(weights[b, a]) for a, b in zip(path[:-1], path[1:])])


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--run-dir', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--max-hops', type=int, default=4)
    a = p.parse_args()
    from scripts import benchmark_gpu_rollout as bg
    from r_elegans.brain.conductance_network import network_synapses
    env = bg.setup(a.run_dir)
    ids = list(env['masks']['ids'])
    fixed, config = env['run_ctx']['fixed'], env['run_ctx']['config']
    chemical = np.asarray(network_synapses(env['params0'], fixed, config)[0])
    rev = np.asarray(fixed.synapse_reversal_mV)
    rev = rev if rev.ndim == 2 else np.broadcast_to(rev[None, :], chemical.shape)
    sources = [i for i, n in enumerate(ids) if n.startswith(SOURCES)]
    paths = widest_paths(chemical, rev > EXC_MV, sources, a.max_hops)
    out = {}
    for name in TARGETS:
        t = ids.index(name)
        r = paths[t]
        out[name] = None if r is None else dict(width_nS=r['width'], hops=r['hops'], **describe(r['path'], chemical, ids))
        print(name, 'unreachable' if r is None else json.dumps(out[name]), flush=True)
    a.out.write_text(json.dumps(out, indent=1))
    return 0


if __name__ == '__main__':
    sys.exit(main())
