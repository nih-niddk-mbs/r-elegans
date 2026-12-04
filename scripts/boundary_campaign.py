"""E159 campaign: the boundary dissection at scale, sharded over GPUs, plus a summary.

Stages (30-60 s no-cue runs from constructed starts, outcomes as in E155; 8 cycle phases C_k, rest state R):
  decomposition  start = R + a (c - R) + b (C_k - c) on a 9 x 9 grid of a and b in 0..1 (c = cycle centroid)
  transplant     every floating leaf, and the groups brain and non-brain, swapped between R and C_k in both directions (to_running: leaf of C_k put into R; to_rest: leaf of R put into C_k)
  gatetype       every column of every 2-D leaf with a neuron axis (the 35 gate types of the gate array), swapped in both directions
  topk           the k neurons with the largest rest-to-cycle distance (all variables of a neuron: voltage, gates, calcium, indicator), k = 1 .. 128, both directions
  classes        all neurons of one class (name prefix rule) swapped, both directions
  neurons        every single neuron swapped, both directions
summarize merges the shard files and prints the tables. Shards: --shard k/n runs the starts whose index is k mod n.
Nothing is fitted. The reduced state excludes time, position and heading (E155).
"""
import argparse
import json
from pathlib import Path
import re
import sys

import numpy as np

from scripts import attractor_probe as ap
from scripts import boundary_dissection as bd
from scripts import benchmark_gpu_rollout as bg

STAGES = ('decomposition', 'transplant', 'gatetype', 'topk', 'classes', 'neurons')
FINE = tuple(float(x) for x in np.arange(9)/8.)
TOPK = (1, 2, 4, 8, 16, 32, 64, 128)


def neuron_class(name):
    """Class by name prefix: the letters for motor-neuron names of the form letters-digits (DA01, VB11, AS03), else the first three characters (AVAL -> AVA, RMDDL -> RMD, IL1DL -> IL1)."""
    m = re.fullmatch(r'([A-Za-z]{1,2})\d+', name)
    return m.group(1) if m else name[:3]


def neuron_index_lists(split, n):
    """Flat reduced-state indices of every variable that belongs to neuron i, for each leaf with an axis of length n."""
    parts = [[] for _ in range(n)]
    for (name, a, b), shape in zip(split.segments, split.shapes):
        axes = [i for i, s in enumerate(shape) if s == n]
        if not axes:
            continue
        flat = np.arange(a, b).reshape(shape)
        for i in range(n):
            parts[i].append(flat.take(i, axis=axes[0]).ravel())
    return [np.concatenate(p) if p else np.zeros(0, int) for p in parts]


def column_items(split, n):
    items = []
    for (name, a, b), shape in zip(split.segments, split.shapes):
        axes = [i for i, s in enumerate(shape) if s == n]
        if len(shape) != 2 or not axes:
            continue
        other = 1 - axes[0]
        flat = np.arange(a, b).reshape(shape)
        for j in range(shape[other]):
            items.append((f'{name}[col{j}]', flat.take(j, axis=other).ravel()))
    return items


def swap_starts(R, Cs, items):
    """For every item (name, flat indices) and phase: to_running (indices of C_k put into R) and to_rest (indices of R put into C_k)."""
    starts, labels = [], []
    for name, idx in items:
        idx = np.asarray(idx, int)
        for k, C in enumerate(Cs):
            x, y = R.copy(), C.copy()
            x[idx] = C[idx]
            y[idx] = R[idx]
            starts.extend([x, y])
            labels.extend([[name, k, 'to_running'], [name, k, 'to_rest']])
    return np.stack(starts), labels


def build(stage, split, R, Cs, ids):
    n = len(ids)
    if stage == 'decomposition':
        X, lab = bd.decomposition_starts(R, Cs, FINE, FINE)
        return X, [['dec', k, a, b] for k, a, b in lab]
    if stage == 'transplant':
        items = [(nm, np.arange(a, b)) for nm, a, b in split.segments]
        for g, pred in bd.GROUPS.items():
            idx = [np.arange(a, b) for nm, a, b in split.segments if pred(nm)]
            if idx:
                items.append((f'group:{g}', np.concatenate(idx)))
        return swap_starts(R, Cs, items)
    if stage == 'gatetype':
        return swap_starts(R, Cs, column_items(split, n))
    lists = neuron_index_lists(split, n)
    c = np.mean(Cs, axis=0)
    if stage == 'neurons':
        return swap_starts(R, Cs, [(ids[i], lists[i]) for i in range(n) if len(lists[i])])
    if stage == 'classes':
        groups = {}
        for i, nm in enumerate(ids):
            groups.setdefault(neuron_class(nm), []).append(lists[i])
        return swap_starts(R, Cs, [(f'class:{k}', np.concatenate(v)) for k, v in sorted(groups.items())])
    if stage == 'topk':
        dist = np.array([np.linalg.norm((c - R)[l]) if len(l) else 0. for l in lists])
        order = np.argsort(-dist)
        return swap_starts(R, Cs, [(f'top{k}', np.concatenate([lists[i] for i in order[:k]])) for k in TOPK if k <= n])
    raise ValueError(stage)


def run_stage(env, attractor_dir, stage, seconds, shard, ids):
    rest, split, R, Cs, ref = bd.load(env, attractor_dir)
    X, labels = build(stage, split, R, Cs, ids)
    k, nshards = shard
    sel = [i for i in range(len(X)) if i % nshards == k]
    outcomes, ptps = bd.run_starts(env, rest, split, X[sel], ref, seconds)
    out = [dict(label=labels[i], outcome=o, ptp=float(p)) for i, o, p in zip(sel, outcomes, ptps)]
    Path(attractor_dir, f'dissect_{stage}_{k}of{nshards}.json').write_text(json.dumps(out))
    return out


def merged(attractor_dir, stage):
    rows = []
    for p in sorted(Path(attractor_dir).glob(f'dissect_{stage}_*of*.json')):
        rows.extend(json.loads(p.read_text()))
    return rows


def summarize(attractor_dir):
    out = {}
    rows = merged(attractor_dir, 'decomposition')
    if rows:
        grid = {}
        for r in rows:
            _, k, a, b = r['label']
            grid[(round(a, 3), round(b, 3))] = grid.get((round(a, 3), round(b, 3)), 0) + int(r['outcome'] == 'running')
        out['decomposition'] = [[grid.get((round(a, 3), round(b, 3)), 0) for b in FINE] for a in FINE]
    for stage in ('transplant', 'gatetype', 'topk', 'classes', 'neurons'):
        rows = merged(attractor_dir, stage)
        if rows:
            out[stage] = bd.transplant_table([tuple(r['label']) for r in rows], [r['outcome'] for r in rows])
    return out


def print_summary(out, top=25):
    if 'decomposition' in out:
        print('decomposition: running count of 8 phases; rows a (mean shift) 0..1, columns b (oscillation) 0..1')
        for a, row in zip(FINE, out['decomposition']):
            print('  a=%.3f' % a, row)
    for stage in ('transplant', 'gatetype', 'topk', 'classes', 'neurons'):
        if stage not in out:
            continue
        table = out[stage]
        hits = sorted(((v['to_running'], v['to_rest'], k) for k, v in table.items() if v['to_running'] or v['to_rest']), reverse=True)
        print(f'{stage}: {len(table)} items, {len(hits)} with any success (to_running of 8, to_rest of 8)')
        shown = sorted(table.items()) if stage == 'topk' else [(k, table[k]) for _, _, k in hits[:top]]
        for k, v in shown:
            print('   %-60s to_running=%d to_rest=%d' % (k[:60], v['to_running'], v['to_rest']))


def parse_shard(text):
    k, n = text.split('/')
    return int(k), int(n)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--run-dir', type=Path)
    p.add_argument('--attractor-dir', type=Path, required=True)
    p.add_argument('--stage', choices=list(STAGES) + ['summarize'], required=True)
    p.add_argument('--seconds', type=float, default=60.)
    p.add_argument('--shard', default='0/1')
    a = p.parse_args()
    if a.stage == 'summarize':
        out = summarize(a.attractor_dir)
        (a.attractor_dir/'dissect_summary.json').write_text(json.dumps(out))
        print_summary(out)
        return 0
    env = bg.setup(a.run_dir)
    run_stage(env, a.attractor_dir, a.stage, a.seconds, parse_shard(a.shard), list(env['masks']['ids']))
    return 0


if __name__ == '__main__':
    sys.exit(main())
