"""E201: how broad is the neural activity of gait networks? A survey of sloppy-subspace perturbations of the parent network (the E134 sampling grid) in a 40 s gait run without cues.

E200: in the E198 traces (parent E146 best on the E134 base) only about 20 of 302 neurons change voltage by more than 5 mV and one or two cells carry the calcium-indicator image. E134 found that 2,364 random perturbations of edge strengths and
non-RMD channel densities (sigma 0.02-0.05 on edges, 0.0-0.1 on densities, in log units) all keep the rhythm. Question: do the gait-passing members of that family differ in how many neurons move, or is the narrow activity the same
in all of them? Each sample is the parent network (no peptide proxy, no cue) perturbed by `gait_ensemble.sample_offsets` (the same noise model, applied to the parent, not the exact E134 samples) and run for 40 s from the saved gait
state. Per sample: the gait flag of window 30-40 s (the H1.2 window criteria: frequency 1.62-1.98 Hz in all regions, amplitude floors, interpeak gap at most 1 s) and, over 20-40 s, the number of neurons whose voltage range exceeds
1, 5 and 20 mV, the number whose calcium-indicator range exceeds 0.01 and 0.05, and the participation ratios (sum r)^2 / sum r^2 of the voltage and indicator ranges (an effective number of active cells that needs no threshold).
Forward runs; nothing is fitted. `--summary` collects the rows. `--gain-scan` (E202) instead multiplies all chemical edge strengths and all gap conductances of the parent by a grid of scales.
"""
import argparse
from dataclasses import dataclass
import json
from pathlib import Path
import sys

import numpy as np

from r_elegans import behavior_control as bc

SECONDS = 40.
WINDOW = (20., 40.)
BATCH = 64


@dataclass(frozen=True)
class GaitWindow(bc.ControlProtocol):
    """40 s without cues; one active window 30-40 s (the dummy rest window only keeps behavior_control.metrics defined)."""
    sham: bool = True

    @property
    def duration(self):
        return SECONDS

    def events(self):
        return []

    def windows(self):
        return [(30., 40.)], [(30., 39.)]


def sample_tasks(per_pair, grid):
    """The parent first, then per_pair samples of every (sigma_edges, sigma_dens) pair of the E134 grid, index-major, with the E134 seed convention."""
    tasks = [dict(id='parent', pair=None, seed=None, sigma_edges=0., sigma_dens=0.)]
    for index in range(per_pair):
        for pair, (se, sd) in enumerate(grid):
            tasks.append(dict(id='sample__%d__%04d' % (pair, index), pair=pair, seed=pair*100000 + index, sigma_edges=se, sigma_dens=sd))
    return tasks


def gain_tasks(chem_scales, gap_scales):
    """The parent first, then every (chemical scale, gap scale) pair: all chemical edge strengths and all gap conductances multiplied by the scale (the channel densities and sensory gains are unchanged)."""
    tasks = [dict(id='parent', pair=None, seed=None, sigma_edges=0., sigma_dens=0., chem_scale=1., gap_scale=1.)]
    for c in chem_scales:
        for g in gap_scales:
            if (c, g) != (1., 1.):
                tasks.append(dict(id='gain__c%g__g%g' % (c, g), pair=None, seed=None, sigma_edges=0., sigma_dens=0., chem_scale=float(c), gap_scale=float(g)))
    return tasks


def gain_vector(masks, chem_scale, gap_scale):
    """Joint-fit offset vector [channel densities | chemical edges | gap junctions] with log(chem_scale) on every chemical edge and log(gap_scale) on every gap pair."""
    n_dens = int(np.nonzero(masks['channels'])[0].size)
    n_chem = int(np.asarray(masks['chemical']).sum())
    n_gap = int(np.triu(np.asarray(masks['gap']), 1).sum())
    return np.concatenate([np.zeros(n_dens), np.full(n_chem, np.log(chem_scale)), np.full(n_gap, np.log(gap_scale))])


def participation_ratio(r):
    r = np.asarray(r, float)
    return float(r.sum()**2/max(float((r**2).sum()), 1e-30))


def breadth_metrics(v_range, i_range, ids, top=5):
    """Counts above thresholds, participation ratios and the most active cells of one run; ranges are [cells]."""
    order = np.argsort(-np.asarray(i_range))[:top]
    return dict(n_v1=int((v_range > 1).sum()), n_v5=int((v_range > 5).sum()), n_v20=int((v_range > 20).sum()), n_i001=int((i_range > .01).sum()), n_i005=int((i_range > .05).sum()),
                pr_v=participation_ratio(v_range), pr_i=participation_ratio(i_range), top_indicator=[[ids[i], float(i_range[i])] for i in order])


def survey_chunk(step):
    """Batched chunk: joint angles, position and heading per step, and per-cell voltage and indicator minimum and maximum over the chunk."""
    import jax
    from scripts import gradient_fit as gf

    def chunk(state, params, gains):
        def body(s, _):
            s, o = step(s, params, gains)
            return s, (o[1], o[6], o[7], o[2], o[0])
        s, (q, pos, head, v, ind) = jax.lax.scan(body, state, None, length=gf.CHUNK)
        return s, (q, pos, head, v.min(axis=0), v.max(axis=0), ind.min(axis=0), ind.max(axis=0))
    return jax.jit(jax.vmap(chunk))


def task_vector(env, task):
    """Joint-fit offset vector of a task (empty: the parent unchanged)."""
    if 'chem_scale' in task:
        return gain_vector(env['masks'], task['chem_scale'], task['gap_scale']) if (task['chem_scale'], task['gap_scale']) != (1., 1.) else np.zeros(0)
    if task['seed'] is None:
        return np.zeros(0)
    from scripts import gait_ensemble as ge
    return ge.sample_offsets(env['masks'], task['sigma_edges'], task['sigma_dens'], task['seed'])


def run_batch(env, run, chunk, tasks, ids, protocol):
    import jax.numpy as jnp
    from scripts import benchmark_gpu_rollout as bg
    from scripts import gradient_fit as gf
    n = len(tasks)
    vecs = [task_vector(env, t) for t in tasks]
    plist = [env['apply'](env['params0'], v, env['jspec']) if len(v) else env['params0'] for v in vecs]
    params = bg.stack_trees(plist)
    state = bg.broadcast_tree(run.start_state(), n)
    gains = jnp.broadcast_to(jnp.asarray(env['gains']), (n, 3))
    parts = []
    for _ in range(int(round(SECONDS/(gf.CHUNK*gf.DT)))):
        state, o = chunk(state, params, gains)
        parts.append([np.asarray(x) for x in o])
    q, pos, head = (np.concatenate([p[i] for p in parts], axis=1) for i in range(3))
    first = int(round(WINDOW[0]/(gf.CHUNK*gf.DT)))
    vmin, vmax, imin, imax = (np.stack([p[i] for p in parts[first:]], axis=1) for i in range(3, 7))
    v_range = vmax.max(axis=1) - vmin.min(axis=1)
    i_range = imax.max(axis=1) - imin.min(axis=1)
    t = (np.arange(q.shape[1]) + 1)*gf.DT
    rows = []
    for i, task in enumerate(tasks):
        row = dict(task)
        try:
            m = bc.metrics(dict(dense_time_s=t, dense_joints=q[i], dense_position=pos[i], dense_heading=head[i]), protocol)
            w = m['on'][0]
            row.update(gait=bool(w['passed']), frequency_hz=w['frequency_hz'], gap_s=max(w['maximum_interpeak_gap_s']), amplitudes=list(map(float, w['amplitudes'])))
        except ValueError as e:
            row.update(gait=False, error=str(e))
        row.update(breadth_metrics(v_range[i], i_range[i], ids))
        rows.append(row)
    return rows


def load_rows(out_dir):
    rows = []
    for path in sorted(Path(out_dir).glob('breadth-s*-b*.jsonl')):
        rows.extend(json.loads(line) for line in path.read_text().splitlines() if line.strip())
    return rows


def quantiles(x):
    return [float(v) for v in np.percentile(x, [0, 10, 50, 90, 100])] if len(x) else None


def summarize(rows):
    """Counts and spreads of the breadth measures over all samples and over the gait-passing ones, per noise pair, and the broadest gait-passing samples."""
    out = dict(n=len(rows), n_gait=sum(1 for r in rows if r['gait']), parent=next((r for r in rows if r['id'] == 'parent'), None), per_pair={})
    for key in ('n_v5', 'n_v20', 'n_i001', 'pr_v', 'pr_i'):
        out[key] = quantiles([r[key] for r in rows if r['gait'] and r['id'] != 'parent'])
    for pair in sorted({r['pair'] for r in rows if r['pair'] is not None}):
        rs = [r for r in rows if r['pair'] == pair]
        out['per_pair'][pair] = dict(sigma_edges=rs[0]['sigma_edges'], sigma_dens=rs[0]['sigma_dens'], n=len(rs), gait=sum(1 for r in rs if r['gait']), n_v5=quantiles([r['n_v5'] for r in rs if r['gait']]))
    out['broadest'] = sorted((r for r in rows if r['gait'] and r['id'] != 'parent'), key=lambda r: (-r['n_v5'], -r['pr_v']))[:8]
    return out


def print_gain_table(rows):
    """One line per (chemical scale, gap scale): gait flag, largest regional frequency, breadth counts and participation ratios."""
    print('chemical x gap | gait window | max Hz | gap s | neurons above 1/5/20 mV | indicator above 0.01/0.05 | PR voltage / indicator | top indicator cells')
    for r in sorted(rows, key=lambda r: (r['chem_scale'], r['gap_scale'])):
        f = [x for x in (r.get('frequency_hz') or []) if x is not None]
        print('%5g x %-4g | %-5s | %s | %s | %d/%d/%d | %d/%d | %.1f / %.1f | %s' % (
            r['chem_scale'], r['gap_scale'], 'pass' if r['gait'] else 'FAIL', '%.2f' % max(f) if f else '  - ', '%.2f' % r['gap_s'] if 'gap_s' in r else '  - ', r['n_v1'], r['n_v5'], r['n_v20'], r['n_i001'], r['n_i005'],
            r['pr_v'], r['pr_i'], ' '.join('%s %.2f' % (c, v) for c, v in r['top_indicator'][:3])))


def print_summary(out_dir):
    rows = load_rows(out_dir)
    if rows and 'chem_scale' in rows[0]:
        print_gain_table(rows)
        return
    s = summarize(rows)
    fmt = lambda x, f='%.1f': 'none' if x is None else ' '.join(f % v for v in x)
    print('%d samples; gait window 30-40 s passes in %d' % (s['n'], s['n_gait']))
    p = s['parent']
    if p:
        print('parent: gait %s, neurons with voltage range above 1/5/20 mV %d/%d/%d, indicator range above 0.01/0.05 %d/%d, participation ratios voltage %.1f indicator %.1f, top indicator %s' % (
            p['gait'], p['n_v1'], p['n_v5'], p['n_v20'], p['n_i001'], p['n_i005'], p['pr_v'], p['pr_i'], p['top_indicator'][:3]))
    print('gait-passing samples (min 10%% median 90%% max): neurons above 5 mV %s | above 20 mV %s | indicator above 0.01 %s | participation ratio voltage %s indicator %s' % (
        fmt(s['n_v5'], '%.0f'), fmt(s['n_v20'], '%.0f'), fmt(s['n_i001'], '%.0f'), fmt(s['pr_v']), fmt(s['pr_i'])))
    for pair, d in s['per_pair'].items():
        print('  noise pair %d (edges %.2f, densities %.2f): %d samples, %d pass the gait window; neurons above 5 mV %s' % (pair, d['sigma_edges'], d['sigma_dens'], d['n'], d['gait'], fmt(d['n_v5'], '%.0f')))
    print('broadest gait-passing samples:')
    for r in s['broadest']:
        print('  %s: above 5 mV %d, above 20 mV %d, indicator above 0.01 %d, PR voltage %.1f indicator %.1f, %.2f Hz max gap %.2f s, top %s' % (
            r['id'], r['n_v5'], r['n_v20'], r['n_i001'], r['pr_v'], r['pr_i'], max(f for f in r['frequency_hz'] if f is not None) if any(f is not None for f in r['frequency_hz']) else float('nan'), r['gap_s'], r['top_indicator'][:3]))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--run-dir', type=Path, required=True)
    p.add_argument('--out-dir', type=Path, required=True)
    p.add_argument('--per-pair', type=int, default=128, help='samples per noise pair (5 pairs); E134 used about 473')
    p.add_argument('--shard', type=int, default=0)
    p.add_argument('--shards', type=int, default=1)
    p.add_argument('--summary', action='store_true')
    p.add_argument('--gain-scan', action='store_true', help='instead of noise samples: multiply all chemical edges by each of --chem-scales and all gap junctions by each of --gap-scales (one batch)')
    p.add_argument('--chem-scales', default='1,2,4,8,16,32,64')
    p.add_argument('--gap-scales', default='1,2,4,8')
    a = p.parse_args()
    a.out_dir.mkdir(parents=True, exist_ok=True)
    if a.summary:
        print_summary(a.out_dir)
        return 0
    from r_elegans import behavior_control
    from scripts import behavior_scoreboard as sb
    from scripts import benchmark_gpu_rollout as bg
    from scripts import gait_ensemble as ge
    env = bg.setup(a.run_dir)
    ids = list(env['masks']['ids'])
    protocol = GaitWindow()
    run = sb.make_run(dict(env['run_ctx'], world=behavior_control.bath_schedule(protocol)), .002, .1, 0., False)
    chunk = survey_chunk(run.liquid_step)
    if a.gain_scan:
        tasks = gain_tasks([float(x) for x in a.chem_scales.split(',')], [float(x) for x in a.gap_scales.split(',')])
    else:
        tasks = sample_tasks(a.per_pair, ge.SAMPLING_GRID)
    batches = [tasks[i:i + BATCH] for i in range(0, len(tasks), BATCH)]
    for b, batch in enumerate(batches):
        path = a.out_dir/('breadth-s%d-b%04d.jsonl' % (a.shard, b))
        if b % a.shards != a.shard or path.exists():
            continue
        padded = batch + [batch[-1]]*(BATCH - len(batch))
        rows = run_batch(env, run, chunk, padded, ids, protocol)[:len(batch)]
        tmp = Path(str(path) + '.tmp')
        tmp.write_text(''.join(json.dumps(r) + '\n' for r in rows))
        tmp.replace(path)
        print('batch %d of %d: %d samples, gait window passes in %d, neurons above 5 mV (median over passers) %s' % (
            b + 1, len(batches), len(rows), sum(r['gait'] for r in rows), np.median([r['n_v5'] for r in rows if r['gait']]) if any(r['gait'] for r in rows) else '-'), flush=True)
    return 0


if __name__ == '__main__':
    sys.exit(main())
