"""E203: gait-gated search for broader neural activity: excitability of non-RMD neurons and connections between functional groups.

E200/E201: in the parent gait network only RMDR (and two more cells) move by more than 5 mV; no sloppy-subspace perturbation (E134 noise levels) changes that; most cells sit far below their release threshold and receive about 0.015 nS
of chemical input. This is a CMA-ES over (28 log-scale coordinates, population 64, one island per shard):
  connections  chemical edge strengths scaled per (post group, pre group) block of the four groups sensory S, interneuron I, head motor H, body motor B (16 coordinates, 1/4 to 64; pharyngeal and other cells keep 1),
               all gap junctions by one gain (0.5 to 16)
  excitability density scales of 7 channels (CCA1, EGL36, IRK, KCNL, NCA, SHK1, SHL1) in all non-RMD cells (1/1.43 to 1.43) and one overall density scale per group (S, I, H, B; same range); the densities of RMDL and RMDR are never touched (as in the E134 sloppy-subspace noise)
Each candidate is the parent network (E146 best on the E134 base; no peptide proxy, no cue) run for 50 s from the saved gait state. The gait gate is hard: both active windows 30-40 s and 40-50 s must pass the H1.2 window
criteria (1.62-1.98 Hz in all regions, amplitude floors, interpeak gap at most 1 s). Among gait-passing candidates the fitness rewards breadth: -(min(n_rel, 60)/60 + 0.2 min(n_v5, 100)/100), where n_rel is the number of cells whose
release range exceeds 0.1 and n_v5 the number whose voltage range exceeds 5 mV over 20-50 s (release is monotone in voltage, so its range follows from the voltage extremes). Candidates that fail the gait get 10 - 2 (windows passed) +
0.05 min(total, 20), so the search is pushed into the gait region first. After the time allowance each shard re-runs its best gait-passing candidates for 90 s without a cue (windows 30-40, 68-78, 78-88 s) and records the
result (final validation; it is not cut by the allowance). Start/stop, the other protocol cases and the physical claims are not tested here; nothing in this search qualifies a checkpoint.
`--smoke` runs the unmodified parent and 15 random candidates once and exits with status 2 unless the parent reproduces the E201 values; `--summary` collects the rows.
"""
import argparse
from dataclasses import dataclass
import json
import math
from pathlib import Path
import sys
import time

import numpy as np

from r_elegans import behavior_control as bc
from r_elegans.neuron_groups import classify
from scripts import breadth_survey as bs
from scripts import peptide_evolve as pe
from scripts import peptide_scan as ps

GROUPS = ('S', 'I', 'H', 'B')
CHANNELS = ('CCA1', 'EGL36', 'IRK', 'KCNL', 'NCA', 'SHK1', 'SHL1')
KNOB = 1.43
DIMS = (tuple(('blk_%s%s' % (post, pre), .25, 64.) for post in GROUPS for pre in GROUPS) + (('gap_gain', .5, 16.),)
        + tuple(('dens_' + c, 1./KNOB, KNOB) for c in CHANNELS) + tuple(('exc_' + g, 1./KNOB, KNOB) for g in GROUPS))
PROPRIO_DIMS = (('prop_B', 1., 1000.),)      # multiplier of the body-bend input to the B-type motor neurons (sensory gain index 1); E209
BATCH = 64
WINDOW_START = 20.


@dataclass(frozen=True)
class GaitFull(bc.ControlProtocol):
    """90 s without cues; active windows 30-40, 68-78, 78-88 s (the dummy rest window only keeps behavior_control.metrics defined)."""
    sham: bool = True

    def events(self):
        return []

    def windows(self):
        return [(30., 40.), (68., 78.), (78., 88.)], [(30., 39.)]


@dataclass(frozen=True)
class GaitTwo(bc.ControlProtocol):
    """50 s without cue; active windows 30-40 and 40-50 s."""
    sham: bool = True

    @property
    def duration(self):
        return 50.

    def events(self):
        return []

    def windows(self):
        return [(30., 40.), (40., 50.)], [(30., 39.)]


class Layout:
    """Maps the 28 coordinate values to the joint-fit offset vector [channel densities | chemical edges | gap junctions] of the parent."""

    def __init__(self, masks):
        from scripts import gait_sensitivity as gs
        from scripts import gait_subspace as ss
        ids = list(masks['ids'])
        group = classify(ids)
        ci = np.nonzero(masks['channels'])
        ei = np.nonzero(masks['chemical'])
        rmd = np.zeros(len(ids), bool)
        rmd[ss.rmd_cells(ids)] = True
        names = np.array([gs.CHANNEL_NAMES[c] for c in ci[1]])
        self.n_gap = int(np.triu(np.asarray(masks['gap']), 1).sum())
        self.channel_index = np.array([CHANNELS.index(n) if n in CHANNELS else -1 for n in names])
        self.group_index = np.where(group[ci[0]] < 4, group[ci[0]], -1)
        self.free = ~rmd[ci[0]]
        post, pre = group[ei[0]], group[ei[1]]
        self.block = np.where((post < 4) & (pre < 4), post*4 + pre, 16)
        self.group = group

    def vector(self, values):
        dens = np.zeros(len(self.channel_index))
        chan = np.array([math.log(values['dens_' + c]) for c in CHANNELS] + [0.])
        grp = np.array([math.log(values['exc_' + g]) for g in GROUPS] + [0.])
        dens = np.where(self.free, chan[self.channel_index] + grp[self.group_index], 0.)
        blocks = np.array([math.log(values['blk_%s%s' % (post, pre)]) for post in GROUPS for pre in GROUPS] + [0.])
        return np.concatenate([dens, blocks[self.block], np.full(self.n_gap, math.log(values['gap_gain']))])


def fitness(flags, total, n_rel, n_v5):
    """Lower is better: breadth reward for gait-passing candidates, a graded penalty otherwise."""
    if flags is not None and all(flags):
        return -(min(n_rel, 60)/60. + .2*min(n_v5, 100)/100.)
    passed = sum(flags) if flags is not None else 0
    return 10. - 2.*passed + .05*min(total if total is not None else 20., 20.)


def wave_lag(q, dt, active_fraction=.25):
    """Mean phase difference (rad) between neighbouring active joints at the dominant body frequency, and the number of active joints; joint index 10 is the head end. Positive = the phase increases with the
    joint index, i.e. the wave travels from the head towards the tail (forward locomotion); near zero = a standing wave."""
    x = np.asarray(q, float)
    x = x - x.mean(axis=0)
    spec = np.fft.rfft(x, axis=0)
    k = int(np.argmax(np.abs(spec[1:]).sum(axis=1))) + 1
    amp, phase = np.abs(spec[k]), np.angle(spec[k])
    idx = np.flatnonzero(amp > active_fraction*amp.max())
    if len(idx) < 2:
        return 0., len(idx)
    return float(np.angle(np.exp(1j*np.diff(phase[idx]))).mean()), int(len(idx))


FLUX_TARGET = .0125     # rad^2: amplitude 0.15 rad with a one-wavelength head-to-tail wave (about 0.57 rad per joint) gives 0.15^2 sin(0.57)


def wave_flux(q, dt):
    """Forward wave flux (rad^2) and mean amplitude (rad) of the joint oscillation at the dominant body frequency: the mean over neighbouring joint pairs of a_j a_(j+1) sin(phase_(j+1) - phase_j).
    Positive = head-to-tail wave (as in `wave_lag`); a standing wave gives about 0; about 0.54 amplitude^2 for one wavelength on the body."""
    x = np.asarray(q, float)
    x = x - x.mean(axis=0)
    spec = np.fft.rfft(x, axis=0)
    k = int(np.argmax(np.abs(spec[1:]).sum(axis=1))) + 1
    z = spec[k]*2./len(x)
    return float(np.imag(np.conj(z[:-1])*z[1:]).mean()), float(np.abs(z).mean())


def wave_fitness(flags, total, fluxes):
    """Lower is better: among gait-passing candidates minus the weaker window's wave flux relative to FLUX_TARGET (clipped to -1..2); failures as in `fitness`."""
    if flags is not None and all(flags):
        return -float(np.clip(min(fluxes)/FLUX_TARGET, -1., 2.))
    return fitness(flags, total, 0, 0)


def release_range(vmin, vmax, threshold, slope):
    """Range of release = sigmoid((V - threshold)/slope) between the voltage extremes (monotone in V)."""
    f = lambda v: 1./(1. + np.exp(-(v - threshold)/slope))
    return f(vmax) - f(vmin)


def evaluate(env, run, chunk, protocol, layout, values_list, size=BATCH, objective='breadth'):
    """Rows (gait flags, breadth and wave measures, the most active cells, fitness) of the candidates, run in one batch padded to `size`; objective 'wave' ranks gait-passers by forward wave flux."""
    import jax.numpy as jnp
    from scripts import benchmark_gpu_rollout as bg
    from scripts import gradient_fit as gf
    ids = list(env['masks']['ids'])
    padded = list(values_list) + [values_list[-1]]*(size - len(values_list))
    params = bg.stack_trees([env['apply'](env['params0'], layout.vector(v), env['jspec']) for v in padded])
    state = bg.broadcast_tree(run.start_state(), size)
    gains = np.tile(np.asarray(env['gains'], dtype=float), (size, 1))
    gains[:, 1] *= [v.get('prop_B', 1.) for v in padded]
    gains = jnp.asarray(gains)
    parts = []
    for _ in range(int(round(protocol.duration/(gf.CHUNK*gf.DT)))):
        state, o = chunk(state, params, gains)
        parts.append([np.asarray(x) for x in o])
    q, pos, head = (np.concatenate([p[i] for p in parts], axis=1) for i in range(3))
    first = int(round(WINDOW_START/(gf.CHUNK*gf.DT)))
    vmin = np.stack([p[3] for p in parts[first:]], axis=1).min(axis=1)
    vmax = np.stack([p[4] for p in parts[first:]], axis=1).max(axis=1)
    fixed = env['run_ctx']['fixed']
    rel = release_range(vmin, vmax, np.asarray(fixed.release_threshold_mV), np.asarray(fixed.release_slope_mV))
    t = (np.arange(q.shape[1]) + 1)*gf.DT
    rows = []
    for i in range(len(values_list)):
        row = dict(values=values_list[i], n_rel=int((rel[i] > .1).sum()), n_v5=int(((vmax[i] - vmin[i]) > 5).sum()), pr_v=bs.participation_ratio(vmax[i] - vmin[i]),
                   top_cells=[[ids[c], round(float(rel[i][c]), 3), round(float(vmax[i][c] - vmin[i][c]), 1)] for c in np.argsort(-rel[i])[:12] if rel[i][c] > .02])
        try:
            m = bc.metrics(dict(dense_time_s=t, dense_joints=q[i], dense_position=pos[i], dense_heading=head[i]), protocol)
            row.update(flags=[bool(w['passed']) for w in m['on']], total=float(m['total']), frequency_hz=[w['frequency_hz'] for w in m['on']], gap_s=[max(w['maximum_interpeak_gap_s']) for w in m['on']])
            a, b = protocol.windows()[0][-1]
            lag, n_joints = wave_lag(q[i][(t >= a) & (t < b)], gf.DT)
            row.update(speed_bl_s=m['on'][-1]['propulsion'].get('speed_BL_s'), lag_rad=lag, n_wave_joints=n_joints)
            flux = [wave_flux(q[i][(t >= a) & (t < b)], gf.DT) for a, b in protocol.windows()[0]]
            row.update(flux=[f for f, _ in flux], amp_rad=[x for _, x in flux])
        except ValueError as e:
            row.update(flags=None, total=None, error=str(e))
        row['fitness'] = (wave_fitness(row['flags'], row['total'], row.get('flux', [0.])) if objective == 'wave'
                          else fitness(row['flags'], row['total'], row['n_rel'], row['n_v5']))
        rows.append(row)
    return rows


def make_run(env, protocol):
    from r_elegans import behavior_control
    from scripts import behavior_scoreboard as sb
    run = sb.make_run(dict(env['run_ctx'], world=behavior_control.bath_schedule(protocol)), .002, .1, 0., False)
    return run, bs.survey_chunk(run.liquid_step)


def neutral(dims=DIMS):
    return {name: 1. for name, _, _ in dims}


def smoke(env, layout, seed):
    protocol = GaitTwo()
    run, chunk = make_run(env, protocol)
    rng = np.random.default_rng(seed)
    vals = [neutral()] + [ps.decode(rng.random(len(DIMS)), DIMS) for _ in range(15)]
    rows = evaluate(env, run, chunk, protocol, layout, vals)
    for i, r in enumerate(rows):
        print('%-8s flags %s n_rel %3d n_v5 %3d PR_v %5.1f fitness %7.3f' % ('parent' if i == 0 else 'random%d' % i, r['flags'], r['n_rel'], r['n_v5'], r['pr_v'], r['fitness']), flush=True)
    p = rows[0]
    ok = p['flags'] == [True, True] and 2 <= p['n_v5'] <= 5 and 2 <= p['n_rel'] <= 8
    print('SMOKE %s: the unmodified parent %s the E201 values (gait passes, 3 neurons above 5 mV)' % ('OK' if ok else 'FAILED', 'reproduces' if ok else 'does NOT reproduce'))
    return 0 if ok else 2


def start_mean(shard, dims=DIMS):
    """Unit-cube start: shard 0 at the parent, other shards at stronger coupling (block scales 8, gap gain 2); with the proprioceptive coordinate every shard starts at multiplier 10."""
    vals = neutral(dims)
    if shard % 2:
        vals.update({n: 8. for n, _, _ in dims if n.startswith('blk_')}, gap_gain=2.)
    if 'prop_B' in vals:
        vals['prop_B'] = 10.
    return np.array(ps.encode(vals, dims))


def evolve(env, layout, a):
    protocol = GaitTwo()
    dims = DIMS + PROPRIO_DIMS if a.proprio else DIMS
    run, chunk = make_run(env, protocol)
    state_path = a.out_dir/('evo-s%d.json' % a.shard)
    if state_path.exists():
        st = json.loads(state_path.read_text())
        cma = pe.CMA.from_dict(st['cma'])
    else:
        st = dict(elapsed=0., gen=0, best=1e9)
        cma = pe.CMA(start_mean(a.shard, dims), a.sigma0, BATCH)
    budget = a.hours*3600.
    while st['elapsed'] < budget:
        t0 = time.time()
        rng = np.random.default_rng([a.seed, a.shard, st['gen']])
        x = np.clip(cma.ask(rng), 0., 1.)
        vals = [ps.decode(u, dims) for u in x]
        rows = evaluate(env, run, chunk, protocol, layout, vals, objective=a.objective)
        for i, r in enumerate(rows):
            r.update(id='e%dg%03di%02d' % (a.shard, st['gen'], i), shard=a.shard, gen=st['gen'])
        ps.write_lines(a.out_dir/('evo-s%d-g%04d.jsonl' % (a.shard, st['gen'])), rows)
        f = np.array([r['fitness'] for r in rows])
        cma.tell(x, f)
        passers = [r for r in rows if r['flags'] is not None and all(r['flags'])]
        st.update(best=float(min(st['best'], f.min())), gen=st['gen'] + 1, elapsed=st['elapsed'] + time.time() - t0)
        print('shard %d gen %d %.0fs (elapsed %.2f h): best %.3f, gait passers %d, max n_rel among passers %s, max weaker-window flux %s rad^2 (target %.4f), sigma %.3f' % (
            a.shard, st['gen'] - 1, time.time() - t0, st['elapsed']/3600., st['best'], len(passers), max([r['n_rel'] for r in passers]) if passers else '-',
            '%.5f' % max(min(r['flux']) for r in passers) if passers else '-', FLUX_TARGET, cma.sigma), flush=True)
        st['cma'] = cma.to_dict()
        state_path.write_text(json.dumps(st))
    final_validation(env, layout, a)


def final_validation(env, layout, a, count=32):
    """The best gait-passing candidates of this shard re-run for 90 s without a cue (3 active windows); written to final-s<k>.json."""
    rows = [r for r in ps.load_rows(a.out_dir, 'evo-s%d-g*.jsonl' % a.shard) if r['flags'] is not None and all(r['flags'])]
    top = sorted(rows, key=lambda r: r['fitness'])[:count]
    if not top:
        print('shard %d: no gait-passing candidate for the final validation' % a.shard, flush=True)
        return
    protocol = GaitFull()
    run, chunk = make_run(env, protocol)
    out = evaluate(env, run, chunk, protocol, layout, [r['values'] for r in top], size=count, objective=a.objective)
    for r, o in zip(top, out):
        o.update(id=r['id'], search_fitness=r['fitness'], search_n_rel=r['n_rel'])
    (a.out_dir/('final-s%d.json' % a.shard)).write_text(json.dumps(out))
    print('shard %d final validation (90 s, 3 windows): %d of %d keep the gait in all three windows; n_rel of those: %s' % (
        a.shard, sum(1 for o in out if o['flags'] and all(o['flags'])), len(out), sorted([o['n_rel'] for o in out if o['flags'] and all(o['flags'])], reverse=True)[:10]), flush=True)


def describe(env, layout, a):
    """Re-run the parent and the listed candidate ids for 90 s without a cue and print which cells modulate their release (name, release range, voltage range in mV)."""
    wanted = a.describe.split(',')
    found = {r['id']: r['values'] for r in ps.load_rows(a.out_dir, 'evo-s*-g*.jsonl') if r['id'] in wanted}
    missing = [w for w in wanted if w not in found]
    if missing:
        sys.exit('unknown candidate ids: %s' % missing)
    protocol = GaitFull()
    run, chunk = make_run(env, protocol)
    names = ['parent'] + wanted
    rows = evaluate(env, run, chunk, protocol, layout, [neutral()] + [found[w] for w in wanted], size=16)
    for name, r in zip(names, rows):
        print('== %s: gait windows %s, cells with release range above 0.1: %d, voltage range above 5 mV: %d, participation ratio %.1f' % (name, r['flags'], r['n_rel'], r['n_v5'], r['pr_v']))
        print('   wave: mean phase difference between neighbouring active joints %+.2f rad over %d joints (positive = head-to-tail wave, near 0 = standing wave); forward speed %s BL/s; wave flux %s rad^2, mean joint amplitude %s rad' % (
            r.get('lag_rad', float('nan')), r.get('n_wave_joints', 0), r.get('speed_bl_s'),
            ['%.5f' % f for f in r.get('flux', [])], ['%.3f' % x for x in r.get('amp_rad', [])]))
        print('   ' + ', '.join('%s %.2f/%.0f' % tuple(c) for c in r['top_cells']))
    return 0


def scan_proprio(env, layout):
    """The parent with only the B-type bend-input multiplier changed (64 log-spaced values, 1 to 1000; 50 s, one batch): gait flags, wave flux, amplitude, lag and speed per value."""
    protocol = GaitTwo()
    run, chunk = make_run(env, protocol)
    grid = np.logspace(0., 3., BATCH)
    rows = evaluate(env, run, chunk, protocol, layout, [dict(neutral(), prop_B=float(g)) for g in grid], objective='wave')
    for g, r in zip(grid, rows):
        print('prop_B %7.1f: gait %s, flux %s rad^2, amplitude %s rad, lag %+.2f rad, speed %s BL/s' % (
            g, r['flags'], ['%.5f' % f for f in r.get('flux', [])], ['%.3f' % x for x in r.get('amp_rad', [])], r.get('lag_rad', float('nan')), r.get('speed_bl_s')))
    ok = [r for r in rows if r['flags'] and all(r['flags'])]
    print('SCAN: gait passes for %d of %d values; largest weaker-window flux among them %s rad^2 (target %.4f)' % (
        len(ok), len(rows), '%.5f' % max(min(r['flux']) for r in ok) if ok else '-', FLUX_TARGET))
    return 0


def print_summary(out_dir):
    rows = []
    for path in sorted(Path(out_dir).glob('evo-s*-g*.jsonl')):
        rows.extend(json.loads(line) for line in path.read_text().splitlines() if line.strip())
    passers = [r for r in rows if r['flags'] is not None and all(r['flags'])]
    print('%d candidates in %d generations; gait passes in %d' % (len(rows), len({(r['shard'], r['gen']) for r in rows}), len(passers)))
    if passers:
        n = np.array([r['n_rel'] for r in passers])
        v = np.array([r['n_v5'] for r in passers])
        print('gait-passing candidates: n_rel (cells with release range above 0.1) min/median/90%%/max %d %d %d %d; n_v5 %d %d %d %d; with n_rel >= 10/20/40: %d/%d/%d' % (
            n.min(), np.median(n), np.percentile(n, 90), n.max(), v.min(), np.median(v), np.percentile(v, 90), v.max(), (n >= 10).sum(), (n >= 20).sum(), (n >= 40).sum()))
    for r in sorted(passers, key=lambda r: r['fitness'])[:10]:
        print('%.3f %s n_rel %d n_v5 %d PR_v %.1f gaps %s flux %s amp %s lag %+.2f | %s' % (
            r['fitness'], r['id'], r['n_rel'], r['n_v5'], r['pr_v'], ['%.2f' % g for g in r['gap_s']], ['%.5f' % f for f in r.get('flux', [])],
            ['%.3f' % x for x in r.get('amp_rad', [])], r.get('lag_rad', float('nan')), json.dumps({k: round(x, 3) for k, x in r['values'].items()})))
    for path in sorted(Path(out_dir).glob('final-s*.json')):
        fin = json.loads(path.read_text())
        keep = [o for o in fin if o['flags'] and all(o['flags'])]
        print('%s: %d of %d keep the gait for 90 s; n_rel of the kept: %s; ids %s' % (path.name, len(keep), len(fin), sorted([o['n_rel'] for o in keep], reverse=True)[:10], [o['id'] for o in keep[:5]]))
        for o in sorted(keep, key=lambda o: o['fitness'])[:5]:
            print('   validated %s: flux %s rad^2, amplitude %s rad, lag %+.2f rad, speed %s BL/s, prop_B %s' % (
                o['id'], ['%.5f' % f for f in o.get('flux', [])], ['%.3f' % x for x in o.get('amp_rad', [])], o.get('lag_rad', float('nan')),
                o.get('speed_bl_s'), o['values'].get('prop_B', 1.)))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--run-dir', type=Path, required=True)
    p.add_argument('--out-dir', type=Path, required=True)
    p.add_argument('--hours', type=float, default=2.)
    p.add_argument('--shard', type=int, default=0)
    p.add_argument('--seed', type=int, default=203)
    p.add_argument('--sigma0', type=float, default=.15)
    p.add_argument('--objective', choices=('breadth', 'wave'), default='breadth')
    p.add_argument('--proprio', action='store_true', help='add the coordinate prop_B (1 to 1000): gain of the body-bend input to the B-type motor neurons')
    p.add_argument('--scan-proprio', action='store_true', help='run the parent for 50 s at 64 values of prop_B (1 to 1000) and print the wave measures; one batch, no search')
    p.add_argument('--smoke', action='store_true')
    p.add_argument('--describe', help='comma-separated candidate ids: re-run them (and the parent) for 90 s and print the cells that modulate their release')
    p.add_argument('--summary', action='store_true')
    a = p.parse_args()
    a.out_dir.mkdir(parents=True, exist_ok=True)
    if a.summary:
        print_summary(a.out_dir)
        return 0
    from scripts import benchmark_gpu_rollout as bg
    env = bg.setup(a.run_dir)
    layout = Layout(env['masks'])
    print('sensory gain multipliers of the run (chemical, B bend, DVA): %s' % np.asarray(env['gains'], float).tolist(), flush=True)
    print('groups (sensory, interneuron, head motor, body motor, pharynx): %s; %d chemical edges, %d channel entries (%d free of RMD), %d gap pairs' % (
        np.bincount(layout.group, minlength=5).tolist(), len(layout.block), len(layout.free), int(layout.free.sum()), layout.n_gap), flush=True)
    if a.smoke:
        return smoke(env, layout, a.seed)
    if a.scan_proprio:
        return scan_proprio(env, layout)
    if a.describe:
        return describe(env, layout, a)
    evolve(env, layout, a)
    return 0


if __name__ == '__main__':
    sys.exit(main())
