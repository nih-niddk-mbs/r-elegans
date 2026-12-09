"""E215: cord-only search for a segmental rhythm with a head-to-tail phase lag.

Target mechanism (user, 2026-11-14 and the literature): AVB drives the B-type motor neurons, whose coupling and proprioception make and propagate the bends along the body; the head oscillator of the E146 parent is not the generator.
Preparation: the head circuit (group H: head motor neurons including RMDL/RMDR and SMD) is silenced by an imposed inhibitory conductance (1 nS, reversal -80 mV; `--no-silence` runs the intact network); everything else is the parent
(E146 best on the E134 base, no cue) started from the saved gait state. Coordinates (17, log scale): chemical strength of the blocks B<-B, B<-I (includes AVB), B<-H, B<-S, I<-B, H<-B (x1/4 to x64); gap junctions between B cells and between B and
interneurons (x1/2 to x16); the densities of the seven channels CCA1, EGL36, IRK, KCNL, NCA, SHK1, SHL1 in B cells only and an overall B excitability scale (x1/4 to x4); and prop_B, the gain of the body-bend input to the B cells (x1 to x1000).
Measures per 10 s window, in the body band 0.5-4 Hz: power P of the joints at the in-band peak, flux/power L (mean sine of the phase lag between neighbouring joints; positive = head-to-tail; about 0.54 for one wavelength on the body).
Score of a window: s0 = clip((log10 R + 3)/(log10 5 + 3), 0, 1) with R the largest voltage range of any B cell (mV; 1e-3 mV gives 0, 5 mV gives 1: any sustained B-cell dynamics), s1 = clip((log10 P + 9)/(log10 2e-3 + 9), 0, 1) (rhythm and amplitude: P = 1e-9 gives 0, P = 2e-3 = amplitude 0.063 rad rms gives 1), s2 = clip(L/0.5, -1, 1); fitness = -(0.5 s0 + s1 + s1 s2), worst window of two (30-40 and 40-50 s);
a non-finite window scores +2. Lower is better, range -2.5 to 2. The lag only counts when there is a rhythm. After the time allowance each shard re-runs its best 32 candidates for 90 s (windows 30-40, 60-70, 80-90 s); the allowance ends the search, not the validation.
Modes: `--scan` (one batch of 40: prop_B x blk_BI x exc_B, no search), the search (default; `--hours`, `--shard`), `--summary`. Nothing here qualifies a checkpoint; the H1.2 gait gate, start/stop and the body-wide claims are not tested.
"""
import argparse
import json
import math
from pathlib import Path
import sys
import time

import numpy as np

from scripts import benchmark_gpu_rollout as bg
from scripts import breadth_evolve as be
from scripts import breadth_survey as bs
from scripts import gradient_fit as gf
from scripts import peptide_evolve as pe
from scripts import peptide_scan as ps
from scripts import wave_sensitivity as ws

KNOB = 4.
BLOCKS = {'blk_BB': 15, 'blk_BI': 13, 'blk_BH': 14, 'blk_BS': 12, 'blk_IB': 7, 'blk_HB': 11}     # post*4 + pre with the group order S, I, H, B
DIMS = (tuple((n, .25, 64.) for n in BLOCKS) + (('gap_BB', .5, 16.), ('gap_BI', .5, 16.)) + tuple(('bdens_' + c, 1./KNOB, KNOB) for c in be.CHANNELS)
        + (('exc_B', 1./KNOB, KNOB), ('prop_B', 1., 1000.)))
BATCH = 64
SEARCH_WINDOWS = ((30., 40.), (40., 50.))
FINAL_WINDOWS = ((30., 40.), (60., 70.), (80., 90.))
P_FLOOR, P_TARGET = 1e-9, 2e-3
SILENCE_NS, SILENCE_MV = 1., -80.


class CordLayout:
    """Maps the 17 coordinates to the joint-fit offset vector [channel densities | chemical edges | gap junctions]; densities only in B cells, gaps only B-B and B-interneuron."""

    def __init__(self, masks):
        from scripts import gait_sensitivity as gs
        ids = list(masks['ids'])
        group = be.classify(ids)
        ci, ei = np.nonzero(masks['channels']), np.nonzero(masks['chemical'])
        gi = np.nonzero(np.triu(np.asarray(masks['gap']), 1))
        names = np.array([gs.CHANNEL_NAMES[c] for c in ci[1]])
        self.channel_index = np.array([be.CHANNELS.index(n) if n in be.CHANNELS else -1 for n in names])
        self.is_b = group[ci[0]] == 3
        post, pre = group[ei[0]], group[ei[1]]
        self.block = np.where((post < 4) & (pre < 4), post*4 + pre, 16)
        gp, gq = group[gi[0]], group[gi[1]]
        self.gap_kind = np.where((gp == 3) & (gq == 3), 1, np.where(((gp == 3) & (gq == 1)) | ((gp == 1) & (gq == 3)), 2, 0))
        self.group = group

    def vector(self, v):
        chan = np.array([math.log(v['bdens_' + c]) for c in be.CHANNELS] + [0.])
        dens = np.where(self.is_b, chan[self.channel_index] + math.log(v['exc_B']), 0.)
        blocks = np.zeros(17)
        for name, k in BLOCKS.items():
            blocks[k] = math.log(v[name])
        gaps = np.array([0., math.log(v['gap_BB']), math.log(v['gap_BI'])])[self.gap_kind]
        return np.concatenate([dens, blocks[self.block], gaps])


def window_score(s, b_range=0.):
    """-(0.5 s0 + s1 + s1 s2) of one window: s0 = any B-cell voltage swing (largest range, 1e-3 mV to 5 mV), s1 = body rhythm power, s2 = phase lag (see the module docstring); +2 for a non-finite window."""
    if s is None:
        return 2.
    s0 = float(np.clip((math.log10(max(b_range, 1e-9)) + 3.)/(math.log10(5.) + 3.), 0., 1.))
    s1 = float(np.clip((math.log10(max(s['band_power'], 1e-30)) - math.log10(P_FLOOR))/(math.log10(P_TARGET) - math.log10(P_FLOOR)), 0., 1.))
    s2 = float(np.clip(s['lag_proxy']/.5, -1., 1.))
    return -(.5*s0 + s1 + s1*s2)


def cord_fitness(summaries, b_ranges=None):
    b_ranges = b_ranges if b_ranges is not None else [0.]*len(summaries)
    return max(window_score(s, b) for s, b in zip(summaries, b_ranges))


def window_profile(q, axial_BL, seconds, fmin=.3):
    """Body-wide measures of one window of joint angles q [steps, joints]: dominant frequency in fmin-4 Hz, the fraction of joints with at least a quarter of the largest amplitude (coverage), the mean amplitude over all joints, the lag proxy and the net axial displacement per cycle (body lengths)."""
    from scripts import wave_diagnose as wd
    x = np.asarray(q, float)[::5]
    peaks = wd.spectrum_peaks(x, gf.DT*5, fmin=fmin, fmax=4., count=1)
    if not peaks:
        return None
    f0 = peaks[0][0]
    prof = wd.joint_profile(x, gf.DT*5, f0)
    amp = prof['amplitude']
    return dict(frequency=f0, coverage=float((amp >= .25*amp.max()).mean()) if amp.max() > 0 else 0., amp_mean=float(amp.mean()), lag=float(prof['lag']), axial_per_cycle=float(axial_BL/max(f0*seconds, 1e-9)))


def window_score2(s, b_range, n_cells, prof, gate=False, band=False):
    """E226 score of one window (lower is better, -4.3 at best): -(0.3 s0 + 0.5 s_cells + s_amp + s_wave + 1.5 s_speed) with s0 any B-cell swing (as before), s_cells = clip(cells above 5 mV/30, 0, 1), s_amp = clip(mean joint amplitude/0.06 rad, 0, 1),
    s_wave = clip(lag/0.5, -1, 1) times the joint coverage (a lag only counts when most joints move) and s_speed = clip(net axial displacement per cycle/0.004 body lengths, -1, 1); +2 for a non-finite window or no spectral peak."""
    if s is None or prof is None:
        return 2.
    s0 = float(np.clip((math.log10(max(b_range, 1e-9)) + 3.)/(math.log10(5.) + 3.), 0., 1.))
    s_cells = float(np.clip(n_cells/30., 0., 1.))
    s_amp = float(np.clip(prof['amp_mean']/.06, 0., 1.))
    s_wave = float(np.clip(prof['lag']/.5, -1., 1.))*prof['coverage']
    s_speed = float(np.clip(prof['axial_per_cycle']/.004, -1., 1.))
    if gate:     # E228: a dominant frequency under 0.3 Hz (ramp from 0.15 Hz) leaves only the cell and amplitude terms
        g = float(np.clip((prof['frequency'] - .15)/.15, 0., 1.))
        s_wave, s_speed = s_wave*g, s_speed*g
    s_freq = 0.
    if band:     # E232: the wave and speed terms need a dominant frequency of 1.5-2.1 Hz (ramp from 0.5 Hz, zero at 2.6 Hz) and s_freq (log ramp 0.15-1.5 Hz, weight 1) rewards moving up toward it
        top = float(np.clip((2.6 - prof['frequency'])/.5, 0., 1.))
        g = float(np.clip((prof['frequency'] - .5)/1., 0., 1.))*top
        s_wave, s_speed = s_wave*g, s_speed*g
        s_freq = float(np.clip(math.log10(max(prof['frequency'], 1e-9)/.15), 0., 1.))*top
    return -(.3*s0 + .5*s_cells + s_amp + s_wave + 1.5*s_speed + s_freq)


def cord_fitness2(wins, gate=False, band=False):
    """Worst window of `window_score2` over the window records of `evaluate`."""
    return max(window_score2(w['summary'], w['b_range_max'], w['n_b_v5'], w.get('profile'), gate, band) for w in wins)


def neutral():
    return {name: 1. for name, _, _ in DIMS}


def start_mean(shard):
    """Unit-cube start: shard 0 at the parent with the bend gain 10; odd shards with stronger coupling (B<-B x4, gap B-B x2) and bend gain 30."""
    vals = dict(neutral(), prop_B=10.)
    if shard % 2:
        vals.update(blk_BB=4., gap_BB=2., prop_B=30.)
    return np.array(ps.encode(vals, DIMS))


def start_point(a):
    """Unit-cube starting mean: the coordinates of `--start-id` from the final tables of `--start-dir`, otherwise `start_mean` of the shard."""
    if a.start_id is None:
        return start_mean(a.shard)
    for path in sorted(a.start_dir.glob('final-s*.json')):
        for r in json.loads(path.read_text()):
            if r['id'] == a.start_id:
                return np.array(ps.encode(r['values'], DIMS))
    sys.exit('start id %s not in the final tables of %s' % (a.start_id, a.start_dir))


def windows_for(objective):
    """(search seconds, search windows, final windows); wave4 uses 20 s windows (0.05 Hz resolution) and a 60 s search."""
    if objective == 'wave4':
        return 60., ((30., 50.), (40., 60.)), ((30., 50.), (50., 70.), (70., 90.))
    return 50., SEARCH_WINDOWS, FINAL_WINDOWS


def silence_probe(mask, g=SILENCE_NS, e=SILENCE_MV):
    import jax.numpy as jnp
    from r_elegans.brain.conductance_network import MembraneConductanceInput
    m = jnp.asarray(mask, float)

    def probe(t):
        return MembraneConductanceInput(g*m, g*e*m)
    return probe


def make_run(env, layout, silence=True):
    from r_elegans import behavior_control
    from scripts import behavior_scoreboard as sb
    probe = silence_probe(layout.group == 2) if silence else None
    run = sb.make_run(dict(env['run_ctx'], world=behavior_control.bath_schedule(be.GaitFull())), .002, .1, 0., False, diagnostic_membrane=probe)
    return run, bs.survey_chunk(run.liquid_step)


def body_length_m():
    """Body length (m) of the liquid body model used by the rollout (12 segments)."""
    from r_elegans.body.calibration import physical_muscle_body_params
    return float(physical_muscle_body_params(12, medium='liquid').mechanics.segment_length)*12


def axial_displacement(pos, head, body_length):
    """Net displacement over a window along and across the mean heading, in body lengths (positive axial = toward the head end of the body axis); pos is [steps, 2], head [steps]."""
    d = np.asarray(pos[-1], float) - np.asarray(pos[0], float)
    h = float(np.arctan2(np.mean(np.sin(head)), np.mean(np.cos(head))))
    return float((d[0]*np.cos(h) + d[1]*np.sin(h))/body_length), float((-d[0]*np.sin(h) + d[1]*np.cos(h))/body_length)


def evaluate(env, run, chunk, layout, values_list, seconds, windows, size=BATCH, objective='wave'):
    """Rows (per-window rhythm summary, B-cell activity, fitness) of the candidates, run in one batch padded to `size`; objective 'wave2' scores body-wide coverage, amplitude, active cells and propulsion (E226)."""
    import jax.numpy as jnp
    padded = list(values_list) + [values_list[-1]]*(size - len(values_list))
    params = bg.stack_trees([env['apply'](env['params0'], layout.vector(v), env['jspec']) for v in padded])
    gains = np.tile(np.asarray(env['gains'], float), (size, 1))
    gains[:, 1] *= [v['prop_B'] for v in padded]
    gains = jnp.asarray(gains)
    state = bg.broadcast_tree(run.start_state(), size)
    parts = []
    for _ in range(int(round(seconds/(gf.CHUNK*gf.DT)))):
        state, o = chunk(state, params, gains)
        parts.append([np.asarray(x) for x in o])
    q = np.concatenate([p[0] for p in parts], axis=1)
    pos = np.concatenate([p[1] for p in parts], axis=1)
    head = np.concatenate([p[2] for p in parts], axis=1)
    body_length = body_length_m()
    vmin, vmax = (np.stack([p[i] for p in parts], axis=1) for i in (3, 4))
    length = gf.CHUNK*gf.DT
    rows = []
    for i, values in enumerate(values_list):
        wins = []
        for a, b in windows:
            w = q[i][int(round(a/gf.DT)):int(round(b/gf.DT))]
            rng = vmax[i][int(round(a/length)):int(round(b/length))].max(axis=0) - vmin[i][int(round(a/length)):int(round(b/length))].min(axis=0)
            summary = ws.spectral_summary(w) if np.isfinite(w).all() else None
            b_max = float(rng[layout.group == 3].max())
            axial, lateral = axial_displacement(pos[i][int(round(a/gf.DT)):int(round(b/gf.DT))], head[i][int(round(a/gf.DT)):int(round(b/gf.DT))], body_length)
            wins.append(dict(summary=summary, n_b_v5=int(((rng > 5.) & (layout.group == 3)).sum()), n_v5=int((rng > 5.).sum()), b_range_max=b_max, speed_BL_s=axial/(b - a), lateral_BL_s=lateral/(b - a),
                             profile=window_profile(w, axial, b - a, .05 if objective in ('wave3', 'wave4') else .3) if summary is not None else None))
        rows.append(dict(values=values, windows=wins, fitness=cord_fitness2(wins, objective == 'wave3', objective == 'wave4') if objective in ('wave2', 'wave3', 'wave4') else cord_fitness([w['summary'] for w in wins], [w['b_range_max'] for w in wins])))
    return rows


def describe_row(r):
    cells = []
    for w in r['windows']:
        s = w['summary']
        cells.append('non-finite' if s is None else '%.2f Hz P %.1e L %+.3f ptp %.3f B>5mV %d Bmax %.3g mV v %+.4f BL/s%s' % (s['band_hz'], s['band_power'], s['lag_proxy'], s['ptp_max'], w['n_b_v5'], w.get('b_range_max', float('nan')), w.get('speed_BL_s', float('nan')),
                                                                                                                      '' if not w.get('profile') else ' cov %.2f amp %.3f f %.2f Hz plag %+.3f %+.5f BL/cycle' % (w['profile']['coverage'], w['profile']['amp_mean'], w['profile']['frequency'], w['profile']['lag'], w['profile']['axial_per_cycle'])))
    return ' | '.join(cells)


def scan(env, layout, a):
    run, chunk = make_run(env, layout, not a.no_silence)
    if a.scan_gap:
        keys, name = ('prop_B', 'gap_BI', 'exc_B'), 'scan-gap'
        grid = [dict(neutral(), prop_B=p, gap_BI=g, exc_B=e) for p in (1., 100.) for g in (1., 2., 4., 8., 16.) for e in (1., 2., 4.)]
    else:
        keys, name = ('prop_B', 'blk_BI', 'exc_B'), 'scan'
        grid = [dict(neutral(), prop_B=p, blk_BI=b, exc_B=e) for p in (1., 100.) for b in (1., 4., 16., 64.) for e in (.25, .5, 1., 2., 4.)]
    rows = evaluate(env, run, chunk, layout, grid, 50., SEARCH_WINDOWS)
    for r in rows:
        v = r['values']
        print('%s: fitness %+.3f | %s' % (' '.join('%s %g' % (k, v[k]) for k in keys), r['fitness'], describe_row(r)), flush=True)
    best = min(rows, key=lambda r: r['fitness'])
    print('SCAN: best fitness %+.3f at %s; %d of %d candidates have power above 1e-6 in both windows; largest B-cell voltage range %.3g mV' % (
        best['fitness'], {k: best['values'][k] for k in keys}, sum(1 for r in rows if all(w['summary'] and w['summary']['band_power'] > 1e-6 for w in r['windows'])), len(rows),
        max(w['b_range_max'] for r in rows for w in r['windows'])))
    (a.out_dir/('%s%s.json' % (name, '-intact' if a.no_silence else ''))).write_text(json.dumps(rows))
    return 0


def evolve(env, layout, a):
    run, chunk = make_run(env, layout, not a.no_silence)
    state_path = a.out_dir/('evo-s%d.json' % a.shard)
    if state_path.exists():
        st = json.loads(state_path.read_text())
        cma = pe.CMA.from_dict(st['cma'])
    else:
        st = dict(elapsed=0., gen=0, best=1e9)
        cma = pe.CMA(start_point(a), a.sigma0, BATCH)
    seconds, search_windows, _ = windows_for(a.objective)
    while st['elapsed'] < a.hours*3600. and (a.max_gen is None or st['gen'] < a.max_gen):
        t0 = time.time()
        rng = np.random.default_rng([a.seed, a.shard, st['gen']])
        x = np.clip(cma.ask(rng), 0., 1.)
        rows = evaluate(env, run, chunk, layout, [ps.decode(u, DIMS) for u in x], seconds, search_windows, objective=a.objective)
        for i, r in enumerate(rows):
            r.update(id='c%dg%03di%02d' % (a.shard, st['gen'], i), shard=a.shard, gen=st['gen'])
        ps.write_lines(a.out_dir/('evo-s%d-g%04d.jsonl' % (a.shard, st['gen'])), rows)
        f = np.array([r['fitness'] for r in rows])
        cma.tell(x, f)
        ok = [r for r in rows if all(w['summary'] and w['summary']['band_power'] > 1e-6 for w in r['windows'])]
        st.update(best=float(min(st['best'], f.min())), gen=st['gen'] + 1, elapsed=st['elapsed'] + time.time() - t0)
        print('shard %d gen %d %.0fs (elapsed %.2f h): best %.3f, rhythm (power above 1e-6 in both windows) in %d, max lag among them %s, sigma %.3f' % (
            a.shard, st['gen'] - 1, time.time() - t0, st['elapsed']/3600., st['best'], len(ok),
            '%+.3f' % max(min(w['summary']['lag_proxy'] for w in r['windows']) for r in ok) if ok else '-', cma.sigma), flush=True)
        st['cma'] = cma.to_dict()
        state_path.write_text(json.dumps(st))
    final_validation(env, layout, a)


def final_validation(env, layout, a, count=32):
    rows = ps.load_rows(a.out_dir, 'evo-s%d-g*.jsonl' % a.shard)
    top = sorted(rows, key=lambda r: r['fitness'])[:count]
    run, chunk = make_run(env, layout, not a.no_silence)
    out = evaluate(env, run, chunk, layout, [r['values'] for r in top], 90., windows_for(a.objective)[2], size=count, objective=a.objective)
    for r, o in zip(top, out):
        o.update(id=r['id'], search_fitness=r['fitness'])
    (a.out_dir/('final-s%d.json' % a.shard)).write_text(json.dumps(out))
    print('shard %d final validation (90 s, 3 windows): best fitness %+.3f; %d of %d keep power above 1e-6 in all windows' % (
        a.shard, min(o['fitness'] for o in out), sum(1 for o in out if all(w['summary'] and w['summary']['band_power'] > 1e-6 for w in o['windows'])), len(out)), flush=True)


def wave2_success(row, band=None):
    """E226 success in every window of a validated row: at least 20 body motor cells above 5 mV, a dominant frequency of at least 0.3 Hz (or inside `band`, Hz), joint coverage at least 0.7, mean joint amplitude at least 0.03 rad, lag proxy at the dominant frequency at least 0.3 and a forward displacement of at least 0.001 body lengths per cycle."""
    lo, hi = band or (.3, float('inf'))
    for w in row['windows']:
        p = w.get('profile')
        if p is None or w['n_b_v5'] < 20 or not lo <= p['frequency'] <= hi or p['coverage'] < .7 or p['amp_mean'] < .03 or p['lag'] < .3 or p['axial_per_cycle'] < .001:
            return False
    return True


def print_summary(out_dir):
    rows = []
    for path in sorted(Path(out_dir).glob('evo-s*-g*.jsonl')):
        rows.extend(json.loads(line) for line in path.read_text().splitlines() if line.strip())
    ok = [r for r in rows if all(w['summary'] and w['summary']['band_power'] > 1e-6 for w in r['windows'])]
    print('%d candidates in %d generations; rhythm (power above 1e-6 in both windows) in %d' % (len(rows), len({(r['shard'], r['gen']) for r in rows}), len(ok)))
    for r in sorted(rows, key=lambda r: r['fitness'])[:10]:
        print('%+.3f %s | %s | %s' % (r['fitness'], r['id'], describe_row(r), json.dumps({k: round(x, 3) for k, x in r['values'].items()})))
    for path in sorted(Path(out_dir).glob('final-s*.json')):
        fin = json.loads(path.read_text())
        print('%s: best validated fitness %+.3f; %d of %d validated candidates meet the E226 success criteria (all three windows; profile lag at the dominant frequency); %d of them with the dominant frequency in the gait band 1.5-2.1 Hz' % (
            path.name, min(o['fitness'] for o in fin), sum(1 for o in fin if wave2_success(o)), len(fin), sum(1 for o in fin if wave2_success(o, (1.5, 2.1)))))
        for o in sorted(fin, key=lambda o: o['fitness'])[:5]:
            print('   %s %+.3f | %s' % (o['id'], o['fitness'], describe_row(o)))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--run-dir', type=Path, required=True)
    p.add_argument('--out-dir', type=Path, required=True)
    p.add_argument('--hours', type=float, default=2.)
    p.add_argument('--shard', type=int, default=0)
    p.add_argument('--seed', type=int, default=215)
    p.add_argument('--sigma0', type=float, default=.25)
    p.add_argument('--max-gen', type=int, default=None, help='stop the search after this many generations (smoke test); the final validation still runs')
    p.add_argument('--scan', action='store_true')
    p.add_argument('--scan-gap', action='store_true', help='scan the AVB/interneuron-to-B gap junctions (gap_BI) with B excitability and bend gain')
    p.add_argument('--summary', action='store_true')
    p.add_argument('--no-silence', action='store_true', help='leave the head circuit intact (control)')
    p.add_argument('--objective', choices=('wave', 'wave2', 'wave3', 'wave4'), default='wave', help='wave: E215/E224 power and lag; wave2: E226 body-wide coverage, amplitude, active cells and propulsion; wave3: wave2 with the dominant frequency searched from 0.05 Hz and the wave and speed terms gated to 0.3 Hz and above; wave4 (E232): wave2 with the dominant frequency searched from 0.05 Hz, 20 s windows, the wave and speed terms gated to the gait band 1.5-2.1 Hz and a frequency term')
    p.add_argument('--start-dir', type=Path, default=None, help='with --start-id: directory with the final-s*.json holding the candidate whose coordinates are the starting mean')
    p.add_argument('--start-id', default=None)
    p.add_argument('--titration-dir', type=Path, default=None, help='directory with the E222 titration-s*.json: the search starts from the titrated cord cells (E224)')
    a = p.parse_args()
    a.out_dir.mkdir(parents=True, exist_ok=True)
    if a.summary:
        print_summary(a.out_dir)
        return 0
    env = bg.setup(a.run_dir)
    if a.titration_dir is not None:
        from scripts import cord_coupled as cc
        tables = [json.loads(path.read_text()) for path in sorted(a.titration_dir.glob('titration-s*.json'))]
        used = {n: v for n, v in cc.select_best(tables).items() if v[1] >= 3}
        layout = cc.TitratedLayout(env['masks'], used)
        (a.out_dir/'titrated-cells.json').write_text(json.dumps({n: dict(run=v[1], steps=v[2]) for n, v in used.items()}))
        print('titrated cord cells used: %d (validated run of at least 3 steps in E222)' % len(used), flush=True)
    else:
        layout = CordLayout(env['masks'])
    print('groups (sensory, interneuron, head motor, body motor, pharynx): %s; sensory gain multipliers %s; head cells silenced: %d' % (
        np.bincount(layout.group, minlength=5).tolist(), np.asarray(env['gains'], float).tolist(), 0 if a.no_silence else int((layout.group == 2).sum())), flush=True)
    if a.scan or a.scan_gap:
        return scan(env, layout, a)
    evolve(env, layout, a)
    return 0


if __name__ == '__main__':
    sys.exit(main())
