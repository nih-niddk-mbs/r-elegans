"""E183: CMA-ES over the E181 coordinates with a multi-case fitness (all H1.2 positive cases pass, negative cases fail), several islands, nothing else trained.

E181 explored the nominal protocol only; no candidate passed the redundant case, so none passed all positives. Here every candidate is evaluated on nominal and redundant first (stage A, the hardest pair); candidates
that pass both are evaluated on the other positive cases and the three negatives (stage B). Fitness (lower is better) is the sum over the seven positive cases of 0.002 x min(total, 30) if the case passes control, else
1 + 0.05 x min(total, 20) (2 if not evaluated), plus 1 for each negative case that passes control; a candidate that passes all ten criteria has fitness below 0.5 and counts as a full pass.
The search runs in the unit cube of the E183 coordinates (DIMS3: the 11 E181 coordinates plus an inhibitory ASEL -> SMD proxy gain, a RIAR -> SMD scale and wider lower ranges of the two wired scales; peptide_scan.decode maps
the cube to gains, tau and scales; gains are exactly 0 below 0.2). Population 64 (one GPU batch), standard (mu/mu_w, lambda)-CMA-ES with
clipped samples; an island restarts (next farthest-first elite of an E181 output directory as the new mean, or a random mean) when the best fitness has not improved for --patience generations or sigma is below 1e-3.
Shards use different islands (island k of shard s starts from elite number k x shards + s). Generation files and the CMA state are written after every generation (resumable); the time allowance ends the search, not the evaluation
of a generation. Nothing here is biological evidence; the rest-window criterion (1e-4 rad) is not relaxed.
"""
import argparse
import json
import math
import os
from pathlib import Path
import sys
import time
from typing import NamedTuple

import numpy as np

from scripts import peptide_scan as ps
from scripts.twitch_lesion import cell_lesion_vector

STAGE_A = ('nominal', 'redundant')
STAGE_B = ('repeat', 'long-rest', 'onset-shift', 'dose-low', 'dose-high', 'no-cue', 'start-blocked', 'stop-blocked')
FULL_THRESHOLD = .5

# Coordinate set of E183: the E181 set with a NaCl-driven inhibitory proxy onto the SMD head motor neurons (the redundant-case twitch follows the NaCl cue,
# E172: SMD release +0.17 to +0.24), wider lower ranges of the two wired scales (the E181 passers sat on 0.7 and 1.0) and a scale of the RIAR -> SMD edges.
SMD = ['SMDDL', 'SMDDR', 'SMDVL', 'SMDVR']
GROUPS3 = ps.GROUPS + (dict(name='ASEL-SMD', senders=['ASEL'], receivers=SMD, reversal=-85.),)
GAIN_DIMS3 = ps.GAIN_DIMS + (('g_ASEL_SMD', .1, 30.),)
WIRED3 = (('s_riar_rmdr', .1, 3., [('RMDR', 'RIAR')]), ('s_asel_riar', .05, 10., [('RIAR', 'ASEL')]), ('s_riar_smd', .1, 3., [(c, 'RIAR') for c in SMD]))
DIMS3 = GAIN_DIMS3 + (('tau_start', 1., 10.), ('tau_stop', 1., 30.)) + tuple((n, lo, hi) for n, lo, hi, _ in WIRED3)
TAU_NAMES3 = ('tau_start',)*4 + ('tau_stop',)*3
D3 = len(DIMS3)

# E186 space: E183 plus a scale of ASEL's whole wired output (all chemical edges leaving ASEL and its gap junctions; E185: ASEL's outputs are needed for the NaCl transient at rest).
# The spec ('cell_out', cell) marks a cell-level scale instead of a list of edges.
WIRED4 = WIRED3 + (('s_asel_out', .01, 1., ('cell_out', 'ASEL')),)
DIMS4 = GAIN_DIMS3 + (('tau_start', 1., 10.), ('tau_stop', 1., 30.)) + tuple((n, lo, hi) for n, lo, hi, _ in WIRED4)


class Space(NamedTuple):
    groups: tuple
    gain_dims: tuple
    wired: tuple
    dims: tuple
    tau_names: tuple
    rev_names: tuple = ()


# E187 space: the E186 coordinates with the wired scales allowed to go far lower (E186 best candidates sat at or near the lower bounds of s_asel_riar 0.05, s_riar_smd 0.1,
# s_riar_rmdr 0.1 and s_asel_out 0.01; the wired NaCl route is being switched off). Time constants and gains keep their ranges.
WIRED5 = (('s_riar_rmdr', .01, 3., WIRED3[0][3]), ('s_asel_riar', .005, 10., WIRED3[1][3]), ('s_riar_smd', .01, 3., WIRED3[2][3]), ('s_asel_out', 1e-4, 1., ('cell_out', 'ASEL')))
DIMS5 = GAIN_DIMS3 + (('tau_start', 1., 10.), ('tau_stop', 1., 30.)) + tuple((n, lo, hi) for n, lo, hi, _ in WIRED5)


SPACES = dict(e183=Space(GROUPS3, GAIN_DIMS3, WIRED3, DIMS3, TAU_NAMES3), e186=Space(GROUPS3, GAIN_DIMS3, WIRED4, DIMS4, TAU_NAMES3),
              e187=Space(GROUPS3, GAIN_DIMS3, WIRED5, DIMS5, TAU_NAMES3))

# E190 space (hypothesis H-R, E188/E189): the start drive acts directly on RMDR with a searchable reversal potential (E189: -12 mV passes the four latch conditions, -60 mV overdrives
# the running worm); the coordinate neg_e_awa_rmdr is minus that reversal in mV (5-40). The stop drive ASEL -> RMDR stays; the wired outputs of ASEL and ASER are both scaled (E185 double lesion);
# the partner groups of the earlier start proxy stay available (gain 0 = off); the ASEL -> AVB/PVC and ASEL -> SMD groups are dropped (zero in every best candidate of E183-E187).
GROUPS6 = ps.GROUPS[:5] + (dict(name='AWA-RMDR', senders=['AWAL', 'AWAR'], receivers=['RMDR'], reversal=-12.),)
GAIN_DIMS6 = ps.GAIN_DIMS[:5] + (('g_AWA_RMDR', .01, 3.),)
TAU_NAMES6 = ('tau_start',)*4 + ('tau_stop', 'tau_start')
WIRED6 = (('s_riar_rmdr', .01, 3., WIRED3[0][3]), ('s_asel_out', 1e-4, 1., ('cell_out', 'ASEL')), ('s_aser_out', 1e-4, 1., ('cell_out', 'ASER')))
DIMS6 = GAIN_DIMS6 + (('neg_e_awa_rmdr', 5., 40.), ('tau_start', 1., 10.), ('tau_stop', 1., 30.)) + tuple((n, lo, hi) for n, lo, hi, _ in WIRED6)
SPACES['e190'] = Space(GROUPS6, GAIN_DIMS6, WIRED6, DIMS6, TAU_NAMES6, (None,)*5 + ('neg_e_awa_rmdr',))
E190_START = dict(g_RIS=0., g_URXR=0., g_IL2L=0., g_RMFL=0., g_ASEL_RMDR=.5, g_AWA_RMDR=.1, neg_e_awa_rmdr=12., tau_start=2., tau_stop=2.4, s_riar_rmdr=.8, s_asel_out=1e-3, s_aser_out=1e-3)

# E196 space: the E190 coordinates plus the global channel balances of E139/E140 (CCA1, EGL36, IRK, KCNL, NCA, SHK1, SHL1; EGL19 abolished the gait in E139), each a density scale of that channel in every cell
# searched log-uniformly within +-6 % (1 = the parent). E193/E195: the nominal post-restart frequency (1.97-1.98 Hz) and rest range (9.8e-5 rad) are identical in all candidates, i.e. properties of the base network that the
# routing coordinates cannot move.
CHANNEL_KNOBS = ('CCA1', 'EGL36', 'IRK', 'KCNL', 'NCA', 'SHK1', 'SHL1')
KNOB_RANGE = math.exp(.06)
WIRED7 = WIRED6 + tuple(('s_' + k, 1./KNOB_RANGE, KNOB_RANGE, ('channel', k)) for k in CHANNEL_KNOBS)
DIMS7 = GAIN_DIMS6 + (('neg_e_awa_rmdr', 5., 40.), ('tau_start', 1., 10.), ('tau_stop', 1., 30.)) + tuple((n, lo, hi) for n, lo, hi, _ in WIRED7)
SPACES['e196'] = Space(GROUPS6, GAIN_DIMS6, WIRED7, DIMS7, TAU_NAMES6, (None,)*5 + ('neg_e_awa_rmdr',))


class CMA:
    """Compact (mu/mu_w, lambda)-CMA-ES (Hansen's tutorial), minimising."""

    def __init__(self, mean, sigma, lam):
        n = len(mean)
        self.n, self.lam, self.mu = n, lam, lam//2
        w = np.log(self.mu + .5) - np.log(np.arange(1, self.mu + 1))
        self.w = w/w.sum()
        self.mueff = 1./np.sum(self.w**2)
        self.cc = (4. + self.mueff/n)/(n + 4. + 2.*self.mueff/n)
        self.cs = (self.mueff + 2.)/(n + self.mueff + 5.)
        self.c1 = 2./((n + 1.3)**2 + self.mueff)
        self.cmu = min(1. - self.c1, 2.*(self.mueff - 2. + 1./self.mueff)/((n + 2.)**2 + self.mueff))
        self.damps = 1. + 2.*max(0., np.sqrt((self.mueff - 1.)/(n + 1.)) - 1.) + self.cs
        self.chi = np.sqrt(n)*(1. - 1./(4.*n) + 1./(21.*n*n))
        self.mean, self.sigma = np.array(mean, float), float(sigma)
        self.C, self.pc, self.ps, self.gen = np.eye(n), np.zeros(n), np.zeros(n), 0

    def _eig(self):
        d, b = np.linalg.eigh(self.C)
        return b, np.sqrt(np.maximum(d, 1e-20))

    def ask(self, rng):
        b, d = self._eig()
        return self.mean + self.sigma*((rng.standard_normal((self.lam, self.n))*d) @ b.T)

    def tell(self, x, f):
        order = np.argsort(f, kind='stable')[:self.mu]
        y = (np.asarray(x)[order] - self.mean)/self.sigma
        yw = self.w @ y
        b, d = self._eig()
        inv_sqrt = b @ np.diag(1./d) @ b.T
        self.ps = (1. - self.cs)*self.ps + np.sqrt(self.cs*(2. - self.cs)*self.mueff)*(inv_sqrt @ yw)
        hsig = float(np.linalg.norm(self.ps)/np.sqrt(1. - (1. - self.cs)**(2*(self.gen + 1)))/self.chi < 1.4 + 2./(self.n + 1.))
        self.pc = (1. - self.cc)*self.pc + hsig*np.sqrt(self.cc*(2. - self.cc)*self.mueff)*yw
        rank_mu = (y.T*self.w) @ y
        self.C = ((1. - self.c1 - self.cmu)*self.C + self.c1*(np.outer(self.pc, self.pc) + (1. - hsig)*self.cc*(2. - self.cc)*self.C) + self.cmu*rank_mu)
        self.C = (self.C + self.C.T)/2.
        self.mean = self.mean + self.sigma*yw
        self.sigma = float(min(.5, self.sigma*np.exp((self.cs/self.damps)*(np.linalg.norm(self.ps)/self.chi - 1.))))
        self.gen += 1

    def to_dict(self):
        return dict(mean=self.mean.tolist(), sigma=self.sigma, C=self.C.tolist(), pc=self.pc.tolist(), ps=self.ps.tolist(), gen=self.gen, lam=self.lam)

    @classmethod
    def from_dict(cls, d):
        c = cls(d['mean'], d['sigma'], d['lam'])
        c.C, c.pc, c.ps, c.gen = np.array(d['C']), np.array(d['pc']), np.array(d['ps']), d['gen']
        return c


def case_loss(row, positive):
    if row is None:
        return 2. if positive else 0.
    if positive:
        if row.get('error'):
            return 2.
        total = row['total'] + row.get('gap_loss', 0.)   # E193: rows of earlier runs have no gap_loss
        return .002*min(total, 30.) if row['control'] else 1. + .05*min(total, 20.)
    return 1. if row.get('control') else 0.


def fitness(cases):
    return float(sum(case_loss(cases.get(c), True) for c in ps.POSITIVE) + sum(case_loss(cases.get(c), False) for c in ps.NEGATIVE))


def is_full(cases):
    return all(cases.get(c, {}).get('control') is True for c in ps.POSITIVE) and all(cases.get(c, {'control': True}).get('control') is False for c in ps.NEGATIVE)


def farthest_first(points, k):
    """Indices of k points chosen greedily: the first, then each time the point farthest from the chosen ones."""
    points = np.asarray(points)
    chosen = [0]
    dist = np.linalg.norm(points - points[0], axis=1)
    while len(chosen) < min(k, len(points)):
        nxt = int(np.argmax(dist))
        chosen.append(nxt)
        dist = np.minimum(dist, np.linalg.norm(points - points[nxt], axis=1))
    return chosen


def elite_means(elite_dir, n=300, k=64, dims=DIMS3, evo=False):
    """Starting means in the unit cube of `dims`: farthest-first selection among the best n rows (values are re-encoded; coordinates missing in the source start off or neutral).
    evo=False: E181 explore rows ranked by control then total; evo=True: evolution rows (evo-s*-i*-g*.jsonl) ranked by fitness."""
    if evo:
        rows = [r for r in ps.load_rows(elite_dir, 'evo-s*-i*-g*.jsonl') if r.get('values')]
        rows = sorted(rows, key=lambda r: r['fitness'])[:n]
    else:
        rows = [r for r in ps.load_rows(elite_dir, 'explore-*.jsonl') if r.get('u') is not None and not r.get('error')]
        rows = sorted(rows, key=ps.score)[:n]
    us = [ps.encode(r['values'], dims) for r in rows]
    return [np.array(us[i], float) for i in farthest_first(us, k)] if us else []


def island_mean(a, island, rng):
    if a.init_values:
        base = np.array(ps.encode(json.loads(a.init_values), a.space.dims))
        return base if (island == 0 and a.shard == 0) else np.clip(base + rng.normal(0., .1, base.shape), 0., 1.)
    source = a.init_evo or a.elite_dir
    means = elite_means(source, dims=a.space.dims, evo=bool(a.init_evo)) if source else []
    k = island*a.shards + a.shard
    return means[k % len(means)] if means else rng.random(len(a.space.dims))


def evaluate_generation(runner, vals, a):
    n = len(vals)
    cases = [dict() for _ in range(n)]
    for case in STAGE_A:
        for i, r in enumerate(runner.evaluate(case, vals, a.batch)):
            cases[i][case] = r
    passers = [i for i in range(n) if all(cases[i][c].get('control') for c in STAGE_A)]
    for case in STAGE_B:
        for s in range(0, len(passers), a.small):
            idx = passers[s:s + a.small]
            for i, r in zip(idx, runner.evaluate(case, [vals[j] for j in idx], a.small)):
                cases[i][case] = r
    return cases, passers


def evolve(runner, a):
    budget = a.hours*3600.
    state_path = a.out_dir/('evo-s%d.json' % a.shard)
    if state_path.exists():
        st = json.loads(state_path.read_text())
        cma = CMA.from_dict(st['cma'])
    else:
        st = dict(elapsed=0., island=0, best=1e9, stagnant=0, gen=0)
        cma = CMA(island_mean(a, 0, np.random.default_rng([a.seed, a.shard, 0])), a.sigma0, a.batch)
    while st['elapsed'] < budget:
        t0 = time.time()
        rng = np.random.default_rng([a.seed, a.shard, st['island'], st['gen']])
        x = np.clip(cma.ask(rng), 0., 1.)
        vals = [ps.decode(u, a.space.dims) for u in x]
        cases, passers = evaluate_generation(runner, vals, a)
        f = np.array([fitness(c) for c in cases])
        rows = [dict(id='e%dI%dg%di%d' % (a.shard, st['island'], st['gen'], i), shard=a.shard, island=st['island'], gen=st['gen'], idx=i, u=x[i].tolist(), values=vals[i],
                     fitness=float(f[i]), full=bool(is_full(cases[i])), cases=cases[i]) for i in range(len(vals))]
        ps.write_lines(a.out_dir/('evo-s%d-i%d-g%05d.jsonl' % (a.shard, st['island'], st['gen'])), rows)
        cma.tell(x, f)
        improved = f.min() < st['best'] - 1e-9
        st.update(best=float(min(st['best'], f.min())), stagnant=0 if improved else st['stagnant'] + 1, gen=st['gen'] + 1, elapsed=st['elapsed'] + time.time() - t0)
        print('shard %d island %d gen %d %.0fs (elapsed %.2f h): best fitness %.3f (island best %.3f), stage-A passers %d, full passes %d, sigma %.3f' % (
            a.shard, st['island'], st['gen'] - 1, time.time() - t0, st['elapsed']/3600., f.min(), st['best'], len(passers), sum(r['full'] for r in rows), cma.sigma), flush=True)
        if st['stagnant'] >= a.patience or cma.sigma < 1e-3:
            st.update(island=st['island'] + 1, best=1e9, stagnant=0, gen=0)
            cma = CMA(island_mean(a, st['island'], np.random.default_rng([a.seed, a.shard, st['island']])), a.sigma0, a.batch)
            print('shard %d: new island %d' % (a.shard, st['island']), flush=True)
        st['cma'] = cma.to_dict()
        state_path.write_text(json.dumps(st))


def make_runner(env, space):
    """Bank, wired-scale offsets and Runner of a coordinate space for a set-up environment (prints the wired coordinates it found)."""
    from scripts import gait_route as gr
    from r_elegans.brain.peptide_bank import build_bank
    ids = list(env['masks']['ids'])
    fixed = env['run_ctx']['fixed']
    bank = build_bank(ids, np.asarray(fixed.release_threshold_mV), np.asarray(fixed.release_slope_mV), space.groups)
    chem = np.asarray(env['masks']['chemical'], bool)
    chem_idx = np.nonzero(env['masks']['chemical'])
    gap_idx = np.nonzero(np.triu(np.asarray(env['masks']['gap']), 1))
    sizes = (int(np.asarray(env['masks']['channels']).sum()), chem_idx[0].size, gap_idx[0].size)
    offsets = []
    for name, _, _, spec in space.wired:
        if isinstance(spec, tuple) and spec[0] == 'channel':
            from scripts import gait_sensitivity as gs
            offsets.append(gs.group_offsets(env['masks'], 'channel', spec[1], 1.))
            print('wired coordinate %s: density of channel %s in every cell that has it' % (name, spec[1]), flush=True)
            continue
        if isinstance(spec, tuple):
            offsets.append(cell_lesion_vector(chem_idx, gap_idx, sizes, ids.index(spec[1]), 1.))
            print('wired coordinate %s: all wired outputs of %s (%d chemical edges, %d gap pairs)' % (name, spec[1], int(np.sum(chem_idx[1] == ids.index(spec[1]))),
                  int(np.sum((gap_idx[0] == ids.index(spec[1])) | (gap_idx[1] == ids.index(spec[1]))))), flush=True)
            continue
        edges = [(ids.index(post), ids.index(pre)) for post, pre in spec if chem[ids.index(post), ids.index(pre)]]
        print('wired coordinate %s: %d of %d edges exist' % (name, len(edges), len(spec)), flush=True)
        offsets.append(np.asarray(gr.edge_offsets(env['masks'], edges, 1.)))
    return ps.Runner(env, bank, offsets, wired=[w[0] for w in space.wired], gain_dims=space.gain_dims, tau_names=space.tau_names, rev_names=space.rev_names or None)


def spread(x):
    """min, 10 %, median, 90 %, max of a list."""
    return [float(v) for v in np.percentile(x, [0, 10, 50, 90, 100])] if len(x) else None


def margin_report(rows):
    """E196: spread of the nominal rest range and window 2 frequency over the candidates that pass the nominal case, how many have margin (rest below 7e-5 rad and window 2 at most 1.95 Hz), and the spread of the channel scales among them."""
    nominal = [r for r in rows if r['cases'].get('nominal', {}).get('control')]
    rest = [r['cases']['nominal']['rest_range'][0] for r in nominal]
    freq2 = [r['cases']['nominal']['freq'][1][1] if len(r['cases']['nominal'].get('freq', [])) > 1 and r['cases']['nominal']['freq'][1] else float('nan') for r in nominal]
    margin = [r for r, x, f in zip(nominal, rest, freq2) if x < 7e-5 and f <= 1.95]
    knobs = {k: spread([r['values'][k] for r in nominal]) for k in ('s_' + n for n in CHANNEL_KNOBS) if nominal and k in nominal[0]['values']}
    redundant = [r for r in rows if r['cases'].get('redundant') and not r['cases']['redundant'].get('error')]
    return dict(n_nominal=len(nominal), rest=spread(rest), freq2=spread([f for f in freq2 if f == f]), n_margin=len(margin), margin_ids=[r['id'] for r in sorted(margin, key=lambda r: r['fitness'])[:5]], knobs=knobs,
                redundant_all_active=sum(1 for r in redundant if all(r['cases']['redundant']['active'])),
                redundant_rest=spread([min(r['cases']['redundant']['rest_range']) for r in redundant]))


def print_summary(a):
    rows = ps.load_rows(a.out_dir, 'evo-s*-i*-g*.jsonl')
    full = [r for r in rows if r['full']]
    print('%d candidates evaluated in %d generations; full passes (all 7 positives pass, 3 negatives fail): %d; fitness below 0.5: %d' % (
        len(rows), len({(r['shard'], r['island'], r['gen']) for r in rows}), len(full), sum(1 for r in rows if r['fitness'] < FULL_THRESHOLD)))
    per = {}
    for r in rows:
        key = (r['shard'], r['island'])
        per.setdefault(key, []).append(r)
    print('island: generations, best fitness, full passes')
    for key, rs in sorted(per.items()):
        print('  shard %d island %d: %d gens, best %.3f, full %d' % (key[0], key[1], len({r['gen'] for r in rs}), min(r['fitness'] for r in rs), sum(r['full'] for r in rs)))
    (a.out_dir/'evo-ensemble.json').write_text(json.dumps(sorted(full, key=lambda r: r['fitness']), indent=1))
    for r in sorted(rows, key=lambda r: r['fitness'])[:12]:
        c = r['cases']
        print('%.3f full=%s %s | nominal rest %s | redundant rest %s active %s gap_loss %.2f | %s' % (r['fitness'], r['full'], r['id'], ['%.1e' % x for x in c.get('nominal', {}).get('rest_range', [])],
              ['%.1e' % x for x in c.get('redundant', {}).get('rest_range', [])], c.get('redundant', {}).get('active'), c.get('redundant', {}).get('gap_loss', float('nan')),
              json.dumps({k: round(v, 4) for k, v in r['values'].items()})))
    m = margin_report(rows)
    fmt = lambda s, f: 'none' if s is None else ' '.join(f % v for v in s)
    print('nominal passers %d: rest range (min 10%% median 90%% max) %s | window 2 max frequency %s | with margin (rest < 7e-5, window 2 <= 1.95 Hz): %d %s' % (
        m['n_nominal'], fmt(m['rest'], '%.1e'), fmt(m['freq2'], '%.3f'), m['n_margin'], m['margin_ids']))
    print('redundant case: candidates with all three active windows passing %d; redundant rest range spread %s' % (m['redundant_all_active'], fmt(m['redundant_rest'], '%.1e')))
    for k, s in m['knobs'].items():
        print('  %s among nominal passers (min 10%% median 90%% max): %s' % (k, fmt(s, '%.3f')))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--run-dir', type=Path, required=True)
    p.add_argument('--out-dir', type=Path, required=True)
    p.add_argument('--elite-dir', type=Path, help='E181 output directory: island means are farthest-first elites of its explore files (default: random means)')
    p.add_argument('--init-evo', type=Path, help='output directory of an earlier evolution run: island means are farthest-first elites of its generation files (by fitness); overrides --elite-dir')
    p.add_argument('--hours', type=float, default=6.5)
    p.add_argument('--batch', type=int, default=64, help='population size and stage-A batch')
    p.add_argument('--small', type=int, default=16, help='stage-B batch')
    p.add_argument('--shard', type=int, default=0)
    p.add_argument('--shards', type=int, default=1)
    p.add_argument('--seed', type=int, default=183)
    p.add_argument('--sigma0', type=float, default=.1)
    p.add_argument('--patience', type=int, default=12)
    p.add_argument('--init-values', help='JSON dict of coordinate values: island 0 of shard 0 starts there, the other islands and shards at jittered copies (overrides --init-evo and --elite-dir); "e190" uses the designed start of E190')
    p.add_argument('--space', choices=sorted(SPACES), default='e183', help='coordinate set (e183: 13 coordinates; e186: e183 plus a scale of ASEL\'s whole wired output; e187: e186 with far lower ranges of the wired scales)')
    p.add_argument('--summary', action='store_true')
    a = p.parse_args()
    a.space = SPACES[a.space]
    if a.init_values == 'e190':
        a.init_values = json.dumps(E190_START)
    a.out_dir.mkdir(parents=True, exist_ok=True)
    if a.summary:
        print_summary(a)
        return 0
    from scripts import benchmark_gpu_rollout as bg
    env = bg.setup(a.run_dir)
    evolve(make_runner(env, a.space), a)
    return 0


if __name__ == '__main__':
    sys.exit(main())
