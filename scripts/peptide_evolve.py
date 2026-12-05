"""E183: CMA-ES over the E181 coordinates with a multi-case fitness (all H1.2 positive cases pass, negative cases fail), several islands, nothing else trained.

E181 explored the nominal protocol only; no candidate passed the redundant case, so none passed all positives. Here every candidate is evaluated on nominal and redundant first (stage A, the hardest pair); candidates
that pass both are evaluated on the other positive cases and the three negatives (stage B). Fitness (lower is better) is the sum over the seven positive cases of 0.002 x min(total, 30) if the case passes control, else
1 + 0.05 x min(total, 20) (2 if not evaluated), plus 1 for each negative case that passes control; a candidate that passes all ten criteria has fitness below 0.5 and counts as a full pass.
The search runs in the unit cube of the E181 coordinates (peptide_scan.decode maps it to gains, tau and the two wired scales; gains are exactly 0 below 0.2). Population 64 (one GPU batch), standard (mu/mu_w, lambda)-CMA-ES with
clipped samples; an island restarts (next farthest-first elite of an E181 output directory as the new mean, or a random mean) when the best fitness has not improved for --patience generations or sigma is below 1e-3.
Shards use different islands (island k of shard s starts from elite number k x shards + s). Generation files and the CMA state are written after every generation (resumable); the time allowance ends the search, not the evaluation
of a generation. Nothing here is biological evidence; the rest-window criterion (1e-4 rad) is not relaxed.
"""
import argparse
import json
import os
from pathlib import Path
import sys
import time

import numpy as np

from scripts import peptide_scan as ps

STAGE_A = ('nominal', 'redundant')
STAGE_B = ('repeat', 'long-rest', 'onset-shift', 'dose-low', 'dose-high', 'no-cue', 'start-blocked', 'stop-blocked')
FULL_THRESHOLD = .5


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
        return .002*min(row['total'], 30.) if row['control'] else 1. + .05*min(row['total'], 20.)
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


def elite_means(elite_dir, n=300, k=64):
    rows = [r for r in ps.load_rows(elite_dir, 'explore-*.jsonl') if r.get('u') is not None and not r.get('error')]
    rows = sorted(rows, key=ps.score)[:n]
    return [np.array(rows[i]['u'], float) for i in farthest_first([r['u'] for r in rows], k)]


def island_mean(a, island, rng):
    means = elite_means(a.elite_dir) if a.elite_dir else []
    k = island*a.shards + a.shard
    return means[k % len(means)] if means else rng.random(ps.D)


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
        vals = [ps.decode(u) for u in x]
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
        print('%.3f full=%s %s | nominal rest %s | redundant rest %s | %s' % (r['fitness'], r['full'], r['id'], ['%.1e' % x for x in c.get('nominal', {}).get('rest_range', [])],
              ['%.1e' % x for x in c.get('redundant', {}).get('rest_range', [])], json.dumps({k: round(v, 3) for k, v in r['values'].items()})))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--run-dir', type=Path, required=True)
    p.add_argument('--out-dir', type=Path, required=True)
    p.add_argument('--elite-dir', type=Path, help='E181 output directory: island means are farthest-first elites of its explore files (default: random means)')
    p.add_argument('--hours', type=float, default=6.5)
    p.add_argument('--batch', type=int, default=64, help='population size and stage-A batch')
    p.add_argument('--small', type=int, default=16, help='stage-B batch')
    p.add_argument('--shard', type=int, default=0)
    p.add_argument('--shards', type=int, default=1)
    p.add_argument('--seed', type=int, default=183)
    p.add_argument('--sigma0', type=float, default=.1)
    p.add_argument('--patience', type=int, default=12)
    p.add_argument('--summary', action='store_true')
    a = p.parse_args()
    a.out_dir.mkdir(parents=True, exist_ok=True)
    if a.summary:
        print_summary(a)
        return 0
    from scripts import benchmark_gpu_rollout as bg
    from scripts import gait_route as gr
    from r_elegans.brain.peptide_bank import build_bank
    env = bg.setup(a.run_dir)
    ids = list(env['masks']['ids'])
    fixed = env['run_ctx']['fixed']
    bank = build_bank(ids, np.asarray(fixed.release_threshold_mV), np.asarray(fixed.release_slope_mV), ps.GROUPS)
    offsets = [np.asarray(gr.edge_offsets(env['masks'], [(ids.index(post), ids.index(pre))], 1.)) for post, pre in (('RMDR', 'RIAR'), ('RIAR', 'ASEL'))]
    evolve(ps.Runner(env, bank, offsets), a)
    return 0


if __name__ == '__main__':
    sys.exit(main())
