"""E149: trained (black-box overfit) stop-specific worm on the E146 best configuration.

Goal (user): a working worm, fitted to the behavior protocol itself. The E146/E147/E148 probes moved only five global knobs and plateaued (rest window 2.5e-4 rad against 1e-4,
settling about 10.5 s, diacetyl-only collapse tied to the shared relay-to-RMDR edges). Here a sparse set of log-scale coordinates is trained on top of the E146 best configuration
(a=1020, later-edge scales [3, 3.75], gain 320, SHK1 -0.04): the stop-route edges, every chemical edge into the stop-route relay neurons (first 50), and up to 12 channel densities of each of the target and the relays, each inside a declared bound (edges x1/300..x300, densities x1/3..x3). Optimizer: separable CMA-ES (diagonal covariance, own implementation, seeded, so a
relaunch replays cached results). Loss = rest depth + per-window gait failure + frequency headroom over the real H1.2 protocols: nominal (stop and start cues), stop-blocked
(diacetyl only) and, for candidates that pass those, no-cue; plus a small L2 penalty on the coordinates. Stop-blocked is measured only for candidates whose nominal rest/pre loss is
below 1.0 (others get the nominal loss plus 10). Stop-specific = pre-cue window passes, rest <= 1e-4 rad, no-cue and stop-blocked keep the gait in every active window.
Admission allowance 180 min from the first launch checked per generation; the generation in flight, the noise ensemble (up to three stop-specific candidates, 8 seeds, three
protocols) and the audit are not time-limited. Trained vectors are stored in candidates.json with coordinate labels. No restart, start-route, H1.2 or biological claim.
Sub-commands: run, task, report, reaudit.
"""
import argparse
import hashlib
import json
import math
from pathlib import Path
import sys
import time

import numpy as np

from scripts import behavior_scoreboard as sb
from scripts import evoked_drive as ed
from scripts import gait_ensemble as ge
from scripts import gait_hops as gp
from scripts import gait_sensitivity as gs
from scripts import replay_gait_restart as rr
from scripts import stop_search as ss

MODULE = 'scripts.stop_fit'
BASE = gp.mk_cfg(1020., [3., 3.75], 320., {'SHK1': -.04})
EDGE_BOUND, CHANNEL_BOUND = math.log(300.), math.log(3.)
MAX_EDGES, CHANNELS_PER_NEURON = 50, 12
POPULATION = 16
SIGMA0 = .005          # E149 used .05, which destroyed the stop in every sampled candidate
PROMISING = 1.
UNKNOWN_PENALTY = 10.
L2 = .02
ALLOWANCE_MIN = 180.
MAX_GENERATIONS = 200
FLAT_GENERATIONS = 6     # end early if none of the first generations has a promising candidate (flat landscape, as in E149)
FINAL_CANDIDATES, FINAL_SEEDS = 3, 8
PROTOCOLS = ('nominal', 'stop-blocked', 'no-cue')


# ---------------------------------------------------------------- coordinates

def coordinate_table(masks, routes):
    """Trainable log-scale coordinates: stop-route edges, all chemical edges into the relays, then relay/target channel densities (capped)."""
    ids = list(masks['ids'])
    chem, chan = np.asarray(masks['chemical'], bool), np.asarray(masks['channels'], bool)
    ei, ci = np.nonzero(chem), np.nonzero(chan)
    edge_index = {(int(p), int(q)): k for k, (p, q) in enumerate(zip(*ei))}
    chan_index = {(int(n), int(c)): k for k, (n, c) in enumerate(zip(*ci))}
    n_chan = int(chan.sum())
    levels = ed.levels_of(routes['stop'])
    relays = sorted({n for level in levels[1:-1] for n in level})
    target = sorted(levels[-1])
    edges = [tuple(e) for e in routes['stop']['later']] + [tuple(e) for e in routes['stop']['hop1']]
    edges += [(int(r), int(q)) for r in relays for q in np.nonzero(chem[r])[0]]
    seen, table = set(), []
    for post, pre in edges:
        if (post, pre) not in seen and (post, pre) in edge_index:
            seen.add((post, pre))
            table.append(dict(kind='edge', index=n_chan + edge_index[(post, pre)], bound=EDGE_BOUND, label=f'{ids[pre]}->{ids[post]}'))
    table = table[:MAX_EDGES]
    names = getattr(gs, 'CHANNEL_NAMES', None)
    for n in target + relays:
        for c in np.nonzero(chan[n])[0][:CHANNELS_PER_NEURON]:
            table.append(dict(kind='channel', index=chan_index[(n, int(c))], bound=CHANNEL_BOUND, label=f"{ids[n]}:{names[c] if names else c}"))
    return table


def decode(z, table):
    """Sparse joint-fit offsets [[index, value], ...] from normalized coordinates in [-1, 1]."""
    return [[int(t['index']), round(float(v)*t['bound'], 4)] for v, t in zip(z, table) if abs(v) * t['bound'] >= 5e-5]


def offsets_key(offsets):
    return hashlib.sha1(json.dumps(offsets).encode()).hexdigest()[:12]


def fit_row(offsets, protocol, routes, noise=None):
    cfg = dict(BASE, noise=noise)
    row = gp.make_row('E149', protocol, cfg, routes)
    row.update(id=f'F__{offsets_key(offsets)}{"" if not noise else "_n%d" % noise["seed"]}__{protocol}', kind='stop-fit', sparse_offsets=offsets)
    return row


# ---------------------------------------------------------------- separable CMA-ES

class SepCMA:
    def __init__(self, n, popsize=POPULATION, sigma=SIGMA0, seed=1, bound=1.):
        self.n, self.lam, self.sigma, self.bound = n, popsize, sigma, bound
        self.rng = np.random.default_rng(seed)
        mu = popsize // 2
        w = np.log(mu + .5) - np.log(np.arange(1, mu + 1))
        self.w, self.mu = w/w.sum(), mu
        self.mueff = 1./np.sum(self.w**2)
        m = self.mueff
        self.cs = (m + 2)/(n + m + 5)
        self.ds = 1 + 2*max(0., math.sqrt((m - 1)/(n + 1)) - 1) + self.cs
        self.cc = (4 + m/n)/(n + 4 + 2*m/n)
        scale = (n + 2)/3.
        self.c1 = min(1., scale*2./((n + 1.3)**2 + m))
        self.cmu = min(1. - self.c1, scale*2.*(m - 2 + 1./m)/((n + 2)**2 + m))
        self.chi = math.sqrt(n)*(1 - 1./(4*n) + 1./(21*n*n))
        self.mean, self.c, self.ps, self.pc, self.g = np.zeros(n), np.ones(n), np.zeros(n), np.zeros(n), 0

    def ask(self):
        z = self.rng.standard_normal((self.lam, self.n))
        x = self.mean + self.sigma*np.sqrt(self.c)*z
        return np.clip(x, -self.bound, self.bound)

    def tell(self, x, loss):
        order = np.argsort(np.asarray(loss, float), kind='stable')[:self.mu]
        y = (x[order] - self.mean)/self.sigma
        yw = self.w @ y
        self.mean = self.mean + self.sigma*yw
        self.ps = (1 - self.cs)*self.ps + math.sqrt(self.cs*(2 - self.cs)*self.mueff)*yw/np.sqrt(self.c)
        self.g += 1
        hs = float(np.linalg.norm(self.ps)/math.sqrt(1 - (1 - self.cs)**(2*self.g)) < (1.4 + 2./(self.n + 1))*self.chi)
        self.pc = (1 - self.cc)*self.pc + hs*math.sqrt(self.cc*(2 - self.cc)*self.mueff)*yw
        self.c = ((1 - self.c1 - self.cmu)*self.c + self.c1*(self.pc**2 + (1 - hs)*self.cc*(2 - self.cc)*self.c)
                  + self.cmu*(self.w @ (y**2)))
        self.sigma *= math.exp(self.cs/self.ds*(np.linalg.norm(self.ps)/self.chi - 1))
        self.sigma = min(self.sigma, 1.)


# ---------------------------------------------------------------- loop (injected evaluator)

class Fit:
    def __init__(self, routes, table, evaluate, expired, seed=1, popsize=POPULATION, sigma=SIGMA0):
        self.routes, self.table, self.evaluate, self.expired = routes, table, evaluate, expired
        self.es = SepCMA(len(table), popsize, sigma=sigma, seed=seed)
        self.records, self.history, self.candidates = {}, [], {}

    def measure(self, pairs):
        rows = []
        for offsets, protocol in pairs:
            row = fit_row(offsets, protocol, self.routes)
            self.candidates[offsets_key(offsets)] = offsets
            if row['id'] not in self.records and all(r['id'] != row['id'] for r in rows):
                rows.append(row)
        if rows:
            self.records.update(self.evaluate(rows))
        return len(rows)

    def score(self, offsets):
        get = lambda p: self.records.get(fit_row(offsets, p, self.routes)['id'])
        return ss.partial_score(get('nominal'), get('stop-blocked'), get('no-cue'))

    def generation(self):
        x = self.es.ask()
        offsets = [decode(z, self.table) for z in x]
        n_nominal = self.measure([(o, 'nominal') for o in offsets])
        promising = [o for o in offsets if self.score(o)['rest_pre'] <= PROMISING]
        n_blocked = self.measure([(o, 'stop-blocked') for o in promising])
        ready = [o for o in promising if (lambda s: s['pre_pass'] and s['blocked_pass'] and s['rest_range_rad'] <= gp.REST)(self.score(o))]
        n_no_cue = self.measure([(o, 'no-cue') for o in ready])
        loss = []
        for z, o in zip(x, offsets):
            s = self.score(o)
            base = s['total'] if o in promising else s['rest_pre'] + UNKNOWN_PENALTY
            loss.append(base + L2*float(np.mean(z**2)))
        self.es.tell(x, loss)
        best = min(range(len(loss)), key=lambda i: (loss[i], offsets_key(offsets[i])))
        self.history.append(dict(generation=self.es.g, runs=dict(nominal=n_nominal, stop_blocked=n_blocked, no_cue=n_no_cue), best_loss=round(loss[best], 4),
                                 best=offsets_key(offsets[best]), median_loss=round(float(np.median(loss)), 4), sigma=round(float(self.es.sigma), 4),
                                 specific=sum(self.score(o)['specific'] for o in offsets)))

    def run(self, max_generations=MAX_GENERATIONS, flat_generations=FLAT_GENERATIONS):
        self.measure([([], protocol) for protocol in PROTOCOLS])
        self.flat = False
        while self.es.g < max_generations and not self.expired():
            self.generation()
            if self.es.g == flat_generations and not sum(h['runs']['stop_blocked'] for h in self.history):
                self.flat = True
                break
        return self.history

    def specific(self):
        out = [(self.score(o), k) for k, o in self.candidates.items() if self.score(o)['specific']]
        return sorted(out, key=lambda x: (x[0]['total'], x[1]))

    def finalize(self):
        pairs = []
        for _, key in self.specific()[:FINAL_CANDIDATES]:
            for seed in range(101, 101 + FINAL_SEEDS):
                noise = dict(sigma_edges=ss.FINAL_NOISE[0], sigma_dens=ss.FINAL_NOISE[1], seed=seed)
                pairs += [(self.candidates[key], protocol, noise) for protocol in PROTOCOLS]
        rows = [fit_row(o, p, self.routes, n) for o, p, n in pairs]
        rows = [r for r in rows if r['id'] not in self.records]
        if rows:
            self.records.update(self.evaluate(rows))
        return len(pairs)


# ---------------------------------------------------------------- audit

def audit(root, check=True):
    root = Path(root)
    if check:
        (check if callable(check) else rr.verify)(root)
    tasks = ss.load_tasks(root)
    records, problems, hashes = {}, [], {}
    for task in tasks:
        p = root/'results'/(task['id']+'.json')
        if not p.exists():
            problems.append('Missing '+task['id'])
            continue
        hashes[str(p)] = sb.digest(p)
        r = ed.read(p)
        if r.get('status') != 'ok' or ed.changed_fields(task, r):
            problems.append(f"Task/result mismatch or worker error {task['id']}: status {r.get('status')}, error {r.get('error')}, changed fields {ed.changed_fields(task, r)}")
            continue
        records[task['id']] = r
    by_key = {}
    for r in records.values():
        key = offsets_key(r['sparse_offsets'])
        if (r['cfg'].get('noise') or None) is None:
            by_key.setdefault(key, dict(offsets=r['sparse_offsets']))[r['protocol']] = r
    scored = []
    for key, d in by_key.items():
        if d.get('nominal'):
            scored.append(dict(key=key, offsets=d['offsets'], **ss.partial_score(d.get('nominal'), d.get('stop-blocked'), d.get('no-cue'))))
    scored.sort(key=lambda x: (x['total'] if x['blocked'] is not None else 1e9, x['key']))
    specific = [x for x in scored if x['specific']]
    noise = {}
    for x in specific[:FINAL_CANDIDATES]:
        seeds = {}
        for r in records.values():
            n = r['cfg'].get('noise')
            if n and offsets_key(r['sparse_offsets']) == x['key']:
                seeds.setdefault(n['seed'], {})[r['protocol']] = r
        sc = [ss.partial_score(p['nominal'], p['stop-blocked'], p['no-cue']) for p in seeds.values() if set(p) == set(PROTOCOLS)]
        noise[x['key']] = dict(seeds=len(sc), specific=sum(s['specific'] for s in sc), rest_over_limit=sum(1 for s in sc if s['rest_range_rad'] > gp.REST))
    fit = ed.read(root/'search.json') if (root/'search.json').exists() else None
    coordinates = ed.read(root/'coordinates.json') if (root/'coordinates.json').exists() else []
    return dict(experiment='E149', audit_complete=True, execution_complete=not any(p.startswith('Missing') for p in problems), integrity_passed=not problems, problems=problems,
                tasks=len(tasks), candidates_measured=len(scored), top=scored[:15], specific=specific, noise=noise, fit=fit, coordinates=coordinates, result_sha256=hashes,
                trained_parameters=True, behavior_qualified=False,
                unavailable=['Raw trajectories', 'Separable CMA-ES from one seed is not exhaustive', 'Trained vectors are probes of one fit, not qualified parents',
                             'No restart, start route, H1.2 or biological claim'])


def label(offsets, coordinates):
    names = {c['index']: c['label'] for c in coordinates}
    return {names.get(i, str(i)): v for i, v in offsets}


def markdown(result):
    f = result.get('fit') or {}
    lines = ['# E149 digest', '', f"tasks {result['tasks']}, candidates measured {result['candidates_measured']}, execution complete {result['execution_complete']}, integrity {result['integrity_passed']}, "
             f"problems {len(result['problems'])}: {result['problems'][:3]}", '',
             f"stop-specific candidates: {len(result['specific'])}; generations {len(f.get('history', []))}; stopped: {f.get('stopped')}; coordinates {len(result['coordinates'])}", '']
    short = lambda x: f"total {x['total']:.2f} (rest {x['rest']}, pre {x['pre']}, blocked {x['blocked']}, no-cue {x['no_cue']}), rest range {x.get('rest_range_rad')}"
    lines += ['## Stop-specific candidates (best first)', '']
    lines += [f"- {x['key']}: {short(x)}; changed {label(x['offsets'], result['coordinates'])}" for x in result['specific'][:5]] or ['- none']
    lines += ['', '## Best measured candidates by loss', '']
    lines += [f"- {x['key']}: {short(x)}, complete {x['complete']}, nonzero coordinates {len(x['offsets'])}" for x in result['top'][:10]]
    lines += ['', '## Noise ensembles (E134 level 1)', ''] + ([f"- {k}: {v}" for k, v in result['noise'].items()] or ['- none run'])
    lines += ['', '## Generations', ''] + [f"- {h['generation']}: best {h['best_loss']} median {h['median_loss']} sigma {h['sigma']} specific {h['specific']} runs {h['runs']}" for h in f.get('history', [])]
    if result['top']:
        lines += ['', '## Best candidate changes', '', str(label(result['top'][0]['offsets'], result['coordinates']))]
    return '\n'.join(lines) + '\n'


# ---------------------------------------------------------------- run

def run(args):
    root, source = args.output_dir.resolve(), args.source.resolve()
    if root == source or source in root.parents or root in source.parents:
        raise ValueError('A separate output directory is required')
    root.mkdir(parents=True, exist_ok=True)
    import fcntl
    from scripts.experiment_records import capture_run_record
    with (root/'.lock').open('a+') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if (root/'receipt.json').exists() and ed.read(root/'receipt.json').get('all_steps_finished'):
            print('Already complete; use report. Nothing started.')
            return 0
        started = time.monotonic()
        if not (root/'manifest.json').exists():
            ed.prepare(root, source, lambda template, routes, ids: [fit_row([], 'nominal', routes)])
        if ed.read(root/'manifest.json')['source'] != str(source):
            raise ValueError('Continuation source mismatch')
        rr.verify(root)
        capture_run_record(root, ed.REPO, vars(args), phase='E149-stop-fit')
        end = ss.allowance_end(root, args.allowance_minutes)
        sb.write_json(root/'receipt.json', dict(status='running', all_steps_finished=False, audit_complete=False))
        masks = ed.ga.prepare(root, Path('/unused-no-vault-resolution'))
        routes = gp.build_routes(masks)
        table = coordinate_table(masks, routes)
        sb.write_json(root/'coordinates.json', table)
        cpu = sb.cpu_groups(args.workers)

        def evaluate(rows):
            ge.write_tasks(root, rows)
            state = gs.execute(root, rows, MODULE, cpu, float('inf'), False, started)
            if state['abort_reason']:
                raise RuntimeError(state['abort_reason'])
            out = {}
            for row in rows:
                rec = ed.read(root/'results'/(row['id']+'.json'))
                if rec.get('status') != 'ok' or ed.changed_fields(row, rec):
                    raise RuntimeError(f"Task {row['id']} failed or changed: {rec.get('error')}")
                out[row['id']] = rec
            return out
        fit = Fit(routes, table, evaluate, lambda: time.time() >= end, seed=args.seed, sigma=getattr(args, 'sigma', SIGMA0))
        error = None
        try:
            fit.run()
            stopped = 'flat landscape' if fit.flat else 'allowance' if fit.expired() else 'generation cap'
            fit.finalize()
        except Exception as exc:
            error, stopped = f'{type(exc).__name__}: {exc}', 'error'
        sb.write_json(root/'search.json', dict(history=fit.history, stopped=stopped, error=error, allowance_end_epoch_s=end, seed=args.seed))
        result = audit(root)
        sb.write_json(root/'audit.json', result)
        sb.write_json(root/'candidates.json', [dict(x, labeled=label(x['offsets'], table)) for x in (result['specific'][:10] or result['top'][:10])])
        (root/'digest.md').write_text(markdown(result))
        receipt = dict(status='finished', elapsed_minutes=(time.monotonic()-started)/60, all_steps_finished=bool(error is None and result['execution_complete'] and result['integrity_passed']),
                       audit_complete=True, stopped=stopped, error=error, specific=len(result['specific']), behavior_qualified=False)
        sb.write_json(root/'receipt.json', receipt)
        print(json.dumps(receipt))
        return 0 if receipt['all_steps_finished'] else 2


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('command', choices=['run', 'task', 'report', 'reaudit'])
    p.add_argument('--output-dir', '--run-dir', dest='output_dir', type=Path, required=True)
    p.add_argument('--source', type=Path, default=ed.SOURCE)
    p.add_argument('--workers', type=int, default=32)
    p.add_argument('--allowance-minutes', type=float, default=ALLOWANCE_MIN)
    p.add_argument('--seed', type=int, default=1)
    p.add_argument('--sigma', type=float, default=SIGMA0, help='initial step as a fraction of each coordinate bound')
    p.add_argument('--task-id')
    a = p.parse_args()
    if a.command == 'task':
        rr.verify(a.output_dir)
        a.run_dir = a.output_dir
        return gp.run_one(a)
    if a.command == 'reaudit':
        return ed.reaudit(a.output_dir, audit, markdown, ('scripts/stop_fit.py', 'scripts/stop_search.py', 'scripts/stop_diagnostic.py', 'scripts/evoked_drive.py'))
    if a.command == 'report':
        versions = ed.audit_versions(a.output_dir)
        name = f'audit_v{versions[-1]}.json' if versions else 'audit.json'
        print('audit file:', name)
        if (a.output_dir/name).exists():
            print(markdown(ed.read(a.output_dir/name)))
        for name in ['receipt.json'] + [f'receipt_v{v}.json' for v in versions]:
            if (a.output_dir/name).exists():
                print(name, json.dumps(ed.read(a.output_dir/name)))
        return 0
    return run(a)


if __name__ == '__main__':
    sys.exit(main())
