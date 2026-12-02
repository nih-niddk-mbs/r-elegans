"""E146: three-hour hill-climbing search for a deep, specific stop (fixed E134 base, route/gain/channel probes; nothing trained).

E144/E145 setting: the E141 recipe stops the gait (a=256, b=6, gain=1000, SHK1 -0.04) but holds 3e-4 rad in the H1.2 rest window (criterion 1e-4), runs 0.004 Hz under the
1.98 Hz gate edge, and loses the gait after the diacetyl start cue even when the stop cue is blocked. Goal: ensembles of configurations that are stop-specific:
  nominal        stop cue 40-42 s, start cue 58-60 s: pre-cue window passes the gait gate with frequency headroom, H1.2 rest window (48-58 s) <= 1e-4 rad
  stop-blocked   diacetyl start cue only: the gait must survive in every active window (68-78, 78-88 s)
  no-cue         no cue: the gait must survive in every active window
Stage 0 reruns the E145 one-factor grid (15 configurations x nominal/start-blocked/stop-blocked/no-cue; recipe stop-blocked and no-cue also save the stop-route reductions).
Search: three hill-climbing chains from the best stage-0 configurations. Each round measures one-step moves (hop-1 scale a, later-edge scales b - scalar or per edge, gain, the seven
channel knobs; step sizes grow when stale) with nominal and stop-blocked runs (a nominal-only ranking cannot see a knob that removes the diacetyl collapse), then no-cue runs for configurations that pass both; the move with the
lowest loss is taken when it improves by 0.02. Loss = rest depth (log10 of range / 0.7e-4) + per-window gait failure (amplitude, frequency) + frequency headroom (1.68-1.94 Hz preferred),
summed over nominal pre-cue, stop-blocked and no-cue windows. Chains end after three stale rounds and are reseeded from unused configurations.
Time: the admission allowance (default 180 min from the first launch, stored in allowance.json) is checked at round starts; the round in flight completes. The search is a deterministic
replay of cached results, so a relaunch continues without changed choices. Final stage: for up to three stop-specific configurations, eight noise seeds at the first E134 noise level x
the three protocols. Final validation and the audit are not time-limited. Diagnostic probes only: no restart, H1.2 or biological claim.
Sub-commands: run, task, report, reaudit.
"""
import argparse
import json
import math
from pathlib import Path
import sys
import time

import numpy as np

from scripts import behavior_scoreboard as sb
from scripts import evoked_drive as ed
from scripts import gait_ensemble as ge
from scripts import gait_h12 as gh
from scripts import gait_hops as gp
from scripts import gait_sensitivity as gs
from scripts import replay_gait_restart as rr
from scripts import stop_diagnostic as sd

MODULE = 'scripts.stop_search'
ALLOWANCE_MIN = 180.
CHAINS = 3
STALE_LIMIT = 3
MAX_ROUNDS = 40
MIN_GAIN = .02
READY = .05
MOVE_FACTORS = ((.8, 1.25), (.5, 2.), (.25, 4.))
KNOB_STEPS = (.02, .04, .06)
KNOB_LIMIT = .08
A_RANGE, B_RANGE, GAIN_RANGE = (1., 1024.), (.5, 32.), (100., 10000.)
HZ_LO, HZ_HI = 1.68, 1.94
REST_TARGET = .7*gp.REST
FINAL_CANDIDATES = 3
FINAL_SEEDS = 8
FINAL_NOISE = gh.NOISE_LEVELS[0]
PROTOCOLS = ('nominal', 'stop-blocked', 'no-cue')


def r3(x):
    return float('%.3g' % x)


def row_id(cfg, protocol):
    return 'H__' + gp.cfg_tag(cfg) + '__' + protocol


# ---------------------------------------------------------------- pure: loss

def window_loss(w):
    """0 when the active window passes the gait gate; otherwise 1 plus the amplitude shortfall and the frequency error."""
    if w['passed']:
        return 0.
    amp = np.maximum(np.asarray(w['amplitudes'], float), 1e-7)
    floor = np.asarray(w['amplitude_floor'], float)
    amplitude = float(np.mean(np.maximum(0., np.log(floor/amp))))
    frequency = float(np.mean([abs(math.log(f/1.8)) if f else 1. for f in w['frequency_hz']]))
    return 1. + amplitude + frequency


def headroom_loss(w):
    """Passing windows still pay for frequencies near the gate edges."""
    freqs = [f for f in w['frequency_hz'] if f]
    if not w['passed'] or not freqs:
        return 0.
    hz = float(np.median(freqs))
    return max(0., hz - HZ_HI)/.04 + max(0., HZ_LO - hz)/.04


def windows_loss(m, indices):
    return float(sum(window_loss(m['on'][i]) + headroom_loss(m['on'][i]) for i in indices))


def partial_score(nominal=None, blocked=None, no_cue=None):
    """Loss parts from the runs measured so far; missing runs count as unmeasured (0) and `complete` is False."""
    out = dict(rest=None, pre=None, blocked=None, no_cue=None)
    if nominal:
        m = nominal['metrics']
        rest = m['off'][0]['maximum_raw_joint_range_rad']
        out.update(rest=max(0., math.log10(max(rest, 1e-12)/REST_TARGET)), pre=windows_loss(m, (0,)), rest_range_rad=rest)
    if blocked:
        out['blocked'] = windows_loss(blocked['metrics'], (1, 2))
    if no_cue:
        out['no_cue'] = windows_loss(no_cue['metrics'], (1, 2))
    out['total'] = float(sum(v or 0. for k, v in out.items() if k in ('rest', 'pre', 'blocked', 'no_cue')))
    out['rest_pre'] = float((out['rest'] or 0.) + (out['pre'] or 0.))
    out['complete'] = bool(nominal and blocked and no_cue)
    out['pre_pass'] = bool(nominal and nominal['metrics']['on'][0]['passed'])
    out['blocked_pass'] = bool(blocked and all(w['passed'] for w in blocked['metrics']['on'][1:]))
    if nominal and blocked and no_cue:
        gates = [nominal['metrics']['on'][0]['passed']] + [w['passed'] for r in (blocked, no_cue) for w in r['metrics']['on'][1:]]
        out['specific'] = bool(all(gates) and out['rest_range_rad'] <= gp.REST)
    else:
        out['specific'] = False
    return out


# ---------------------------------------------------------------- pure: moves and rows

def moves(cfg, n_later, stale=0):
    lo, hi = MOVE_FACTORS[min(stale, len(MOVE_FACTORS) - 1)]
    step = KNOB_STEPS[min(stale, len(KNOB_STEPS) - 1)]
    out = []

    def add(**kw):
        out.append(gp.mk_cfg(kw.get('a', cfg['a']), kw.get('b', cfg['b']), kw.get('gain', cfg['gain']), kw.get('knobs', cfg['knobs']), cfg.get('start'), cfg.get('noise')))
    for f in (lo, hi):
        a, gain = r3(cfg['a']*f), r3(cfg['gain']*f)
        if A_RANGE[0] <= a <= A_RANGE[1]:
            add(a=a)
        if GAIN_RANGE[0] <= gain <= GAIN_RANGE[1]:
            add(gain=gain)
        if isinstance(cfg['b'], list):
            for i in range(len(cfg['b'])):
                v = list(cfg['b'])
                v[i] = r3(v[i]*f)
                if B_RANGE[0] <= v[i] <= B_RANGE[1]:
                    add(b=v)
        else:
            b = r3(cfg['b']*f)
            if B_RANGE[0] <= b <= B_RANGE[1]:
                add(b=b)
            for i in range(n_later if n_later > 1 else 0):
                v = [cfg['b']]*n_later
                v[i] = b
                if B_RANGE[0] <= b <= B_RANGE[1]:
                    add(b=v)
    for name in gp.KNOBS:
        for sign in (1, -1):
            value = round(cfg['knobs'].get(name, 0.) + sign*step, 4)
            if abs(value) <= KNOB_LIMIT + 1e-9:
                add(knobs=dict(cfg['knobs'], **{name: value}))
    seen, unique = {gp.cfg_tag(cfg)}, []
    for c in out:
        if gp.cfg_tag(c) not in seen:
            seen.add(gp.cfg_tag(c))
            unique.append(c)
    return unique


def search_row(cfg, protocol, routes):
    row = gp.make_row('E146', protocol, cfg, routes)
    row.update(kind='stop-search')
    if cfg == gp.mk_cfg(**sd.RECIPE) and protocol in ('stop-blocked', 'no-cue'):
        row['drive_probe'] = ed.make_probe(routes['stop'], 'stop')
    return row


def settle_grid():
    """Settling-speed lever on the E146 best configuration: NCA 0-0.02 at SHK1 -0.04 and -0.02 (E145: NCA +0.02 with SHK1 -0.02 settled in 7.97 s but had no gait)."""
    base = dict(a=1020., b=[3., 3.75], gain=320.)
    return [(f'NCA{nca:+.3f}_SHK1{shk:+.2f}', dict(base, knobs=dict({'SHK1': shk}, **({'NCA': nca} if nca else {}))))
            for shk in (-.04, -.02) for nca in (0., .005, .01, .015, .02)]


def cliff_grid():
    """E147: the gait vanishes between NCA +0.010 and +0.015 (SHK1 -0.04); scan that interval, plus lower gain at NCA +0.010."""
    base = dict(a=1020., b=[3., 3.75])
    fine = [(f'NCA{nca:+.4f}_g320', dict(base, gain=320., knobs={'SHK1': -.04, 'NCA': nca})) for nca in (.0105, .011, .0115, .012, .0125, .013, .0135, .014)]
    return fine + [(f'NCA+0.0100_g{g:g}', dict(base, gain=g, knobs={'SHK1': -.04, 'NCA': .01})) for g in (200., 250.)]


GRIDS = {'settle': settle_grid, 'cliff': cliff_grid}


def stage0_cfgs(grid=None):
    """The E145 one-factor grid plus three seeds near its closest stop-specific configuration (b=3), or a named grid."""
    if grid:
        return [(label, gp.mk_cfg(spec['a'], spec['b'], spec['gain'], spec['knobs'])) for label, spec in GRIDS[grid]()]
    extra = [('b4', dict(sd.RECIPE, b=4.)), ('a1020b3', dict(sd.RECIPE, a=1020., b=3.)), ('b3-SHK1-.06', dict(sd.RECIPE, b=3., knobs={'SHK1': -.06}))]
    return [(label, gp.mk_cfg(spec['a'], spec['b'], spec['gain'], spec['knobs'])) for label, spec in sd.variants() + extra]


def stage0_rows(routes, grid=None):
    return [search_row(cfg, protocol, routes) for _, cfg in stage0_cfgs(grid) for protocol in sd.PROTOCOLS]


def noise_cfg(cfg, seed):
    return dict(cfg, noise=dict(sigma_edges=FINAL_NOISE[0], sigma_dens=FINAL_NOISE[1], seed=seed))


# ---------------------------------------------------------------- orchestration (injected evaluator)

class Search:
    def __init__(self, routes, evaluate, expired):
        self.routes, self.evaluate, self.expired = routes, evaluate, expired
        self.n_later = len(routes['stop']['later'])
        self.records, self.cfgs, self.log, self.chains = {}, {}, [], []

    def measure(self, pairs):
        """Run the missing (configuration, protocol) rows as one batch."""
        rows = []
        for c, protocol in pairs:
            self.cfgs[gp.cfg_tag(c)] = c
            if row_id(c, protocol) not in self.records and all(r['id'] != row_id(c, protocol) for r in rows):
                rows.append(search_row(c, protocol, self.routes))
        if rows:
            self.records.update(self.evaluate(rows))
        return len(rows)

    def score(self, cfg):
        get = lambda p: self.records.get(row_id(cfg, p))
        return partial_score(get('nominal'), get('stop-blocked'), get('no-cue'))

    def pool(self, exclude=()):
        scored = [(self.score(c), tag) for tag, c in self.cfgs.items()
                  if row_id(c, 'nominal') in self.records and row_id(c, 'stop-blocked') in self.records and tag not in exclude and not c.get('noise')]
        return sorted(scored, key=lambda x: (x[0]['total'], x[1]))

    def seed(self):
        """Best overall, then the best two that already stop (rest range <= 1e-3 rad), then the rest of the pool."""
        pool = self.pool()
        stopping = [x for x in pool if (x[0].get('rest_range_rad') or 1.) <= 1e-3]
        self.chains = []
        taken = set()
        for score, tag in ([pool[0]] if pool else []) + stopping[:2] + pool:
            if len(self.chains) == CHAINS:
                break
            if tag not in taken:
                taken.add(tag)
                self.chains.append(dict(cfg=self.cfgs[tag], score=score['total'], stale=0, done=False, history=[(tag, round(score['total'], 3))]))

    def visited(self):
        return {tag for c in self.chains for tag, _ in c['history']}

    def found(self):
        return sorted(((self.score(c), tag) for tag, c in self.cfgs.items() if not c.get('noise') and self.score(c)['specific']), key=lambda x: (x[0]['total'], x[1]))

    def round(self, number):
        active = [c for c in self.chains if not c['done']]
        for c in active:
            c['score'] = self.score(c['cfg'])['total']
        neighbours = {id(c): moves(c['cfg'], self.n_later, c['stale']) for c in active}
        n_ab = self.measure([(n, protocol) for c in active for n in neighbours[id(c)] for protocol in ('nominal', 'stop-blocked')])
        picked = {id(c): neighbours[id(c)] for c in active}
        ready = [n for c in active for n in picked[id(c)]
                 if self.score(n)['total'] <= READY or (self.score(n)['pre_pass'] and self.score(n)['blocked_pass'] and self.score(n)['rest_range_rad'] <= gp.REST)]
        n_c = self.measure([(n, 'no-cue') for n in ready])
        moved = []
        for c in active:
            best = min(picked[id(c)], key=lambda n: (self.score(n)['total'], gp.cfg_tag(n)), default=None)
            if best is not None and self.score(best)['total'] < c['score'] - MIN_GAIN:
                score = self.score(best)['total']
                c.update(cfg=best, score=score, stale=0)
                c['history'].append((gp.cfg_tag(best), round(score, 3)))
                moved.append(gp.cfg_tag(best))
            else:
                c['stale'] += 1
                if c['stale'] > STALE_LIMIT:
                    replacement = next(((s, t) for s, t in self.pool(self.visited())), None)
                    if replacement:
                        score, tag = replacement
                        c.update(cfg=self.cfgs[tag], score=score['total'], stale=0)
                        c['history'].append((tag, round(score['total'], 3)))
                    else:
                        c['done'] = True
        self.log.append(dict(round=number, runs=dict(nominal_and_stop_blocked=n_ab, no_cue=n_c), moved=moved,
                             chains=[(gp.cfg_tag(c['cfg']), round(c['score'], 3), c['stale'], c['done']) for c in self.chains], specific=len(self.found())))

    def run(self, seed_rows_cfgs, max_rounds=MAX_ROUNDS):
        self.measure([(c, protocol) for _, c in seed_rows_cfgs for protocol in sd.PROTOCOLS])
        self.seed()
        number = 0
        while self.chains and any(not c['done'] for c in self.chains) and not self.expired() and number < max_rounds:
            number += 1
            self.round(number)
        return self.log

    def final_rows(self):
        out = []
        for score, tag in self.found()[:FINAL_CANDIDATES]:
            out += [(tag, protocol, noise_cfg(self.cfgs[tag], seed)) for protocol in PROTOCOLS for seed in range(101, 101 + FINAL_SEEDS)]
        return out

    def finalize(self):
        rows = self.final_rows()
        self.measure([(cfg, protocol) for _, protocol, cfg in rows])
        return rows


# ---------------------------------------------------------------- audit

def load_tasks(root):
    return [ed.read(p) for p in sorted((Path(root)/'tasks').glob('*.json'))]


def noise_summary(records, tags):
    out = {}
    for tag in tags:
        seeds = {}
        for r in records.values():
            c = r['cfg']
            if c.get('noise') and gp.cfg_tag(dict(c, noise=None)) == tag:
                seeds.setdefault(c['noise']['seed'], {})[r['protocol']] = r
        complete = {s: p for s, p in seeds.items() if set(p) == set(PROTOCOLS)}
        scores = {s: partial_score(p['nominal'], p['stop-blocked'], p['no-cue']) for s, p in complete.items()}
        out[tag] = dict(seeds=len(complete), specific=sum(x['specific'] for x in scores.values()),
                        rest_over_limit=sum(1 for x in scores.values() if x.get('rest_range_rad', 1.) > gp.REST),
                        blocked_collapse=sum(1 for x in scores.values() if (x['blocked'] or 0.) > 0.))
    return out


def audit(root, check=True):
    root = Path(root)
    if check:
        (check if callable(check) else rr.verify)(root)
    tasks = load_tasks(root)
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
    by_cfg = {}
    for r in records.values():
        by_cfg.setdefault(gp.cfg_tag(r['cfg']), {})[r['protocol']] = r
    scored = []
    for tag, recs in by_cfg.items():
        if recs.get('nominal') and not recs['nominal']['cfg'].get('noise'):
            scored.append(dict(tag=tag, cfg=recs['nominal']['cfg'], **partial_score(recs.get('nominal'), recs.get('stop-blocked'), recs.get('no-cue'))))
    scored.sort(key=lambda x: (x['total'] if x['blocked'] is not None else 1e9, x['tag']))
    specific = [x for x in scored if x['specific']]
    stage0 = []
    for label, cfg in stage0_cfgs(ed.read(root/'grid.json')['grid'] if (root/'grid.json').exists() else None):
        recs = {p: records.get(row_id(cfg, p)) for p in sd.PROTOCOLS}
        if all(recs.values()):
            stage0.append(sd.config_row(label, recs))
    route = sd.route_report(records, problems)
    search = ed.read(root/'search.json') if (root/'search.json').exists() else None
    return dict(experiment='E146', audit_complete=True, execution_complete=not any(p.startswith('Missing') for p in problems), integrity_passed=not problems, problems=problems,
                tasks=len(tasks), configs_measured=len(scored), top=scored[:20], specific=specific, stage0=stage0, recipe_route=route, search=search,
                noise=noise_summary(records, [x['tag'] for x in specific[:FINAL_CANDIDATES]]), result_sha256=hashes, parameter_changes=0, behavior_qualified=False,
                unavailable=['Raw trajectories (only the recipe stop-blocked/no-cue 0.05 s reductions are saved)',
                             'Hill-climbing from three chains is not an exhaustive search; a stop-specific probe is not a trained or qualified parent',
                             'No restart, start route, H1.2 or biological claim'])


def short(x):
    return f"total {x['total']:.2f} (rest {x['rest']}, pre {x['pre']}, blocked {x['blocked']}, no-cue {x['no_cue']}), rest range {x.get('rest_range_rad')}"


def markdown(result):
    lines = ['# E146 digest', '', f"tasks {result['tasks']}, configurations measured {result['configs_measured']}, execution complete {result['execution_complete']}, integrity {result['integrity_passed']}, "
             f"problems {len(result['problems'])}: {result['problems'][:3]}", '']
    s = result.get('search') or {}
    lines.append(f"stop-specific configurations: {len(result['specific'])}; search rounds {len(s.get('log', []))}, stopped: {s.get('stopped')}")
    lines += ['', '## Stop-specific configurations (best first)', '']
    lines += [f"- {x['tag']}: {short(x)}" for x in result['specific'][:10]] or ['- none']
    lines += ['', '## Best measured configurations by loss (stop-blocked measured)', '']
    lines += [f"- {x['tag']}: {short(x)}, complete {x['complete']}" for x in result['top'][:12]]
    lines += ['', '## Noise ensembles of the best stop-specific configurations (E134 level 1)', '']
    lines += [f"- {tag}: {v}" for tag, v in result['noise'].items()] or ['- none run']
    lines += ['', '## Search log', '']
    lines += [f"- round {r['round']}: runs {r['runs']}, moved {len(r['moved'])}, specific {r['specific']}, chains {r['chains']}" for r in s.get('log', [])]
    lines += ['', sd.markdown(dict(result, configs=result['stage0'], stop_specific=[], diacetyl_silences=[r['label'] for r in result['stage0'] if r['diacetyl_alone_silences_gait']])).split('\n', 3)[3]]
    return '\n'.join(lines) + '\n'


# ---------------------------------------------------------------- run

def allowance_end(root, minutes):
    path = root/'allowance.json'
    if not path.exists():
        sb.write_json(path, dict(start_epoch_s=time.time(), allowance_minutes=minutes))
    a = ed.read(path)
    return a['start_epoch_s'] + 60.*a['allowance_minutes']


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
            ed.prepare(root, source, lambda template, routes, ids: stage0_rows(routes, getattr(args, 'grid', None)))
            sb.write_json(root/'grid.json', dict(grid=getattr(args, 'grid', None)))
        if ed.read(root/'manifest.json')['source'] != str(source):
            raise ValueError('Continuation source mismatch')
        rr.verify(root)
        capture_run_record(root, ed.REPO, vars(args), phase='E146-stop-search')
        end = allowance_end(root, args.allowance_minutes)
        sb.write_json(root/'receipt.json', dict(status='running', all_steps_finished=False, audit_complete=False))
        masks = ed.ga.prepare(root, Path('/unused-no-vault-resolution'))
        routes = gp.build_routes(masks)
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

        search = Search(routes, evaluate, lambda: time.time() >= end)
        error = None
        try:
            search.run(stage0_cfgs(ed.read(root/'grid.json')['grid']))
            stopped = 'allowance' if search.expired() else 'chains finished'
            search.finalize()
        except Exception as exc:
            error, stopped = f'{type(exc).__name__}: {exc}', 'error'
        sb.write_json(root/'search.json', dict(log=search.log, chains=[dict(c, cfg=gp.cfg_tag(c['cfg'])) for c in search.chains], stopped=stopped, error=error,
                                              allowance_end_epoch_s=end, found=[tag for _, tag in search.found()]))
        result = audit(root)
        sb.write_json(root/'audit.json', result)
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
    p.add_argument('--grid', choices=sorted(GRIDS), default=None, help='replace stage 0 by a named grid; use --allowance-minutes 0 for a grid-only run')
    p.add_argument('--task-id')
    a = p.parse_args()
    if a.command == 'task':
        rr.verify(a.output_dir)
        a.run_dir = a.output_dir
        return gp.run_one(a)
    if a.command == 'reaudit':
        return ed.reaudit(a.output_dir, audit, markdown, ('scripts/stop_search.py', 'scripts/stop_diagnostic.py', 'scripts/evoked_drive.py'))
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
