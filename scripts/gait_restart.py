"""E141: in-band latched NaCl stop (E140), then find what restarts it and whether a sign-consistent diacetyl route can do so in the real H1.2 protocol.

Question (H1.2): E140 found 14 latched NaCl stops with the baseline gait in 1.62-1.98 Hz (hop-1 x256, later hops x5-6, chemical gain 1000-3000, with CCA1/NCA/KCNL/SHK1 shifts of
2-4%), but in the real H1.2 protocol (a) the rest window (48-58 s) held 3e-4 rad instead of the 1e-4 rad criterion and (b) no diacetyl route to RIVR, RIS, RIAL or RMDR restarted the worm.
Two hypotheses: (a) the stop relaxes too slowly (e-fold about 2.8 s) and a stronger stop or other knobs make it deeper; (b) the start routes scaled every shortest-path edge, including
edges whose sign opposes the intended effect (an excitatory restart needs a net excitatory path, an inhibitory restart, as for RMDR, a net inhibitory path).
  S  stop depth: the seven in-band E140 stops as probes with a new H1.2-timed rest measure (range 28-38 s for a 2 s cue ending at 22 s); a greedy descent on that measure (later-hop scale +-1,
     channel balances +-0.02) while the stop stays latched and in band, until it is <= 7e-5 rad or stuck
  M  restart map: on the chosen stop, a 2 s imposed conductance (0.3 nS) at 36-38 s on every neuron within four chemical hops of AWA, excitatory and inhibitory, 50 s runs; restart_ok =
     gait gate on 40-50 s passed and range >= 80% of the pre-stop range; a stop-only control
  T  sensory start: for the best restart sites (both polarities) the edges on the shortest SIGN-CONSISTENT chemical paths from AWA (net excitatory for an excitatory site, net inhibitory for an
     inhibitory one; effective signs of the E134 base) scaled x16 or x256 (hop 1) and x1 or x8 (later hops) in the real H1.2 protocol, with a stop-only reference; refinement of the best three.
     Edge scaling cannot separate the states of a shared later edge (it also amplifies an opposing path through it); the hop-1 edges are selective and the later scale x1 is the selective variant
  C  campaign (while no strict winner and time remains, up to the admission allowance minus 75 minutes): greedy hill-climbing on a continuous H1.2 progress score (log10 of the
     restart-to-baseline range ratio plus log10 of the rest-depth ratio, -3 if the first active window fails, +0.5 on control_passed) from the best three start/stop configurations;
     each round measures every one-step variant (start and stop route strengths, gain, later scale, channel balances, extra start routes to other restart sites) in the real
     H1.2 protocol; step sizes grow when stuck; a chain ends after three stale rounds and the next best unused configurations seed new chains; a snapshot report is written after
     every round (cat <folder>/run/restart.md); if no neuron restarts the stop at level 0 (0.3 nS, 2 s) the map is repeated at level 1 (1 nS, 4 s, up to 400 neurons)
  3  battery and 4 ensemble for strict winners (as E140; the controller-group causal tests are not run)
Nothing is trained. Gains, route strengths and imposed conductances are measurements of required drive, not physiological values.
Sub-commands: preflight, run, task, smoke-worker, report.
"""
import argparse
from collections import deque
import json
import math
from pathlib import Path
import sys
import time
import traceback

import numpy as np

from scripts import behavior_scoreboard as sb
from scripts import gait_access as ga
from scripts import gait_control as gc
from scripts import gait_ensemble as ge
from scripts import gait_h12 as gh
from scripts import gait_hops as gp
from scripts import gait_sensitivity as gs
from scripts import gait_subspace as ss

REPO = sb.REPO
REST = gc.REST_RANGE_RAD
DEEP = .7 * REST
SEED_A = 256.
SEED_GAIN = 1000.
SEED_KNOBS = {5.: ({'KCNL': -.02, 'SHK1': -.02}, {'NCA': .02, 'SHK1': -.02}, {'NCA': -.02, 'SHK1': -.02}, {'SHK1': -.04}),
              6.: ({'KCNL': -.02, 'SHK1': -.02}, {'NCA': .02, 'SHK1': -.02}, {'SHK1': -.04})}
DEPTH_STEP = .02
MAX_DEPTH_ROUNDS = 6
IMPROVE = .9
PULSE_LEVELS = (dict(prefix='M', strength=.3, onset=36., offset=38., duration=50., windows=dict(pre=(10., 20.), rest=(28., 36.), late=(40., 50.))),
                dict(prefix='N', strength=1., onset=36., offset=40., duration=52., windows=dict(pre=(10., 20.), rest=(28., 36.), late=(42., 52.))))
PULSE = PULSE_LEVELS[0]
MAX_SITES_LEVEL1 = 400
CAMPAIGN_RESERVE_MIN = 75
CHAIN_COUNT = 3
STALE_LIMIT = 3
MOVE_FACTORS = ((.5, 2.), (.25, 4.), (.125, 8.))
MIN_SCORE_GAIN = .02
KNOB_STEP = .02
ADD_ROUTE = dict(a=64., b=1.)
MAX_ADD_ROUTES = 8
RESTART_FRACTION = .8
PARTIAL_FRACTION = .1
SITES_PER_POLARITY = 8
MIN_SITES = 3
SOURCE = 'AWA'
MAX_REACH_HOPS = 4
MAX_SITES = 200
KNOWN_SITES = ('RIS', 'RIVL', 'RIVR', 'RMDL', 'RMDR')      # restart sites from E136-E137, always included
START_A = (16., 256.)
START_B = (1., 8.)
TOP_CANDIDATES = gp.TOP_CANDIDATES
TOP_ENSEMBLE = gp.TOP_ENSEMBLE


# ---------------------------------------------------------------- pure helpers: stop depth

def seed_cfgs():
    return [gp.mk_cfg(SEED_A, b, SEED_GAIN, knobs=k) for b, sets in SEED_KNOBS.items() for k in sets]


def depth_of(m):
    return m.get('rest_h12_range_rad') if m else None


def in_band_rows(rows):
    return [r for r in rows if gh.stop_ok(r['metrics']) and depth_of(r['metrics']) is not None]


def best_in_band(rows):
    return min(in_band_rows(rows), key=lambda r: (depth_of(r['metrics']), r['id']), default=None)


def depth_rows(chain, routes):
    c = chain['cfg']
    out = []
    for b in (c['b'] + 1., c['b'] - 1.):
        if b >= 1.:
            out.append(gp.make_row('S2', 'probe', gp.mk_cfg(c['a'], b, c['gain'], c['knobs']), routes))
    for name in gp.KNOBS:
        for sign in (1, -1):
            knobs = dict(c['knobs'])
            knobs[name] = knobs.get(name, 0.) + sign * DEPTH_STEP
            out.append(gp.make_row('S2', 'probe', gp.mk_cfg(c['a'], c['b'], c['gain'], knobs), routes))
    return out


def depth_update(chain, rows_by_id, routes):
    """Accept the in-band, latched move with the smallest H1.2-timed rest range if it improves on the current one by 10%; done when deep or stuck."""
    candidates = [rows_by_id.get(r['id']) for r in depth_rows(chain, routes)]
    valid = [r for r in candidates if r and gh.stop_ok(r['metrics']) and depth_of(r['metrics']) is not None]
    best = min(valid, key=lambda r: (depth_of(r['metrics']), r['id']), default=None)
    if best is not None and depth_of(best['metrics']) <= IMPROVE * chain['depth']:
        chain.update(cfg=best['cfg'], depth=depth_of(best['metrics']))
        chain['history'].append((gp.cfg_tag(best['cfg']), depth_of(best['metrics'])))
    else:
        chain['done'] = True
    if chain['depth'] <= DEEP:
        chain['done'] = True
    return chain


# ---------------------------------------------------------------- pure helpers: restart map and signed routes

def reachable(masks, source=SOURCE, max_hops=MAX_REACH_HOPS):
    """Neurons within max_hops chemical hops of the source cells, with their hop distance."""
    ids = masks['ids']
    chem = np.asarray(masks['chemical'], bool)
    forward = [np.nonzero(chem[:, u])[0].tolist() for u in range(len(ids))]
    dist = {i: 0 for i, n in enumerate(ids) if n.startswith(source)}
    queue = deque(dist)
    while queue:
        u = queue.popleft()
        if dist[u] >= max_hops:
            continue
        for v in forward[u]:
            if v not in dist:
                dist[v] = dist[u] + 1
                queue.append(v)
    return dist


def pulse_row(stop, routes, tag, name, index, polarity, level=0):
    L = PULSE_LEVELS[level]
    row = gp.make_row('M', 'pulse', stop, routes)
    row.update(id=f"{L['prefix']}__{tag}__{polarity}__{name}", duration=L['duration'], windows={k: list(v) for k, v in L['windows'].items()},
               pulses=[ga.pulse(index, name, polarity, L['strength'], L['onset'], L['offset'])])
    return row


def restart_rows(stop, ids, sites, routes, level=0):
    tag = gp.cfg_tag(stop)
    rows = [dict(pulse_row(stop, routes, tag, 'none', 0, 'excite', level), id=f"{PULSE_LEVELS[level]['prefix']}__{tag}__noY", pulses=[])]
    for index in sorted(sites):
        for polarity in ('excite', 'inhibit'):
            rows.append(pulse_row(stop, routes, tag, ids[index], index, polarity, level))
    return rows


def restart_table(records, tag, level=0):
    prefix = PULSE_LEVELS[level]['prefix']
    control = ga.metrics_of(records.get(f'{prefix}__{tag}__noY'))
    holds = bool(control and control['ranges_rad']['late'] <= REST)
    rows = []
    for task_id, r in sorted(records.items()):
        m = ga.metrics_of(r)
        if task_id.startswith(f'{prefix}__{tag}__') and not task_id.endswith('__noY') and m:
            rng = m['ranges_rad']
            pulse = r['pulses'][0]
            ratio = rng['late'] / max(rng['pre'], 1e-12)
            gate = bool(m.get('gait_late', {}).get('passed'))
            rows.append(dict(id=task_id, level=level, name=pulse['name'], index=pulse['neuron'], polarity=pulse['polarity'], pre=rng['pre'], rest=rng['rest'], late=rng['late'], ratio=ratio, gate=gate,
                             restart_ok=bool(holds and gate and ratio >= RESTART_FRACTION and m['finite']), partial=bool(holds and ratio >= PARTIAL_FRACTION and m['finite'])))
    return rows, holds


def select_sites(rows, per_polarity=SITES_PER_POLARITY):
    out = []
    for polarity in ('excite', 'inhibit'):
        pool = [r for r in rows if r['polarity'] == polarity]
        ok = sorted((r for r in pool if r['restart_ok']), key=lambda r: (-r['ratio'], r['name']))[:per_polarity]
        part = sorted((r for r in pool if r['partial'] and not r['restart_ok']), key=lambda r: (-r['ratio'], r['name']))[:max(0, MIN_SITES - len(ok))]
        out += ok + part
    return out


def signed_route(masks, eff_sign, source_prefix, target, want, max_hops=MAX_REACH_HOPS):
    """Edges (post, pre) on the shortest chemical paths from the source cells to the target whose product of effective signs is `want` (+1 net excitatory, -1 net inhibitory)."""
    ids = masks['ids']
    chem = np.asarray(masks['chemical'], bool)
    sign = np.asarray(eff_sign)
    n = len(ids)
    forward = [[v for v in np.nonzero(chem[:, u])[0].tolist() if sign[v, u] != 0] for u in range(n)]
    backward = [[u for u in np.nonzero(chem[v, :])[0].tolist() if sign[v, u] != 0] for v in range(n)]
    start = {(i, 1): 0 for i, name in enumerate(ids) if name.startswith(source_prefix)}
    d_f = dict(start)
    queue = deque(start)
    while queue:
        u, s = queue.popleft()
        if d_f[(u, s)] >= max_hops:
            continue
        for v in forward[u]:
            state = (v, s * int(sign[v, u]))
            if state not in d_f:
                d_f[state] = d_f[(u, s)] + 1
                queue.append(state)
    goal = (target, want)
    if goal not in d_f or d_f[goal] == 0:
        return None
    total = d_f[goal]
    d_b = {goal: 0}
    queue = deque([goal])
    while queue:
        v, t = queue.popleft()
        for u in backward[v]:
            state = (u, t * int(sign[v, u]))
            if state not in d_b:
                d_b[state] = d_b[(v, t)] + 1
                queue.append(state)
    hop1, later = set(), set()
    for (u, s), d in d_f.items():
        for v in forward[u]:
            nxt = (v, s * int(sign[v, u]))
            if nxt in d_b and d + 1 + d_b[nxt] == total:
                (hop1 if d == 0 else later).add((v, u))
    return dict(hops=total, hop1=sorted(hop1), later=sorted(later))


def site_key(name, polarity):
    return f"{name}{'+' if polarity == 'excite' else '-'}"


def start_routes(masks, eff_sign, sites):
    """Sign-consistent AWA routes to the restart sites, keyed like 'RIS+' (excitatory site) or 'RMDR-' (inhibitory site)."""
    routes = {}
    for r in sites:
        key = site_key(r['name'], r['polarity'])
        route = signed_route(masks, eff_sign, SOURCE, r['index'], 1 if r['polarity'] == 'excite' else -1)
        if route and route['hop1']:
            routes[key] = route
    return routes


def start_grid(stop, route_keys, routes):
    rows = [gp.make_row('T', 'nominal', stop, routes, save=True)]
    for key in route_keys:
        rows += [gp.make_row('T', 'nominal', gp.start_cfg(stop, key, a, b), routes, save=True) for a in START_A for b in START_B]
    return rows


def progress_of(m):
    """A continuous score of one H1.2 run: 0 is a perfect restart (range ratio 1) and rest (<= 1e-4 rad); -3 more if the first active window fails; +0.5 if control_passed."""
    on, off = m['on'], m['off']
    base = on[0]['maximum_raw_joint_range_rad']
    restart = max(w['maximum_raw_joint_range_rad'] for w in on[1:])
    rest = max(w['maximum_raw_joint_range_rad'] for w in off)
    r_ratio = min(1., restart / max(base, 1e-12))
    s_ratio = min(1., REST / max(rest, 1e-12))
    return float(math.log10(max(r_ratio, 1e-6)) + math.log10(max(s_ratio, 1e-6)) - (0. if on[0]['passed'] else 3.) + (.5 if m['control_passed'] else 0.))


def score_of(record):
    m = ga.metrics_of(record)
    return progress_of(m) if m and m.get('on') and m.get('off') else None


def start_dict(cfg):
    return cfg['start']


def chain_moves(cfg, stale, site_keys, routes):
    """One-step variants of a full start/stop configuration: start and stop route strengths, gain, later scale, channel balances, and added or removed extra start routes."""
    lo, hi = MOVE_FACTORS[min(stale, len(MOVE_FACTORS) - 1)]
    step = KNOB_STEP * (1 + stale)
    moves = []

    def variant(**changes):
        c = dict(cfg)
        c.update(changes)
        moves.append(c)
    s = cfg['start']
    for f in (lo, hi):
        variant(start=dict(s, a=round(max(1., s['a'] * f), 3)))
        variant(start=dict(s, b=round(max(.1, s['b'] * f), 3)))
        variant(gain=round(cfg['gain'] * f, 3))
        variant(a=round(max(1., cfg['a'] * f), 3))
    for d in (1., -1.):
        variant(b=max(1., cfg['b'] + d * (1 + stale)) if not isinstance(cfg['b'], list) else cfg['b'])
    for name in gp.KNOBS:
        for sign in (1, -1):
            knobs = dict(cfg['knobs'])
            knobs[name] = round(knobs.get(name, 0.) + sign * step, 4)
            variant(knobs={k: v for k, v in knobs.items() if abs(v) > 1e-9})
    more = list(cfg.get('start_more') or [])
    present = {s['target']} | {m['target'] for m in more}
    for key in site_keys[:MAX_ADD_ROUTES]:
        if key in routes and key not in present and len(more) < MAX_ADD_ROUTES:
            variant(start_more=more + [dict(target=key, **ADD_ROUTE)])
    if more:
        variant(start_more=more[:-1])
        variant(start_more=[dict(m, a=round(m['a'] * hi, 3)) for m in more])
    seen, out = set(), []
    for c in moves:
        tag = gp.cfg_tag(c)
        if tag != gp.cfg_tag(cfg) and tag not in seen:
            seen.add(tag)
            out.append(c)
    return out


def new_chain(record):
    return dict(cfg=record['cfg'], score=score_of(record), stale=0, done=False, history=[(gp.cfg_tag(record['cfg']), round(score_of(record), 3))])


def pick_chain_seeds(records, used, count):
    """Best scored start/stop configurations not yet used as a chain start."""
    scored = [(score_of(r), r) for r in gp.h12_candidates(records) if score_of(r) is not None and gp.cfg_tag(r['cfg']) not in used]
    scored.sort(key=lambda x: (-x[0], x[1]['id']))
    out = []
    for _, r in scored:
        out.append(new_chain(r))
        used.add(gp.cfg_tag(r['cfg']))
        if len(out) == count:
            break
    return out


def chain_update(chain, records, site_keys, routes):
    best = None
    for c in chain_moves(chain['cfg'], chain['stale'], site_keys, routes):
        r = records.get('H__' + gp.cfg_tag(c) + '__nominal')
        sc = score_of(r)
        if sc is not None and (best is None or sc > best[0]):
            best = (sc, c)
    if best is not None and best[0] >= chain['score'] + MIN_SCORE_GAIN:
        chain.update(cfg=best[1], score=best[0], stale=0)
        chain['history'].append((gp.cfg_tag(best[1]), round(best[0], 3)))
    else:
        chain['stale'] += 1
        chain['done'] = chain['stale'] >= STALE_LIMIT
    return chain


def load_signs(run_dir, masks):
    """Effective sign matrix [post, pre] of the E134 base (E071 reversals with the data polarity on the flipped edges); numpy only."""
    _, sign, reversal, contra, determined = ge.polarity_arrays(run_dir)
    flip = ge.flip_mask_for(gc.load_base_spec(), contra, masks['ids'])
    matrix = ss.flip_matrix(reversal, sign, flip)
    return np.where(matrix > -42.5, 1, -1) * np.asarray(masks['chemical'], int)


# ---------------------------------------------------------------- coordinator

def batch(run_dir, rows, cpu, allowance_end, retry_errors, started):
    ge.write_tasks(run_dir, rows)
    return gs.execute(run_dir, rows, 'scripts.gait_restart', cpu, allowance_end, retry_errors, started)


def run_stages(run_dir, masks, eff_sign, cpu, allowance_end, started, retry_errors):
    run_dir = Path(run_dir)
    ids = masks['ids']
    routes = gp.build_routes(masks)
    campaign_end = allowance_end - 60. * CAMPAIGN_RESERVE_MIN
    decisions = dict(stages={}, errors=[])

    def finish(stage, **info):
        decisions['stages'][stage] = info
        sb.write_json(run_dir/'decisions.json', decisions)

    def run(stage, rows):
        state = batch(run_dir, rows, cpu, allowance_end, retry_errors, started)
        if state['abort_reason']:
            raise RuntimeError(f'aborted in stage {stage}: {state["abort_reason"]}')
        return state

    def probes():
        return gp.results_of(ge.load_records(run_dir))

    def snapshot():
        try:
            report(run_dir)
        except Exception:
            pass
    try:
        run('S', [gp.make_row('S', 'probe', c, routes) for c in seed_cfgs()])
        rows = probes()
        best = best_in_band(rows)
        if best is None:
            decisions['errors'].append('none of the E140 in-band stops reproduced in band; later stages not run')
            finish('S', runs=len(rows), seeds=[(gp.cfg_tag(r['cfg']), gp.hz_of(r['metrics']), depth_of(r['metrics'])) for r in rows])
            return decisions
        chain = dict(cfg=best['cfg'], depth=depth_of(best['metrics']), done=False, history=[(gp.cfg_tag(best['cfg']), depth_of(best['metrics']))])
        chain['done'] = chain['depth'] <= DEEP
        for _ in range(MAX_DEPTH_ROUNDS):
            if chain['done'] or time.monotonic() >= campaign_end:
                break
            run('S2', depth_rows(chain, routes))
            depth_update(chain, {r['id']: r for r in probes()}, routes)
        stop = chain['cfg']
        finish('S', runs=len(probes()), in_band=len(in_band_rows(probes())), chosen=gp.cfg_tag(stop), depth_rad=chain['depth'], deep=chain['depth'] <= REST, history=chain['history'])
        if chain['depth'] > REST:
            decisions['errors'].append('stop depth above 1e-4 rad in the H1.2-timed window: a strict H1.2 pass is not possible until the campaign deepens it; the restart search continues')
        tag = gp.cfg_tag(stop)
        reach = reachable(masks)
        sites = {i: d for i, d in reach.items() if not ids[i].startswith(SOURCE)}
        known = {ids.index(n): reach.get(ids.index(n), MAX_REACH_HOPS + 1) for n in KNOWN_SITES if n in ids}
        near = dict(sorted(sites.items(), key=lambda kv: (kv[1], kv[0]))[:MAX_SITES])
        near.update(known)
        run('M', restart_rows(stop, ids, near, routes, 0))
        table, holds = restart_table(ge.load_records(run_dir), tag, 0)
        chosen = select_sites(table)
        levels = [dict(level=0, runs=len(table), stop_holds=holds, restart_ok=sum(r['restart_ok'] for r in table), partial=sum(r['partial'] for r in table))]
        if holds and not any(r['restart_ok'] for r in table):
            wide = dict(sorted(sites.items(), key=lambda kv: (kv[1], kv[0]))[:MAX_SITES_LEVEL1])
            wide.update(known)
            run('N', restart_rows(stop, ids, wide, routes, 1))
            table1, holds1 = restart_table(ge.load_records(run_dir), tag, 1)
            chosen = select_sites(table1) or chosen
            levels.append(dict(level=1, runs=len(table1), stop_holds=holds1, restart_ok=sum(r['restart_ok'] for r in table1), partial=sum(r['partial'] for r in table1)))
        finish('M', reachable=len(sites), levels=levels, excite=[r['name'] for r in chosen if r['polarity'] == 'excite'], inhibit=[r['name'] for r in chosen if r['polarity'] == 'inhibit'])
        snapshot()
        if not holds or not chosen:
            decisions['errors'].append('stop-only control did not hold' if not holds else 'no neuron restarted the latched stop even with a 4 s 1 nS imposed pulse; later stages not run')
            return decisions
        routes.update(start_routes(masks, eff_sign, chosen))
        keys = [site_key(r['name'], r['polarity']) for r in chosen if site_key(r['name'], r['polarity']) in routes]
        run('T', start_grid(stop, keys, routes))
        records = ge.load_records(run_dir)
        cands = gp.h12_candidates(records)
        if cands:
            extra = gp.refine_start_rows(cands, routes)
            if extra:
                run('T2', extra)
                records = ge.load_records(run_dir)
        snapshot()
        used, chains, rounds = set(), [], 0
        while not gp.passing(records) and time.monotonic() < campaign_end:
            active = [c for c in chains if not c['done']]
            if not active:
                chains += pick_chain_seeds(records, used, CHAIN_COUNT)
                active = [c for c in chains if not c['done']]
                if not active:
                    break
            rows_c = []
            for c in active:
                rows_c += [gp.make_row('C', 'nominal', m, routes) for m in chain_moves(c['cfg'], c['stale'], keys, routes)]
            run('C', rows_c)
            records = ge.load_records(run_dir)
            for c in active:
                chain_update(c, records, keys, routes)
            rounds += 1
            finish('C', rounds=rounds, chains=[dict(score=round(c['score'], 3), stale=c['stale'], done=c['done'], start=c['history'][0], end=c['history'][-1], steps=len(c['history']) - 1) for c in chains])
            snapshot()
        cands, winners = gp.h12_candidates(records), gp.passing(records)
        finish('T', routes={k: dict(hops=routes[k]['hops'], hop1=len(routes[k]['hop1']), later=len(routes[k]['later'])) for k in keys}, candidates=len(cands), campaign_rounds=rounds,
               control_passed=[gp.cfg_tag(r['cfg']) for r in winners], functional=[gp.cfg_tag(r['cfg']) for r in cands if gp.functional(ga.metrics_of(r))][:10],
               best=[(gp.cfg_tag(r['cfg']), list(gp.h12_key(r)), score_of(r)) for r in sorted(cands, key=lambda r: -(score_of(r) or -99))[:5]])
        if not winners:
            decisions['errors'].append('no start/stop candidate passed the strict nominal H1.2 protocol; stages 3-4 not run')
            return decisions
        chosen_c = winners[:TOP_CANDIDATES]
        run('3', gp.battery_rows(chosen_c, routes))
        records = ge.load_records(run_dir)
        verdicts = {gp.cfg_tag(r['cfg']): gh.battery_verdict(records, r['cfg'], gp.cfg_tag(r['cfg'])) for r in chosen_c}
        finish('3', verdicts={k: dict(complete=v.get('complete'), battery_passed=v.get('battery_passed'), missing=v.get('missing')) for k, v in verdicts.items()})
        snapshot()
        good = [r for r in chosen_c if verdicts[gp.cfg_tag(r['cfg'])].get('battery_passed')] or chosen_c
        run('4', gp.ensemble_rows(good[:TOP_ENSEMBLE], routes))
        records = ge.load_records(run_dir)
        finish('4', ensembles={gp.cfg_tag(r['cfg']): gh.ensemble_summary(records, r['cfg'], gp.cfg_tag(r['cfg'])) for r in good[:TOP_ENSEMBLE]})
    except Exception as error:
        decisions['errors'].append(f'{type(error).__name__}: {error}')
        decisions['traceback'] = traceback.format_exc()[-1500:]
        sb.write_json(run_dir/'decisions.json', decisions)
    return decisions


# ---------------------------------------------------------------- report (pure)

def build_board(run_dir):
    run_dir = Path(run_dir)
    records = ge.load_records(run_dir)
    board = gp.build_board(run_dir)
    board['experiment'] = 'E141'
    stage_s = board['decisions'].get('stages', {}).get('S', {})
    tag = stage_s.get('chosen')
    board['depth'] = sorted((dict(tag=gp.cfg_tag(r['cfg']), stage=records[r['id']]['stage'], stop_ok=gh.stop_ok(r['metrics']), hz=gp.hz_of(r['metrics']), depth=depth_of(r['metrics'])) for r in gp.results_of(records)
                             if depth_of(r['metrics']) is not None), key=lambda x: (not x['stop_ok'], x['depth']))
    levels = []
    for level in range(len(PULSE_LEVELS)):
        table, holds = restart_table(records, tag, level) if tag else ([], False)
        if table:
            levels.append(dict(level=level, stop=tag, stop_holds=holds, runs=len(table), restart_ok=sum(r['restart_ok'] for r in table), partial=sum(r['partial'] for r in table),
                               top=sorted((r for r in table if r['partial']), key=lambda r: (-r['ratio'], r['id']))[:40]))
    board['restart'] = levels
    scored = sorted(((score_of(r), r) for r in gp.h12_candidates(records) if score_of(r) is not None), key=lambda x: (-x[0], x[1]['id']))
    board['scores'] = [dict(tag=gp.cfg_tag(r['cfg']), stage=r['stage'], score=sc, control_passed=bool(ga.metrics_of(r)['control_passed'])) for sc, r in scored[:30]]
    return board


def board_markdown(board):
    lines = ['## S. stop depth (H1.2-timed rest range 28-38 s, rad; stop_ok = in band and latched)', '', '| run | stage | stop_ok | pre-cue Hz | rest range |', '|---|---|---|---|---|']
    lines += ['| %s | %s | %s | %s | %.2e |' % (r['tag'], r['stage'], r['stop_ok'], '%.3f' % r['hz'] if r['hz'] else None, r['depth']) for r in board['depth']]
    for m in board['restart']:
        lines += ['', '## M. restart map level %d on %s: stop-only holds %s; runs %d; restart_ok %d; partial %d' % (m['level'], m['stop'], m['stop_holds'], m['runs'], m['restart_ok'], m['partial']), '',
                  '| site | polarity | late/pre range | gate | restart_ok |', '|---|---|---|---|---|']
        lines += ['| %s | %s | %.3f | %s | %s |' % (r['name'], r['polarity'], r['ratio'], r['gate'], r['restart_ok']) for r in m['top']]
    lines += ['', '## C. best H1.2 progress scores (0 = perfect restart and rest; +0.5 if control passed)', '', '| config | stage | score | control passed |', '|---|---|---|---|']
    lines += ['| %s | %s | %.3f | %s |' % (r['tag'], r['stage'], r['score'], r['control_passed']) for r in board['scores']]
    return '\n'.join(lines) + '\n\n' + gp.board_markdown(board)


def report(run_dir):
    board = build_board(run_dir)
    sb.write_json(Path(run_dir)/'restart.json', board)
    (Path(run_dir)/'restart.md').write_text(board_markdown(board))
    return board


def run_coordinator(args):
    import fcntl
    run_dir = Path(args.output_dir).resolve()
    run_dir.mkdir(parents=True, exist_ok=True)
    lock = open(run_dir/'.lock', 'a+')
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        print('Another coordinator holds this run directory; nothing started.', flush=True)
        return 3
    from scripts.experiment_records import capture_run_record
    if not (run_dir/'run_record_captured').exists():
        capture_run_record(run_dir, REPO, args)
        (run_dir/'run_record_captured').write_text(sb.now_utc() + '\n')
    masks = ga.prepare(run_dir, Path(args.vault))
    ge.polarity_arrays(run_dir)
    eff_sign = load_signs(run_dir, masks)
    cpu = sb.cpu_groups(args.workers)
    started = time.monotonic()
    allowance_end = started + 60. * args.allowance_minutes
    print(json.dumps(dict(neurons=len(masks['ids']), workers=len(cpu), admission_allowance_minutes=args.allowance_minutes, reachable_from_AWA=len(reachable(masks)))), flush=True)
    decisions = run_stages(run_dir, masks, eff_sign, cpu, allowance_end, started, args.retry_errors)
    board = report(run_dir)
    sb.write_json(run_dir/'budget_receipt.json', dict(status='finished', elapsed_minutes=(time.monotonic() - started) / 60, allowance_minutes=args.allowance_minutes,
                                                      task_errors=len(board['errors']), stage_errors=decisions.get('errors')))
    print(board_markdown(board), flush=True)
    print(json.dumps(dict(finished=True, report=str(run_dir/'restart.md'))), flush=True)
    return 0


def smoke(run_dir):
    masks = gs.network_masks(json.loads((Path(run_dir)/'models.json').read_text())[gs.MODEL]['path'])
    eff = load_signs(run_dir, masks)
    ids = masks['ids']
    reach = reachable(masks)
    routes = gp.build_routes(masks)
    sample = {}
    for name, polarity in (('RIS', 'excite'), ('RIVR', 'excite'), ('RMDR', 'inhibit')):
        r = signed_route(masks, eff, SOURCE, ids.index(name), 1 if polarity == 'excite' else -1)
        sample[site_key(name, polarity)] = r and dict(hops=r['hops'], hop1=len(r['hop1']), later=len(r['later']))
    stop = gp.mk_cfg(SEED_A, 6., SEED_GAIN, knobs=SEED_KNOBS[6.][0])
    row = restart_rows(stop, ids, [ids.index('RIS')], routes)[1]
    # a real short run through the worker path: route groups, knobs and the imposed membrane pulse all applied
    ctx, jspec, _ = gs.worker_context(run_dir)
    from r_elegans.brain.joint_autonomous_fit import apply_joint_offsets
    _, sign, reversal, contra, determined = ge.polarity_arrays(run_dir)
    run_ctx, params, flip = ge.build_spec_context(ctx, dict(spec=gc.load_base_spec()), masks, sign, reversal, contra, jspec)
    parts = [gp.gr.edge_offsets(masks, [tuple(e) for e in g['edges']], math.log(g['scale'])) for g in row['groups']]
    parts += [gs.group_offsets(masks, 'channel', name, delta) for name, delta in stop['knobs'].items()]
    params = apply_joint_offsets(params, np.sum(parts, axis=0), jspec)
    world, _, _ = gc.make_world(dict(protocol='probe', channel='NaCl'))
    run_ctx = dict(run_ctx, world=world)
    gains = np.array(ctx['gains'], dtype=float)
    gains[0] = SEED_GAIN
    membrane = ga.make_probe(len(ids), [ga.pulse(ids.index('RIS'), 'RIS', 'excite', PULSE['strength'], 1., 2.)])
    timings = []
    for seconds in (3., 6.):
        t0 = time.monotonic()
        trace = sb.make_run(run_ctx, .002, .1, 0., False, diagnostic_membrane=membrane)(params, np.linspace(0, seconds, 121), gains)
        timings.append(dict(seconds=seconds, wall_seconds=time.monotonic() - t0, finite=bool(np.isfinite(np.asarray(trace['dense_joints'])).all())))
    return dict(reachable=len(reach), sample_routes=sample, timings=timings, restart_runs=2 * min(MAX_SITES, len([i for i in reach if not ids[i].startswith(SOURCE)])) + 1,
                signed_edges=int((eff > 0).sum()), unsigned_edges=int((eff < 0).sum()))


def preflight(args):
    import subprocess
    run_dir = Path(args.output_dir).resolve()
    run_dir.mkdir(parents=True, exist_ok=True)
    print('PREFLIGHT', run_dir, flush=True)
    try:
        ga.prepare(run_dir, Path(args.vault))
    except Exception as error:
        print(f'FAIL inputs: {type(error).__name__}: {error}')
        return 1
    result = subprocess.run([sys.executable, '-u', '-m', 'scripts.gait_restart', 'smoke-worker', '--run-dir', str(run_dir)], cwd=REPO, env=sb.worker_environment(), capture_output=True, text=True)
    if result.returncode != 0:
        print('FAIL smoke:', (result.stdout + result.stderr)[-1500:])
        return 1
    record = json.loads(result.stdout.strip().splitlines()[-1])
    timed = record['timings'][-1]
    rate = timed['wall_seconds'] / timed['seconds']
    workers = len(sb.cpu_groups(args.workers))
    per = lambda runs, seconds: runs * seconds * rate / 60 / workers
    print('  signed routes (hops, hop-1 edges, later edges):', json.dumps(record['sample_routes']))
    print(f"  neurons within {MAX_REACH_HOPS} hops of AWA: {record['reachable']}; excitatory edges {record['signed_edges']}, inhibitory edges {record['unsigned_edges']}")
    print(f"  smoke: 3 s run {record['timings'][0]['wall_seconds']:.0f} s, 6 s run {timed['wall_seconds']:.0f} s, finite {all(t['finite'] for t in record['timings'])}")
    print(f"  steady rate {rate:.2f} s per simulated second; estimates on {workers} workers: stop depth about {per(7 + MAX_DEPTH_ROUNDS * 16, 50):.0f} min, restart map about {per(record['restart_runs'], 50):.0f} min, "
          f"sensory start about {per(1 + 2 * SITES_PER_POLARITY * len(START_A) * len(START_B), 90):.0f} min (plus refinement), battery up to {per(TOP_CANDIDATES * len(gp.BATTERY), 130):.0f} min, "
          f"ensemble up to {per(TOP_ENSEMBLE * len(gp.NOISE_LEVELS) * gp.NOISE_SEEDS, 90):.0f} min")
    print('PREFLIGHT OK')
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest='command', required=True)
    for name in ('preflight', 'run'):
        p = sub.add_parser(name)
        p.add_argument('--output-dir', type=Path, required=True)
        p.add_argument('--vault', type=Path, default=sb.VAULT)
        p.add_argument('--workers', type=int, default=12)
        if name == 'run':
            p.add_argument('--allowance-minutes', type=float, default=1170.)
            p.add_argument('--retry-errors', action='store_true')
    t = sub.add_parser('task')
    t.add_argument('--run-dir', type=Path, required=True)
    t.add_argument('--task-id', required=True)
    w = sub.add_parser('smoke-worker')
    w.add_argument('--run-dir', type=Path, required=True)
    r = sub.add_parser('report')
    r.add_argument('--run-dir', type=Path, required=True)
    args = parser.parse_args(argv)
    if args.command == 'preflight':
        return preflight(args)
    if args.command == 'run':
        return run_coordinator(args)
    if args.command == 'task':
        return gp.run_one(args)
    if args.command == 'smoke-worker':
        print(json.dumps(sb.to_jsonable(smoke(args.run_dir))))
        return 0
    print(board_markdown(report(args.run_dir)))
    return 0


if __name__ == '__main__':
    sys.exit(main())
