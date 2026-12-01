import json

import numpy as np
import pytest

from scripts import gait_access as ga
from scripts import gait_ensemble as ge
from scripts import gait_hops as gp
from scripts import gait_restart as gr
from tests import test_gait_h12 as th
from tests import test_gait_hops as tp

IDS = ['AWAL', 'AWAR', 'AIYL', 'AIAL', 'RIS', 'RMDR', 'RIVR', 'ASEL', 'RMDL', 'DB01']


def graph(edges):
    """edges: (pre, post, sign) -> chemical mask [post, pre] and effective sign matrix."""
    n = len(IDS)
    chem = np.zeros((n, n), bool)
    sign = np.zeros((n, n), int)
    for pre, post, s in edges:
        chem[IDS.index(post), IDS.index(pre)] = True
        sign[IDS.index(post), IDS.index(pre)] = s
    return dict(ids=IDS, chemical=chem, gap=np.zeros((n, n), bool), channels=np.ones((n, 2), bool)), sign


EDGES = [('AWAL', 'AIYL', 1), ('AWAL', 'AIAL', 1), ('AWAR', 'AIAL', -1), ('AIYL', 'RIS', 1), ('AIAL', 'RIS', -1), ('AIAL', 'RMDR', -1), ('AIYL', 'RMDR', 1), ('ASEL', 'AIYL', 1), ('AIYL', 'RIVR', -1),
         ('RIVR', 'DB01', 1)]


def test_signed_route_keeps_only_edges_on_sign_consistent_shortest_paths():
    m, sign = graph(EDGES)
    pairs = lambda es: {(IDS[p], IDS[q]) for p, q in es}
    exc = gr.signed_route(m, sign, 'AWA', IDS.index('RIS'), +1)
    assert exc['hops'] == 2 and pairs(exc['hop1']) == {('AIYL', 'AWAL'), ('AIAL', 'AWAR')}                               # AWAL-AIYL(+)-RIS(+) and AWAR-AIAL(-)-RIS(-): both net excitatory
    assert pairs(exc['later']) == {('RIS', 'AIYL'), ('RIS', 'AIAL')}
    inh = gr.signed_route(m, sign, 'AWA', IDS.index('RIS'), -1)
    assert pairs(inh['hop1']) == {('AIAL', 'AWAL')} and pairs(inh['later']) == {('RIS', 'AIAL')}                         # AWAL-AIAL(+)-RIS(-) is the only net inhibitory path
    rmdr_inh = gr.signed_route(m, sign, 'AWA', IDS.index('RMDR'), -1)
    assert pairs(rmdr_inh['later']) == {('RMDR', 'AIAL')} and rmdr_inh['hops'] == 2
    assert gr.signed_route(m, sign, 'AWA', IDS.index('RIVR'), +1) is None and gr.signed_route(m, sign, 'AWA', IDS.index('RIVR'), -1)['hops'] == 2
    assert gr.signed_route(m, sign, 'AWA', IDS.index('AWAL'), +1) is None and gr.signed_route(m, sign, 'AWA', IDS.index('RMDL'), +1) is None
    assert gr.signed_route(m, sign, 'AWA', IDS.index('DB01'), -1)['hops'] == 3
    assert gr.signed_route(m, sign, 'AWA', IDS.index('DB01'), -1, max_hops=2) is None


def test_reachable_and_site_key_and_route_dict():
    m, sign = graph(EDGES)
    reach = gr.reachable(m)
    assert reach[IDS.index('AWAL')] == 0 and reach[IDS.index('AIYL')] == 1 and reach[IDS.index('RIS')] == 2 and reach[IDS.index('DB01')] == 3 and IDS.index('ASEL') not in reach
    assert IDS.index('RIS') not in gr.reachable(m, max_hops=1)
    assert gr.site_key('RIS', 'excite') == 'RIS+' and gr.site_key('RMDR', 'inhibit') == 'RMDR-'
    routes = gr.start_routes(m, sign, [dict(name='RIS', index=IDS.index('RIS'), polarity='excite'), dict(name='RMDR', index=IDS.index('RMDR'), polarity='inhibit'), dict(name='RMDL', index=IDS.index('RMDL'), polarity='excite')])
    assert set(routes) == {'RIS+', 'RMDR-'}


def test_seed_configs_match_the_seven_e140_stops():
    cfgs = gr.seed_cfgs()
    tags = {gp.cfg_tag(c) for c in cfgs}
    assert len(cfgs) == 7 and 'a256b6g1000_KCNL-0.0200_SHK1-0.0200' in tags and 'a256b5g1000_SHK1-0.0400' in tags and 'a256b5g1000_NCA-0.0200_SHK1-0.0200' in tags


def probe(cfg, hz, depth, latched=True):
    m = th.probe_metrics(hz, late=1e-6 if latched else .04, s_post=.99 if latched else 0.)
    m['rest_h12_range_rad'] = depth
    row = tp.ROUTES and gp.make_row('S', 'probe', cfg, tp.ROUTES)
    return dict(id=row['id'], cfg=cfg, metrics=m)


def test_depth_choice_and_descent():
    a = probe(gp.mk_cfg(256, 6, 1000, knobs=dict(SHK1=-.04)), 1.9, 3e-4)
    b = probe(gp.mk_cfg(256, 5, 1000, knobs=dict(SHK1=-.04)), 1.95, 2e-4)
    c = probe(gp.mk_cfg(256, 6, 1000, knobs=dict(NCA=.02)), 2.1, 5e-5)                         # deepest but out of band
    assert gr.best_in_band([a, b, c]) is b and gr.best_in_band([c]) is None
    chain = dict(cfg=b['cfg'], depth=2e-4, done=False, history=[(gp.cfg_tag(b['cfg']), 2e-4)])
    rows = gr.depth_rows(chain, tp.ROUTES)
    assert len(rows) == 2 + 2 * len(gp.KNOBS) and len({r['id'] for r in rows}) == len(rows)
    by_id = {}
    for r in rows:
        deeper = r['cfg']['b'] == 6.                                                              # one move halves the depth
        by_id[r['id']] = probe(r['cfg'], 1.95, 1e-4 if deeper else 3e-4)
    gr.depth_update(chain, by_id, tp.ROUTES)
    assert chain['cfg']['b'] == 6. and chain['depth'] == pytest.approx(1e-4) and not chain['done']
    by_id = {r['id']: probe(r['cfg'], 1.95, 5e-5) for r in gr.depth_rows(chain, tp.ROUTES)}
    gr.depth_update(chain, by_id, tp.ROUTES)                                                      # 5e-5 <= 7e-5: deep, done
    assert chain['done'] and chain['depth'] == pytest.approx(5e-5)
    flat = dict(cfg=b['cfg'], depth=2e-4, done=False, history=[])
    gr.depth_update(flat, {i: probe(r['cfg'], 1.95, 2.2e-4) for i, r in zip([x['id'] for x in gr.depth_rows(flat, tp.ROUTES)], gr.depth_rows(flat, tp.ROUTES))}, tp.ROUTES)
    assert flat['done'] and flat['depth'] == 2e-4


def pulse_rec(stop, name, index, polarity, pre, rest, late, gate, finite=True):
    row = gr.pulse_row(stop, tp.ROUTES, gp.cfg_tag(stop), name, index, polarity)
    return dict(row, status='ok', metrics=dict(finite=finite, ranges_rad=dict(pre=pre, rest=rest, late=late), gait_late=dict(passed=gate)))


def test_restart_rows_table_and_site_selection():
    stop = gp.mk_cfg(256, 6, 1000, knobs=dict(SHK1=-.04))
    rows = gr.restart_rows(stop, IDS, {4: 2, 5: 2, 6: 2}, tp.ROUTES)
    assert len(rows) == 1 + 2 * 3 and rows[0]['id'].endswith('__noY') and rows[0]['pulses'] == [] and all(r['duration'] == 50. and r['protocol'] == 'pulse' for r in rows)
    ris = next(r for r in rows if r['id'].endswith('excite__RIS'))
    assert ris['pulses'][0]['onset_s'] == 36. and ris['pulses'][0]['strength_nS'] == .3 and ris['windows']['late'] == [40., 50.]
    tag = gp.cfg_tag(stop)
    records = {f'M__{tag}__noY': dict(status='ok', pulses=[], metrics=dict(finite=True, ranges_rad=dict(pre=.04, rest=5e-5, late=2e-7)))}
    for r in (pulse_rec(stop, 'RIS', 4, 'excite', .04, 5e-5, .04, True), pulse_rec(stop, 'RMDR', 5, 'inhibit', .04, 5e-5, .04, True), pulse_rec(stop, 'RIVR', 6, 'excite', .04, 5e-5, .04, False),
              pulse_rec(stop, 'RIAL', 3, 'excite', .04, 5e-5, .006, False), pulse_rec(stop, 'AIYL', 2, 'inhibit', .04, 5e-5, 1e-5, False)):
        records[r['id']] = r
    table, holds = gr.restart_table(records, tag)
    by = {(r['name'], r['polarity']): r for r in table}
    assert holds and by[('RIS', 'excite')]['restart_ok'] and by[('RMDR', 'inhibit')]['restart_ok'] and not by[('RIVR', 'excite')]['restart_ok'] and by[('RIAL', 'excite')]['partial'] and not by[('AIYL', 'inhibit')]['partial']
    chosen = gr.select_sites(table)
    assert {(r['name'], r['polarity']) for r in chosen} == {('RIS', 'excite'), ('RMDR', 'inhibit'), ('RIAL', 'excite'), ('RIVR', 'excite')}   # partial sites are added up to three per polarity
    records[f'M__{tag}__noY']['metrics']['ranges_rad']['late'] = .02                                                                        # the stop does not hold: nothing counts
    table, holds = gr.restart_table(records, tag)
    assert not holds and not any(r['restart_ok'] or r['partial'] for r in table)


def test_start_grid_counts_and_keys():
    stop = gp.mk_cfg(256, 6, 1000)
    routes = dict(tp.ROUTES, **{'RIS+': dict(hops=2, hop1=[(1, 2)], later=[(3, 1)]), 'RMDR-': dict(hops=2, hop1=[(4, 5)], later=[(6, 4)])})
    rows = gr.start_grid(stop, ['RIS+', 'RMDR-'], routes)
    assert len(rows) == 1 + 2 * len(gr.START_A) * len(gr.START_B) and rows[0]['cfg']['start'] is None and len({r['id'] for r in rows}) == len(rows)
    assert any('RIS+a16b8' in r['id'] for r in rows) and all(r['save'] and r['protocol'] == 'nominal' for r in rows)


def fake_rules(row):
    cfg, case = row['cfg'], row['protocol']
    if case == 'probe':
        m = th.probe_metrics(1.9, late=1e-6, s_post=.99)
        m['rest_h12_range_rad'] = 3e-4 * .8 ** (-cfg['knobs'].get('SHK1', 0.) / .02) if cfg['b'] == 6. else 4e-4          # each 0.02 more SHK1 reduction makes the rest 20% deeper
        return m
    if case == 'pulse':
        pulses = row['pulses']
        if not pulses:
            return dict(finite=True, ranges_rad=dict(pre=.04, rest=3e-5, late=1e-7), gait_late=dict(passed=False))
        p = pulses[0]
        ok = (p['name'], p['polarity']) in (('RIS', 'excite'), ('RMDR', 'inhibit'))
        return dict(finite=True, ranges_rad=dict(pre=.04, rest=3e-5, late=.04 if ok else 1e-5), gait_late=dict(passed=ok))
    start = cfg.get('start')
    works = bool(start) and start['target'] == 'RIS+' and start['a'] == 256. and start['b'] == 1.
    m = th.h12_metrics(works, on=(True, works, works), off=(1e-5,) if True else (.04,), total=0. if works else 3.)
    for w in m['on']:
        w.update(amplitudes=[.004, .04, .013], amplitude_floor=[.003] * 3, maximum_interpeak_gap_s=[.6, .6, .6])
    return m


class fake_rules_holder:
    rules = None


def fake_batch(log):
    def batch(run_dir, rows, cpu, allowance_end, retry_errors, started):
        log.append(rows[0]['stage'])
        ge.write_tasks(run_dir, rows)
        (run_dir/'results').mkdir(exist_ok=True)
        for row in rows:
            record = dict(row, status='ok', metrics=(fake_rules_holder.rules or fake_rules)(row))
            if row['protocol'] not in ('probe', 'pulse'):
                record.update(pre_cue_joints_sha256='a' * 64, pre_start_joints_sha256='c' * 64)
            (run_dir/'results'/f"{row['id']}.json").write_text(json.dumps(record))
        return dict(finished=len(rows), errors=0, abort_reason=None)
    return batch


def toy():
    m, sign = graph(EDGES)
    return m, sign


def test_pipeline_end_to_end(tmp_path, monkeypatch):
    log = []
    m, sign = toy()
    monkeypatch.setattr(gp, 'build_routes', lambda masks: tp.ROUTES)
    monkeypatch.setattr(gr, 'batch', fake_batch(log))
    d = gr.run_stages(tmp_path, m, sign, [0], float('inf'), 0., False)
    assert d['errors'] == [], d
    assert d['stages']['S']['deep'] and d['stages']['S']['depth_rad'] <= 7e-5 and 'S2' in log and d['stages']['S']['chosen'].startswith('a256b6')
    assert d['stages']['M']['levels'][0]['stop_holds'] and 'RIS' in d['stages']['M']['excite'] and 'RMDR' in d['stages']['M']['inhibit']
    assert d['stages']['T']['control_passed'] and all('RIS+a256b1' in t for t in d['stages']['T']['control_passed'])
    assert 'RIS+' in d['stages']['T']['routes'] and d['stages']['3']['verdicts']
    board = gr.report(tmp_path)
    assert board['restart'][0]['restart_ok'] == 2 and 'restart map' in (tmp_path/'restart.md').read_text() and board['scores']


def test_pipeline_stops_without_a_restart_site(tmp_path, monkeypatch):
    m, sign = toy()
    monkeypatch.setattr(gp, 'build_routes', lambda masks: tp.ROUTES)
    base = fake_batch([])

    def no_site(run_dir, rows, *a):
        out = base(run_dir, rows, *a)
        for row in rows:
            if row['protocol'] == 'pulse' and row['pulses']:
                path = run_dir/'results'/f"{row['id']}.json"
                r = json.loads(path.read_text())
                r['metrics'] = dict(finite=True, ranges_rad=dict(pre=.04, rest=3e-5, late=1e-7), gait_late=dict(passed=False))
                path.write_text(json.dumps(r))
        return out
    monkeypatch.setattr(gr, 'batch', no_site)
    d = gr.run_stages(tmp_path, m, sign, [0], float('inf'), 0., False)
    assert any('no neuron restarted' in e for e in d['errors']) and 'T' not in d['stages'] and d['stages']['M']['levels'][0]['restart_ok'] == 0 and len(d['stages']['M']['levels']) == 2


def test_pipeline_reports_when_seeds_do_not_reproduce(tmp_path, monkeypatch):
    m, sign = toy()
    monkeypatch.setattr(gp, 'build_routes', lambda masks: tp.ROUTES)

    def band_lost(run_dir, rows, *a):
        ge.write_tasks(run_dir, rows)
        (run_dir/'results').mkdir(exist_ok=True)
        for row in rows:
            mm = th.probe_metrics(2.3, late=1e-6, s_post=.99)
            mm['rest_h12_range_rad'] = 1e-4
            (run_dir/'results'/f"{row['id']}.json").write_text(json.dumps(dict(row, status='ok', metrics=mm)))
        return dict(finished=len(rows), errors=0, abort_reason=None)
    monkeypatch.setattr(gr, 'batch', band_lost)
    d = gr.run_stages(tmp_path, m, sign, [0], float('inf'), 0., False)
    assert d['errors'] == ['none of the E140 in-band stops reproduced in band; later stages not run'] and 'M' not in d['stages']


def h12_with_ranges(passed, base=.04, restart=.04, rest=1e-5, first_ok=True):
    m = th.h12_metrics(passed, on=(first_ok, passed, passed), off=(rest,))
    m['on'][0]['maximum_raw_joint_range_rad'] = base
    m['on'][1]['maximum_raw_joint_range_rad'] = m['on'][2]['maximum_raw_joint_range_rad'] = restart
    m['off'][0]['maximum_raw_joint_range_rad'] = rest
    for w in m['on']:
        w.update(amplitudes=[.004, .04, .013], amplitude_floor=[.003] * 3, maximum_interpeak_gap_s=[.6, .6, .6])
    return m


def test_progress_score_orders_restart_rest_baseline_and_pass():
    perfect = gr.progress_of(dict(h12_with_ranges(True), control_passed=True))
    no_restart = gr.progress_of(h12_with_ranges(False, restart=1e-4))
    some_restart = gr.progress_of(h12_with_ranges(False, restart=4e-3))
    shallow_rest = gr.progress_of(h12_with_ranges(False, restart=4e-3, rest=3e-4))
    lost_baseline = gr.progress_of(h12_with_ranges(False, restart=4e-3, first_ok=False))
    assert perfect == pytest.approx(.5) and perfect > some_restart > no_restart and some_restart > shallow_rest and shallow_rest > lost_baseline
    assert some_restart == pytest.approx(-1., abs=1e-6) and no_restart == pytest.approx(-2.6, abs=.01) and shallow_rest == pytest.approx(-1. + np.log10(1e-4 / 3e-4), abs=1e-6)
    assert gr.score_of(dict(metrics=dict(finite=True))) is None and gr.score_of({}) is None


def start_cfg_full(a=256., b=1.):
    return dict(gp.mk_cfg(256, 6, 1000, knobs=dict(SHK1=-.04)), start=dict(target='RIS+', a=a, b=b))


def test_chain_moves_cover_the_parameter_families_and_grow_with_stale_rounds():
    routes = dict(tp.ROUTES, **{'RIS+': dict(hops=2, hop1=[(1, 2)], later=[(3, 1)]), 'RMDR-': dict(hops=2, hop1=[(4, 5)], later=[(6, 4)]), 'RIVR+': dict(hops=2, hop1=[(7, 8)], later=[(9, 7)])})
    cfg = start_cfg_full()
    moves = gr.chain_moves(cfg, 0, ['RIS+', 'RMDR-', 'RIVR+'], routes)
    tags = [gp.cfg_tag(m) for m in moves]
    assert len(tags) == len(set(tags)) and gp.cfg_tag(cfg) not in tags
    assert any(m['start']['a'] == 128. for m in moves) and any(m['start']['a'] == 512. for m in moves) and any(m['gain'] == 2000. for m in moves) and any(m['a'] == 512. for m in moves)
    assert any(m['b'] == 7. for m in moves) and any(m['b'] == 5. for m in moves) and any(m['knobs'].get('SHK1') == -.02 for m in moves) and any(m['knobs'].get('KCNL') == .02 for m in moves)
    assert sorted(m['start_more'][0]['target'] for m in moves if m.get('start_more')) == ['RIVR+', 'RMDR-']                 # the current start route is not added again
    later = gr.chain_moves(cfg, 2, ['RMDR-'], routes)
    assert any(m['start']['a'] == 32. for m in later) and any(m['start']['a'] == 2048. for m in later)
    more = dict(cfg, start_more=[dict(target='RMDR-', a=64., b=1.)])
    moves = gr.chain_moves(more, 0, ['RMDR-', 'RIVR+'], routes)
    assert any(not m.get('start_more') for m in moves) and any(m.get('start_more') and m['start_more'][0]['a'] == 128. for m in moves) and gp.cfg_tag(more).endswith('+RMDR-a64b1')


def test_chain_update_accepts_improvements_and_ends_after_stale_rounds():
    routes = dict(tp.ROUTES, **{'RIS+': dict(hops=2, hop1=[(1, 2)], later=[(3, 1)])})
    cfg = start_cfg_full()
    records = {}
    for m in gr.chain_moves(cfg, 0, [], routes):
        r = dict(gp.make_row('C', 'nominal', m, routes), status='ok', metrics=h12_with_ranges(False, restart=4e-3 if m['start']['a'] == 512. else 1e-4))
        records[r['id']] = r
    chain = dict(cfg=cfg, score=-2.6, stale=0, done=False, history=[(gp.cfg_tag(cfg), -2.6)])
    gr.chain_update(chain, records, [], routes)
    assert chain['cfg']['start']['a'] == 512. and chain['score'] == pytest.approx(-1., abs=1e-6) and chain['stale'] == 0 and len(chain['history']) == 2
    for _ in range(gr.STALE_LIMIT):
        gr.chain_update(chain, {}, [], routes)
    assert chain['done'] and chain['stale'] == gr.STALE_LIMIT


def rules_campaign(row):
    if row['protocol'] in ('probe', 'pulse'):
        return fake_rules(row)
    cfg = row['cfg']
    start = cfg.get('start')
    a = start['a'] if start else 0.
    works = bool(start) and a >= 1024.
    if row['protocol'] in gp.gh.NEGATIVE:
        m = th.h12_metrics(False, off=(1e-5,) if row['protocol'] == 'start-blocked' else (.04,))
        if row['protocol'] == 'start-blocked':
            m['on'][1]['maximum_raw_joint_range_rad'] = m['on'][2]['maximum_raw_joint_range_rad'] = 5e-5
        return m
    restart = .04 * min(1., (a / 1024.) ** 2) if start else 1e-5
    m = h12_with_ranges(works, restart=restart)
    m['control_passed'] = works
    return m


def test_campaign_hill_climbs_to_a_strict_pass_then_runs_battery_and_ensemble(tmp_path, monkeypatch):
    log = []
    m, sign = toy()
    monkeypatch.setattr(gp, 'build_routes', lambda masks: tp.ROUTES)
    base = fake_batch(log)
    monkeypatch.setattr(gr, 'batch', lambda run_dir, rows, *a: base(run_dir, rows, *a))
    monkeypatch.setattr(fake_rules_holder, 'rules', rules_campaign)
    d = gr.run_stages(tmp_path, m, sign, [0], float('inf'), 0., False)
    assert d['errors'] == [], d
    assert 'C' in log and d['stages']['C']['rounds'] >= 1 and d['stages']['C']['chains'][0]['steps'] >= 1
    assert d['stages']['T']['control_passed'] and all(any(f'a{x}' in t for x in ('1024', '2048', '4096')) for t in d['stages']['T']['control_passed'])
    assert all(v['battery_passed'] for v in d['stages']['3']['verdicts'].values()) and d['stages']['4']['ensembles']
    board = gr.report(tmp_path)
    assert board['scores'][0]['control_passed'] and '## C. best H1.2 progress scores' in (tmp_path/'restart.md').read_text()


def test_campaign_does_not_run_without_time(tmp_path, monkeypatch):
    import time as _time
    log = []
    m, sign = toy()
    monkeypatch.setattr(gp, 'build_routes', lambda masks: tp.ROUTES)
    monkeypatch.setattr(gr, 'batch', fake_batch(log))
    monkeypatch.setattr(fake_rules_holder, 'rules', rules_campaign)
    d = gr.run_stages(tmp_path, m, sign, [0], _time.monotonic() + 60., 0., False)             # less than the 75 minute reserve: no campaign
    assert 'C' not in log and 'C' not in d['stages'] and any('strict' in e for e in d['errors']) and d['stages']['T']['campaign_rounds'] == 0
