import json

import numpy as np
import pytest

from scripts import gait_ensemble as ge
from scripts import gait_hops as gp
from tests import test_gait_h12 as th

ROUTES = dict(stop=dict(hops=2, hop1=[(1, 2)], later=[(3, 1), (4, 1)]), RIVR=dict(hops=2, hop1=[(5, 6)], later=[(7, 5)]), RIS=dict(hops=3, hop1=[(8, 9), (8, 10)], later=[(11, 8)]),
              RIAL=dict(hops=2, hop1=[(12, 13)], later=[(14, 12)]), RMDR=dict(hops=3, hop1=[(15, 16)], later=[(17, 15)]))
IDS = ['AWAL', 'ASEL', 'AIYL', 'AIAL', 'RMDR', 'RIVR', 'X']


def masks(edges):
    n = len(IDS)
    chem = np.zeros((n, n), bool)
    for pre, post in edges:
        chem[IDS.index(post), IDS.index(pre)] = True
    return dict(ids=IDS, chemical=chem, gap=np.zeros((n, n), bool), channels=np.ones((n, 2), bool))


def test_path_by_hop_splits_first_hop_from_later_hops():
    m = masks([('ASEL', 'AIYL'), ('ASEL', 'AIAL'), ('AIYL', 'RMDR'), ('AIAL', 'RMDR'), ('AWAL', 'X'), ('X', 'RIVR'), ('X', 'AIYL')])
    path = gp.path_by_hop(m, 'ASE', 'RMDR')
    pairs = lambda es: {(IDS[p], IDS[q]) for p, q in es}
    assert path['hops'] == 2 and pairs(path['hop1']) == {('AIYL', 'ASEL'), ('AIAL', 'ASEL')} and pairs(path['later']) == {('RMDR', 'AIYL'), ('RMDR', 'AIAL')}
    assert gp.path_by_hop(m, 'AWA', 'RMDR')['hops'] == 3 and gp.path_by_hop(m, 'AWA', 'RMDR', max_hops=2) is None
    assert gp.path_by_hop(m, 'ASE', 'RIVR') is None and gp.path_by_hop(m, 'ASE', 'ASEL') is None


def test_cfg_tag_mk_cfg_groups_and_edge_vectors():
    base = gp.mk_cfg(64, 8, 1000)
    assert gp.cfg_tag(base) == 'a64b8g1000' and gp.mk_cfg(64, 8, 1000, knobs=dict(NCA=0., CCA1=.00000001))['knobs'] == {}
    vec = gp.mk_cfg(64, [8, 1], 1000)
    assert gp.cfg_tag(vec) == 'a64bv8-1g1000' and vec['b'] == [8., 1.]
    knob = gp.mk_cfg(64, 8, 1000, knobs=dict(SHL1=-.04, NCA=.02))
    assert gp.cfg_tag(knob) == 'a64b8g1000_NCA+0.0200_SHL1-0.0400'
    full = dict(knob, start=dict(target='RIVR', a=16., b=1.), noise=dict(sigma_edges=.02, sigma_dens=.05, seed=101))
    assert len({gp.cfg_tag(c) for c in (base, vec, knob, full, dict(base, start=dict(target='RIS', a=16., b=1.)))}) == 5
    assert gp.groups_of(ROUTES['stop'], 1., 1.) == []
    assert [g['scale'] for g in gp.groups_of(ROUTES['stop'], 64., 8.)] == [64., 8., 8.]                     # one group per later edge
    assert [(g['edges'], g['scale']) for g in gp.groups_of(ROUTES['stop'], 1., [1., 8.])] == [([[4, 1]], 8.)]
    with pytest.raises(ValueError):
        gp.groups_of(ROUTES['stop'], 1., [1., 8., 2.])
    assert gp.edge_vectors(ROUTES['stop'], 8.) == [[8., 1.], [1., 8.]]
    rows = gp.stage1_rows(ROUTES)
    assert len(rows) == len(gp.HOP1_SCALES) * len(gp.LATER_SCALES) * len(gp.GAINS) + len(gp.EDGE_SCALES) * 2 and len({r['id'] for r in rows}) == len(rows)
    row = gp.make_row('2', 'nominal', dict(base, start=dict(target='RIS', a=4., b=4.)), ROUTES)
    assert [g['scale'] for g in row['groups']] == [64., 8., 8., 4., 4.] and row['id'].endswith('__nominal')


def probe_rec(cfg, hz, latched=True, pre=.038):
    row = gp.make_row('1', 'probe', cfg, ROUTES)
    return dict(id=row['id'], status='ok', cfg=cfg, stage='1', metrics=th.probe_metrics(hz, pre=pre, late=1e-6 if latched else .04, s_post=.99 if latched else 0.))


def test_seed_chains_one_per_lineage_closest_first():
    rows = [dict(id=r['id'], cfg=r['cfg'], metrics=r['metrics']) for r in (
        probe_rec(gp.mk_cfg(64, 8, 1000), 2.17), probe_rec(gp.mk_cfg(64, 8, 3000), 2.17), probe_rec(gp.mk_cfg(64, 16, 1000), 2.23), probe_rec(gp.mk_cfg(64, 5, 1000), 2.0, latched=False),
        probe_rec(gp.mk_cfg(64, 8, 1000, knobs=dict(SHL1=-.02)), 2.1))]
    chains = gp.seed_chains(rows, limit=3)
    assert [(c['cfg']['b'], c['cfg']['gain']) for c in chains] == [(8., 1000.), (8., 3000.), (16., 1000.)]            # the knob run shares the first lineage and is not a second chain... best of it wins
    assert chains[0]['cfg']['knobs'] == {'SHL1': -.02} and chains[0]['hz'] == pytest.approx(2.1)


def test_descent_rows_cover_both_signs_and_descent_update_accepts_the_best_valid_change():
    cfg = gp.mk_cfg(64, 8, 1000, knobs=dict(SHL1=-.02))
    chain = dict(cfg=cfg, hz=2.13, step=0, done=False, found=False, history=[(gp.cfg_tag(cfg), 2.13)])
    rows = gp.descent_rows(chain, ROUTES)
    assert len(rows) == 2 * len(gp.KNOBS) and len({r['id'] for r in rows}) == len(rows) and 'EGL19' not in {k for r in rows for k in r['cfg']['knobs']}
    by_id = {}
    for r in rows:
        k = [(n, v) for n, v in r['cfg']['knobs'].items()]
        hz = 2.13 + 6. * (r['cfg']['knobs'].get('SHL1', 0.) + .02)                     # only SHL1 moves the frequency (monotone)
        by_id[r['id']] = probe_rec(r['cfg'], hz, latched=not (r['cfg']['knobs'].get('KCNL', 0) < 0))
    gp.descent_update(chain, by_id, ROUTES)
    assert chain['cfg']['knobs']['SHL1'] == pytest.approx(-.04) and chain['hz'] == pytest.approx(2.01) and chain['step'] == 0 and not chain['done'] and len(chain['history']) == 2
    stuck = dict(cfg=cfg, hz=1.5, step=0, done=False, found=False, history=[])
    gp.descent_update(stuck, by_id, ROUTES)                                              # nothing lowers a frequency of 1.5 Hz: step up
    assert stuck['step'] == 1 and not stuck['done']
    gp.descent_update(stuck, by_id, ROUTES)
    assert stuck['done'] and not stuck['found']


def test_descent_ignores_changes_that_lose_the_stop_or_the_gait():
    cfg = gp.mk_cfg(64, 8, 1000)
    chain = dict(cfg=cfg, hz=2.17, step=0, done=False, found=False, history=[(gp.cfg_tag(cfg), 2.17)])
    by_id = {}
    for r in gp.descent_rows(chain, ROUTES):
        by_id[r['id']] = probe_rec(r['cfg'], 1.9, latched=False)                          # a lower frequency but the stop is lost
    gp.descent_update(chain, by_id, ROUTES)
    assert chain['cfg'] == cfg and chain['step'] == 1


def test_select_relaxed_functional_and_key():
    a = dict(id='a', cfg=gp.mk_cfg(64, 8, 1000, knobs={'SHL1': -.06}), metrics=th.probe_metrics(1.85))
    b = dict(id='b', cfg=gp.mk_cfg(64, 6, 1000), metrics=th.probe_metrics(1.85))
    c = dict(id='c', cfg=gp.mk_cfg(64, 16, 3000), metrics=th.probe_metrics(2.2))
    assert gp.select_stops([a, b, c]) == [b['cfg'], a['cfg']]                           # fewer knobs first at equal margin
    assert gp.select_stops([c]) == [] and gp.relaxed_stops([c, dict(c, id='d', cfg=gp.mk_cfg(64, 12, 1000), metrics=th.probe_metrics(2.1))], count=1) == [gp.mk_cfg(64, 12, 1000)]
    good = th.h12_metrics(False, on=(True, True, True), off=(1e-5,))
    for w in good['on']:
        w.update(amplitudes=[.004, .04, .013], amplitude_floor=[.003] * 3, maximum_interpeak_gap_s=[.6, .6, .6])
    assert gp.functional(good)
    slow = json.loads(json.dumps(good))
    slow['on'][1]['amplitudes'] = [.0001, .04, .013]
    assert not gp.functional(slow)
    gap = json.loads(json.dumps(good))
    gap['on'][2]['maximum_interpeak_gap_s'] = [.6, 1.4, .6]
    assert not gp.functional(gap) and not gp.functional(dict(good, off=[dict(passed=False, maximum_raw_joint_range_rad=.04)]))
    rec = lambda m: dict(status='ok', metrics=m)
    assert gp.h12_key(rec(dict(good, control_passed=True)))[0] and gp.h12_key(rec(good)) > gp.h12_key(rec(slow))


def fake_rules(row, probe_hz):
    cfg, case = row['cfg'], row['protocol']
    if case == 'probe':
        b = max(cfg['b']) if isinstance(cfg['b'], list) else cfg['b']
        latched = cfg['a'] >= 64 and b >= 8 and cfg['gain'] >= 1000
        return th.probe_metrics(probe_hz(cfg), late=1e-6 if latched else .04, s_post=.99 if latched else 0.)
    start = cfg.get('start')
    works = bool(start) and start['target'] == 'RIVR' and start['a'] == 16. and start['b'] == 4.
    if case in gp.gh.NEGATIVE:
        m = th.h12_metrics(False, off=(1e-5,) if case == 'start-blocked' else (.04,))
        if case == 'start-blocked':
            m['on'][1]['maximum_raw_joint_range_rad'] = m['on'][2]['maximum_raw_joint_range_rad'] = 5e-5
        return m
    in_band = 1.62 <= probe_hz(cfg) <= 1.98                                              # bc.metrics enforces the frequency band
    m = th.h12_metrics(works and in_band, on=(True, works and in_band, works and in_band), off=(1e-5,) if works else (.04,), total=0. if works else 3.)
    for w in m['on']:
        w.update(amplitudes=[.004, .04, .013] if works else [.0001, .04, .013], amplitude_floor=[.003] * 3, maximum_interpeak_gap_s=[.6, .6, .6])
    return m


def fake_batch(probe_hz, log):
    def batch(run_dir, rows, cpu, allowance_end, retry_errors, started):
        log.append(rows[0]['stage'])
        ge.write_tasks(run_dir, rows)
        (run_dir/'results').mkdir(exist_ok=True)
        for row in rows:
            record = dict(row, status='ok', metrics=fake_rules(row, probe_hz))
            if row['protocol'] != 'probe':
                record.update(pre_cue_joints_sha256='a' * 64, pre_start_joints_sha256='c' * 64)
            (run_dir/'results'/f"{row['id']}.json").write_text(json.dumps(record))
        return dict(finished=len(rows), errors=0, abort_reason=None)
    return batch


def base_hz(cfg):
    b = max(cfg['b']) if isinstance(cfg['b'], list) else cfg['b']
    k = cfg['knobs']
    return 1.9 + .05 * b + 6. * k.get('SHL1', 0.) + 40. * k.get('SHK1', 0.) ** 2 + 2. * k.get('CCA1', 0.)         # SHL1 is monotone, SHK1 raises the frequency on both sides


def test_pipeline_descends_through_the_knobs_then_completes(tmp_path, monkeypatch):
    log = []
    monkeypatch.setattr(gp, 'build_routes', lambda m: ROUTES)
    monkeypatch.setattr(gp, 'batch', fake_batch(base_hz, log))
    d = gp.run_stages(tmp_path, dict(ids=['A']), [0], float('inf'), 0., False)
    assert d['errors'] == [], d
    s1 = d['stages']['1']
    assert log.count('1k') >= 2 and s1['descent']['rounds'] >= 2 and s1['stop_ok'] > 0 and not s1['relaxed'] and any(c['found'] for c in s1['descent']['chains'])
    assert d['stages']['2']['control_passed'] and all('RIVRa16b4' in t for t in d['stages']['2']['control_passed'])
    assert all(v['battery_passed'] for v in d['stages']['3']['verdicts'].values())
    assert all(v['runs'] == gp.NOISE_SEEDS for e in d['stages']['4']['ensembles'].values() for v in e.values())
    board = gp.report(tmp_path)
    assert board['h12'][0]['control_passed'] and 'sloppy-subspace' in (tmp_path/'hops.md').read_text()


def test_pipeline_skips_descent_when_the_frequency_is_already_fine(tmp_path, monkeypatch):
    log = []
    monkeypatch.setattr(gp, 'build_routes', lambda m: ROUTES)
    monkeypatch.setattr(gp, 'batch', fake_batch(lambda cfg: 1.85, log))
    d = gp.run_stages(tmp_path, dict(ids=['A']), [0], float('inf'), 0., False)
    assert d['errors'] == [] and 'descent' in d['stages']['1'] and '1k' not in log and len(d['stages']['1']['selected']) == gp.TOP_STOPS


def test_pipeline_falls_back_to_relaxed_stops_and_stops_without_a_strict_pass(tmp_path, monkeypatch):
    log = []
    monkeypatch.setattr(gp, 'build_routes', lambda m: ROUTES)
    monkeypatch.setattr(gp, 'batch', fake_batch(lambda cfg: 2.3, log))                  # no knob changes the frequency
    d = gp.run_stages(tmp_path, dict(ids=['A']), [0], float('inf'), 0., False)
    s1 = d['stages']['1']
    assert s1['stop_ok'] == 0 and s1['relaxed'] and len(s1['selected']) == gp.RELAXED_STOPS and s1['descent']['rounds'] >= 1 and all(c['done'] for c in s1['descent']['chains'])
    assert any('relaxed' in e for e in d['errors']) and any('strict' in e for e in d['errors']) and '2' in d['stages'] and '3' not in d['stages']
    assert d['stages']['2']['functional'] and d['stages']['2']['control_passed'] == []


def test_pipeline_reports_when_nothing_latches(tmp_path, monkeypatch):
    monkeypatch.setattr(gp, 'build_routes', lambda m: ROUTES)
    monkeypatch.setattr(gp, 'batch', fake_batch(lambda cfg: 2.3, []))
    monkeypatch.setattr(gp, 'latched', lambda m: False)
    d = gp.run_stages(tmp_path, dict(ids=['A']), [0], float('inf'), 0., False)
    assert d['errors'] == ['no latched stop in stage 1; later stages not run'] and '2' not in d['stages']
