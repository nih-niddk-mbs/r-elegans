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


def test_cfg_tag_mk_cfg_and_groups():
    base = gp.mk_cfg(16, 4, 1000)
    assert gp.cfg_tag(base) == 'a16b4g1000' and gp.mk_cfg(16, 4, 1000, knobs=dict(NCA=0., CCA1=.00000001))['knobs'] == {}
    knob = gp.mk_cfg(16, 4, 1000, knobs=dict(SHK1=.05, NCA=-.02))
    assert gp.cfg_tag(knob) == 'a16b4g1000_NCA-0.0200_SHK1+0.0500'
    full = dict(knob, start=dict(target='RIVR', a=16., b=1.), noise=dict(sigma_edges=.02, sigma_dens=.05, seed=101))
    assert len({gp.cfg_tag(c) for c in (base, knob, full, dict(base, start=dict(target='RIS', a=16., b=1.)))}) == 4
    assert gp.groups_of(ROUTES['stop'], 1., 1.) == [] and len(gp.groups_of(ROUTES['stop'], 16., 1.)) == 1
    row = gp.make_row('2', 'nominal', dict(base, start=dict(target='RIS', a=4., b=4.)), ROUTES)
    assert [g['scale'] for g in row['groups']] == [16., 4., 4., 4.] and row['id'].endswith('__nominal') and len(gp.stage1_rows(ROUTES)) == 4 * 5 * 4


def probe_rec(cfg, hz, latched=True, pre=.038):
    row = gp.make_row('1', 'probe', cfg, ROUTES)
    m = th.probe_metrics(hz, pre=pre, late=1e-6 if latched else .04, s_post=.99 if latched else 0.)
    return dict(id=row['id'], status='ok', cfg=cfg, stage='1', metrics=m)


def test_slopes_and_correction_rows():
    base_cfg = gp.mk_cfg(16, 4, 1000)
    base = probe_rec(base_cfg, 2.25)
    by_id = {base['id']: base}
    for name, slope in dict(SHK1=-6., NCA=-5.5, CCA1=.1, EGL19=2.).items():
        for sign in (1, -1):
            cfg = gp.mk_cfg(16, 4, 1000, knobs={name: sign * gp.SCAN_DELTA})
            r = probe_rec(cfg, 2.25 + slope * sign * gp.SCAN_DELTA)
            by_id[r['id']] = r
    lost = gp.mk_cfg(16, 4, 1000, knobs={'KCNL': -gp.SCAN_DELTA})
    by_id['P__' + gp.cfg_tag(lost)] = probe_rec(lost, 2.0, latched=False)
    slopes = gp.slopes_for(by_id, base)
    assert slopes['SHK1'] == pytest.approx(-6.) and slopes['NCA'] == pytest.approx(-5.5) and slopes['CCA1'] == pytest.approx(.1) and 'KCNL' not in slopes and 'IRK' not in slopes
    rows = gp.correction_rows(base, slopes, ROUTES)
    assert len(rows) == 2 * len(gp.CORRECT_FACTORS)                       # only the two knobs with |slope| >= MIN_SLOPE
    shk = sorted(r['cfg']['knobs'].get('SHK1') for r in rows if 'SHK1' in r['cfg']['knobs'])
    assert shk[2] == pytest.approx((gp.TARGET_HZ - 2.25) / -6., abs=1e-3) and shk == sorted(shk)
    assert gp.scan_rows([base], ROUTES) and len(gp.scan_rows([base], ROUTES)) == 2 * len(gp.KNOBS)


def test_secant_rows_use_the_moved_knob_and_origin_slope():
    base_cfg = gp.mk_cfg(16, 4, 1000)
    moved = gp.mk_cfg(16, 4, 1000, knobs={'SHK1': .05})
    row = dict(probe_rec(moved, 1.95))
    rows = gp.secant_rows([dict(id=row['id'], cfg=moved, metrics=row['metrics'])], {gp.lineage(base_cfg): dict(SHK1=-6.)}, ROUTES)
    assert len(rows) == len(gp.SECANT_FACTORS)
    assert sorted(r['cfg']['knobs']['SHK1'] for r in rows)[1] == pytest.approx(.05 + (gp.TARGET_HZ - 1.95) / -6., abs=1e-3)
    assert gp.secant_rows([dict(id=row['id'], cfg=base_cfg, metrics=row['metrics'])], {}, ROUTES) == []          # nothing moved, nothing to refine


def test_select_stops_prefers_margin_then_fewer_knobs():
    a = dict(id='a', cfg=gp.mk_cfg(16, 4, 1000, knobs={'SHK1': .07}), metrics=th.probe_metrics(1.82))
    b = dict(id='b', cfg=gp.mk_cfg(16, 2, 1000), metrics=th.probe_metrics(1.82))
    c = dict(id='c', cfg=gp.mk_cfg(16, 1, 3000), metrics=th.probe_metrics(2.2))
    assert [x['id'] for x in (a, b)] and gp.select_stops([a, b, c]) == [b['cfg'], a['cfg']]


def fake_rules(row, probe_hz):
    cfg, case = row['cfg'], row['protocol']
    if case == 'probe':
        latched = cfg['a'] >= 16 and cfg['gain'] >= 1000
        return th.probe_metrics(probe_hz(cfg), late=1e-6 if latched else .04, s_post=.99 if latched else 0.)
    start = cfg.get('start')
    works = bool(start) and start['target'] == 'RIVR' and start['a'] == 16. and start['b'] == 4.
    if case in gp.gh.NEGATIVE:
        m = th.h12_metrics(False, off=(1e-5,) if case == 'start-blocked' else (.04,))
        if case == 'start-blocked':
            m['on'][1]['maximum_raw_joint_range_rad'] = m['on'][2]['maximum_raw_joint_range_rad'] = 5e-5
        return m
    return th.h12_metrics(works, on=(True, works, works), off=(1e-5,) if works else (.04,), total=0. if works else 3.)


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


def test_pipeline_needs_the_knob_search_then_completes(tmp_path, monkeypatch):
    log = []
    probe_hz = lambda cfg: 2.25 + .1 * cfg['knobs'].get('CCA1', 0.) - 6. * cfg['knobs'].get('SHK1', 0.) - 5.5 * cfg['knobs'].get('NCA', 0.) + 2. * cfg['knobs'].get('EGL19', 0.)
    monkeypatch.setattr(gp, 'build_routes', lambda m: ROUTES)
    monkeypatch.setattr(gp, 'batch', fake_batch(probe_hz, log))
    d = gp.run_stages(tmp_path, dict(ids=['A']), [0], float('inf'), 0., False)
    assert d['errors'] == [], d
    assert log.count('1k') >= 2 and d['stages']['1']['knobs']['rounds'] >= 1 and d['stages']['1']['stop_ok'] > 0
    assert d['stages']['1']['knobs']['slopes'] and d['stages']['2']['control_passed'] and all('RIVRa16b4' in t for t in d['stages']['2']['control_passed'])
    assert all(v['battery_passed'] for v in d['stages']['3']['verdicts'].values())
    assert all(v['runs'] == gp.NOISE_SEEDS for e in d['stages']['4']['ensembles'].values() for v in e.values())
    board = gp.report(tmp_path)
    assert board['h12'][0]['control_passed'] and 'sloppy-subspace' in (tmp_path/'hops.md').read_text()


def test_pipeline_skips_the_knob_search_when_the_frequency_is_already_fine(tmp_path, monkeypatch):
    log = []
    monkeypatch.setattr(gp, 'build_routes', lambda m: ROUTES)
    monkeypatch.setattr(gp, 'batch', fake_batch(lambda cfg: 1.85, log))
    d = gp.run_stages(tmp_path, dict(ids=['A']), [0], float('inf'), 0., False)
    assert d['errors'] == [] and not any(s.startswith('1k') for s in log) and len(d['stages']['1']['selected']) == gp.TOP_STOPS


def test_pipeline_reports_when_nothing_latches_or_the_knobs_cannot_help(tmp_path, monkeypatch):
    monkeypatch.setattr(gp, 'build_routes', lambda m: ROUTES)
    (tmp_path/'a').mkdir()
    monkeypatch.setattr(gp, 'batch', fake_batch(lambda cfg: 2.3, []))
    d = gp.run_stages(tmp_path / 'a', dict(ids=['A']), [0], float('inf'), 0., False)       # latches at a>=16 but no knob helps (2.3 Hz fixed)
    assert d['errors'] and 'no stop configuration' in d['errors'][0] and d['stages']['1']['stop_ok'] == 0 and d['stages']['1']['knobs']['rounds'] >= 1
    assert d['stages']['1']['closest'] and '2' not in d['stages']
