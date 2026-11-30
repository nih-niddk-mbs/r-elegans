import json

import numpy as np
import pytest

from scripts import gait_ensemble as ge
from scripts import gait_h12 as gh

ROUTES = dict(stop=dict(hops=2, edges=[(1, 2), (3, 4)]), RIVR=dict(hops=2, edges=[(5, 6)]), RIS=dict(hops=3, edges=[(7, 8), (9, 10)]),
              RIAL=dict(hops=2, edges=[(11, 12)]), RMDR=dict(hops=3, edges=[(13, 14)]))


def probe_metrics(hz, pre=.038, late=1e-6, s_post=.99, gait_pass=None, cycles=(.0035, .038, .012)):
    passed = (1.62 <= hz <= 1.98) if gait_pass is None else gait_pass
    return dict(pre_range_rad=pre, post_range_rad=.001, late_range_rad=late, suppression_post=s_post, suppression_late=1., suppression_transient=1., gait_pre_passed=passed,
                gait_pre=dict(passed=passed, median_hz=hz, min_cycles_rad=list(cycles)))


def probe_record(scale, gain, cca1, hz, **kw):
    cfg = gh.stop_cfg(scale, gain, cca1)
    return dict(id=gh.make_row('1', 'probe', cfg, ROUTES)['id'], status='ok', cfg=cfg, metrics=probe_metrics(hz, **kw))


def test_cfg_tag_and_ids_unique_and_stage1_grid():
    rows = gh.stage1_rows(ROUTES)
    assert len(rows) == len(gh.STOP_SCALES) * len(gh.STOP_GAINS) * len(gh.CCA1_GRID) and len({r['id'] for r in rows}) == len(rows)
    a = gh.stop_cfg(16, 1000, .02)
    assert gh.cfg_tag(a) != gh.cfg_tag(dict(a, start=dict(target='RIVR', scale=16.))) != gh.cfg_tag(dict(a, start=dict(target='RIS', scale=16.), noise=dict(sigma_edges=.02, sigma_dens=.05, seed=101)))
    row = gh.make_row('2', 'nominal', dict(a, start=dict(target='RIS', scale=4.)), ROUTES)
    assert row['id'].endswith('__nominal') and row['start_edges'] == [[7, 8], [9, 10]] and row['stop_edges'] == [[1, 2], [3, 4]]


def test_stop_ok_near_miss_and_margin():
    assert gh.stop_ok(probe_metrics(1.85)) and not gh.stop_ok(probe_metrics(1.85, late=2e-4)) and not gh.stop_ok(probe_metrics(1.85, s_post=.5)) and not gh.stop_ok(probe_metrics(2.2))
    assert gh.near_miss(probe_metrics(2.2)) and not gh.near_miss(probe_metrics(1.85)) and not gh.near_miss(probe_metrics(2.2, pre=1e-4)) and not gh.near_miss(probe_metrics(2.2, late=1e-2))
    assert gh.gait_margin(probe_metrics(1.80)) > gh.gait_margin(probe_metrics(1.95)) > gh.gait_margin(probe_metrics(1.99))
    assert gh.gait_margin(dict(gait_pre=dict(median_hz=None))) == -9.


def test_refinement_rows_estimate_cca1_and_skip_existing():
    rows = [dict(id=r['id'], cfg=r['cfg'], metrics=r['metrics']) for r in
            (probe_record(16, 1000, 0., 2.22), probe_record(12, 300, .02, 1.85), probe_record(8, 100, 0., 2.0, late=1e-2))]
    extra = gh.refinement_rows(rows, ROUTES)
    cca1 = sorted(r['cfg']['cca1'] for r in extra)
    assert len(extra) == 3 and all(r['cfg']['stop_scale'] == 16. and r['cfg']['gain'] == 1000. for r in extra)
    assert cca1[1] == pytest.approx(-.05, abs=.003) or cca1[1] < -.03                    # about -0.05 for a 0.4 Hz drop at 8 Hz per unit
    assert gh.refinement_rows(rows + [dict(id=r['id'], cfg=r['cfg'], metrics=probe_metrics(1.9)) for r in extra], ROUTES) == []


def test_select_stops_by_margin_then_gain():
    rows = [dict(id=f'x{i}', cfg=gh.stop_cfg(s, g, c), metrics=probe_metrics(hz)) for i, (s, g, c, hz) in enumerate([(16, 1000, 0., 1.80), (12, 300, .01, 1.95), (24, 100, -.02, 1.80), (8, 100, 0., 2.3)])]
    picked = gh.select_stops(rows, count=3)
    assert [c['gain'] for c in picked] == [100., 1000., 300.] and len(picked) == 3             # equal margin: lower gain first; the 2.3 Hz run is not a stop_ok


def h12_metrics(passed, on=(True, True, True), off=(1e-5,), total=0.):
    on_rows = [dict(passed=bool(p), frequency_hz=[1.9] * 3, maximum_raw_joint_range_rad=.04 if p else 5e-5) for p in on]
    off_rows = [dict(passed=r <= 1e-4, maximum_raw_joint_range_rad=r) for r in off]
    return dict(control_passed=passed, swimming_passed=False, total=total, on=on_rows, off=off_rows, transition_latencies=[], safety_passed=True, initial_movement_passed=bool(on[0]))


def h12_record(cfg, case, metrics, **extra):
    row = gh.make_row('2', case, cfg, ROUTES)
    return dict(row, status='ok', metrics=metrics, **extra)


def test_h12_key_and_candidates_ordering_and_noise_excluded():
    base = gh.stop_cfg(16, 1000, 0.)
    good = h12_record(dict(base, start=dict(target='RIVR', scale=16.)), 'nominal', h12_metrics(True))
    partial = h12_record(dict(base, start=dict(target='RIS', scale=16.)), 'nominal', h12_metrics(False, on=(True, False, False), off=(1e-5,), total=3.))
    worse = h12_record(dict(base, start=dict(target='RIS', scale=4.)), 'nominal', h12_metrics(False, on=(True, False, False), off=(.04,), total=5.))
    stop_only = h12_record(base, 'nominal', h12_metrics(True))
    noisy = h12_record(dict(base, start=dict(target='RIVR', scale=16.), noise=dict(sigma_edges=.02, sigma_dens=.05, seed=101)), 'nominal', h12_metrics(True))
    records = {r['id']: r for r in (good, partial, worse, stop_only, noisy)}
    order = [r['id'] for r in gh.h12_candidates(records)]
    assert order == [good['id'], partial['id'], worse['id']] and stop_only['id'] not in order and noisy['id'] not in order
    assert [r['id'] for r in gh.passing(records)] == [good['id']] and stop_only['id'] in [r['id'] for r in gh.h12_candidates(records, require_start=False)]


def test_refine_and_wide_rows():
    stop = gh.stop_cfg(16, 1000, 0.)
    cand = h12_record(dict(stop, start=dict(target='RIVR', scale=16.)), 'nominal', h12_metrics(False))
    rows = gh.refine_start_rows([cand], ROUTES)
    assert len(rows) == 6 and sorted(r['cfg']['start']['scale'] for r in rows if r['cfg']['gain'] == 1000.) == [8., 11.36, 22.56, 32.]
    assert {r['cfg']['gain'] for r in rows} == {500., 1000., 2000.} and len({r['id'] for r in rows}) == 6
    wide = gh.wide_rows([stop, gh.stop_cfg(12, 300, .01), gh.stop_cfg(24, 100, 0.)], ROUTES)
    assert len(wide) == 2 * len(gh.WIDE_TARGETS) * len(gh.WIDE_SCALES) * len(gh.WIDE_GAIN_MULTS)
    assert not gh.wide_rows([stop], dict(ROUTES, RIAL=None, RMDR=None, RIS=None)) == [] and len(gh.wide_rows([stop], dict(ROUTES, RIAL=None, RMDR=None, RIS=None))) == len(gh.WIDE_SCALES) * len(gh.WIDE_GAIN_MULTS)


def battery_records(cfg, nominal_pass=True, stop_blocked_pass=False, shared=True):
    records = {}
    sha = 'a' * 64
    for case in gh.POSITIVE + gh.NEGATIVE:
        passed = case in gh.POSITIVE and nominal_pass
        if case == 'stop-blocked':
            passed = stop_blocked_pass
        metrics = h12_metrics(passed, on=(True, True, True), off=(1e-5,) if case in gh.POSITIVE or case == 'start-blocked' else (.04,))
        if case == 'start-blocked':
            metrics['on'][1]['maximum_raw_joint_range_rad'] = metrics['on'][2]['maximum_raw_joint_range_rad'] = 5e-5
        r = h12_record(cfg, case, metrics, pre_cue_joints_sha256=sha if shared else 'b' * 64 if case == 'no-cue' else sha, pre_start_joints_sha256='c' * 64)
        records[r['id']] = r
    return records


def test_battery_verdict_pass_and_each_failure_mode():
    cfg = dict(gh.stop_cfg(16, 1000, 0.), start=dict(target='RIVR', scale=16.))
    assert gh.battery_verdict(battery_records(cfg), cfg)['battery_passed'] is True
    assert 'controller-group' in gh.battery_verdict(battery_records(cfg), cfg)['not_run']
    v = gh.battery_verdict(battery_records(cfg, stop_blocked_pass=True), cfg)
    assert not v['battery_passed'] and not v['negatives']['stop-blocked']
    v = gh.battery_verdict(battery_records(cfg, shared=False), cfg)                                        # the no-cue run differs before the cue
    assert not v['specificity']['no-cue'] and not v['battery_passed']
    records = battery_records(cfg)
    records[f"H__{gh.cfg_tag(cfg)}__start-blocked"]['pre_start_joints_sha256'] = 'd' * 64
    assert not gh.battery_verdict(records, cfg)['specificity']['start-blocked']
    del records[f"H__{gh.cfg_tag(cfg)}__repeat"]
    v = gh.battery_verdict(records, cfg)
    assert v['complete'] is False and v['missing'] == ['repeat']


def test_ensemble_rows_and_summary():
    cfg = dict(gh.stop_cfg(16, 1000, 0.), start=dict(target='RIVR', scale=16.))
    cand = h12_record(cfg, 'nominal', h12_metrics(True))
    rows = gh.ensemble_rows([cand], ROUTES)
    assert len(rows) == len(gh.NOISE_LEVELS) * gh.NOISE_SEEDS and len({r['id'] for r in rows}) == len(rows) and all(r['cfg']['noise'] for r in rows)
    records = {}
    for i, r in enumerate(rows):
        records[r['id']] = dict(r, status='ok', metrics=h12_metrics(i % 3 != 0, off=(1e-5,) if i % 2 else (.04,)))
    summary = gh.ensemble_summary(records, cfg)
    assert set(summary) == {'0.02/0.05', '0.05/0.1'} and all(v['runs'] == gh.NOISE_SEEDS for v in summary.values()) and summary['0.02/0.05']['control_passed'] == 8
    assert gh.ensemble_summary({}, cfg)['0.02/0.05']['runs'] == 0


def fake_batch_factory(rules):
    def fake(run_dir, rows, cpu, allowance_end, retry_errors, started):
        ge.write_tasks(run_dir, rows)
        for row in rows:
            record = dict(row, status='ok', metrics=rules(row))
            if row['protocol'] != 'probe':
                record.update(pre_cue_joints_sha256='a' * 64, pre_start_joints_sha256='c' * 64)
            (run_dir/'results').mkdir(exist_ok=True)
            (run_dir/'results'/f"{row['id']}.json").write_text(json.dumps(record))
        return dict(finished=len(rows), errors=0, abort_reason=None)
    return fake


def good_rules(row):
    cfg, case = row['cfg'], row['protocol']
    if case == 'probe':
        latched = cfg['stop_scale'] >= 12 and cfg['gain'] >= 300
        hz = 2.1 + 8. * cfg['cca1']
        return probe_metrics(hz, late=1e-6 if latched else .04, s_post=.99 if latched else 0.)
    works = bool(cfg.get('start')) and cfg['start']['target'] == 'RIVR' and cfg['start']['scale'] == 16.
    if case in gh.NEGATIVE:
        m = h12_metrics(False, off=(1e-5,) if case == 'start-blocked' else (.04,))
        if case == 'start-blocked':
            m['on'][1]['maximum_raw_joint_range_rad'] = m['on'][2]['maximum_raw_joint_range_rad'] = 5e-5
        return m
    return h12_metrics(works, on=(True, works, works), off=(1e-5,) if works else (.04,), total=0. if works else 3.)


def test_pipeline_end_to_end_with_a_fake_evaluator(tmp_path, monkeypatch):
    monkeypatch.setattr(gh, 'build_routes', lambda masks: ROUTES)
    monkeypatch.setattr(gh, 'batch', fake_batch_factory(good_rules))
    decisions = gh.run_stages(tmp_path, dict(ids=['A']), [0], float('inf'), 0., False)
    assert decisions['errors'] == [], decisions
    assert decisions['stages']['1']['stop_ok'] > 0 and len(decisions['stages']['1']['selected']) == gh.TOP_STOPS
    assert decisions['stages']['2']['control_passed'] and all('RIVRx16' in t for t in decisions['stages']['2']['control_passed'])
    assert all(v['battery_passed'] for v in decisions['stages']['3']['verdicts'].values())
    assert set(decisions['stages']['4']['ensembles']) and all(v['runs'] == gh.NOISE_SEEDS for e in decisions['stages']['4']['ensembles'].values() for v in e.values())
    board = gh.report(tmp_path)
    assert board['h12'][0]['control_passed'] and 'sloppy-subspace' in (tmp_path/'h12.md').read_text()


def test_pipeline_stops_when_no_stop_or_no_start(tmp_path, monkeypatch):
    monkeypatch.setattr(gh, 'build_routes', lambda masks: ROUTES)
    monkeypatch.setattr(gh, 'batch', fake_batch_factory(lambda row: probe_metrics(2.3, late=.04, s_post=0.)))
    (tmp_path / 'a').mkdir()
    d = gh.run_stages(tmp_path / 'a', dict(ids=['A']), [0], float('inf'), 0., False)
    assert d['errors'] and 'no stop configuration' in d['errors'][0] and '2' not in d['stages']

    def no_start(row):
        return good_rules(row) if row['protocol'] == 'probe' else h12_metrics(False, on=(True, False, False), off=(.04,), total=4.)
    monkeypatch.setattr(gh, 'batch', fake_batch_factory(no_start))
    (tmp_path / 'b').mkdir()
    d = gh.run_stages(tmp_path / 'b', dict(ids=['A']), [0], float('inf'), 0., False)
    assert 'no start/stop candidate' in d['errors'][0] and '3' not in d['stages'] and d['stages']['2']['control_passed'] == []


def test_pipeline_widens_start_search_only_when_nothing_passes(tmp_path, monkeypatch):
    seen = []

    def only_wide(row):
        if row['protocol'] == 'probe':
            return good_rules(row)
        start = row['cfg'].get('start')
        ok = bool(start) and start['target'] == 'RIAL' and start['scale'] == 8. and row['stage'] == '2c'
        return h12_metrics(ok, on=(True, ok, ok), off=(1e-5,) if ok else (.04,))
    base = fake_batch_factory(only_wide)

    def recording(run_dir, rows, *a):
        seen.append(rows[0]['stage'])
        return base(run_dir, rows, *a)
    monkeypatch.setattr(gh, 'build_routes', lambda masks: ROUTES)
    monkeypatch.setattr(gh, 'batch', recording)
    d = gh.run_stages(tmp_path, dict(ids=['A']), [0], float('inf'), 0., False)
    assert '2c' in seen and d['stages']['2']['control_passed'] and all('RIALx8' in t for t in d['stages']['2']['control_passed'])
