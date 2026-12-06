import json

import numpy as np
import pytest

from scripts import peptide_scan as ps


def test_decode_maps_the_unit_cube_to_the_ranges_with_exact_zero_gains():
    lo = ps.decode(np.zeros(ps.D))
    hi = ps.decode(np.full(ps.D, 1. - 1e-12))
    for name, a, b in ps.DIMS:
        if name.startswith('g_'):
            assert lo[name] == 0. and hi[name] == pytest.approx(b, rel=1e-6)
        else:
            assert lo[name] == pytest.approx(a) and hi[name] == pytest.approx(b, rel=1e-6)
    just_on = ps.decode(np.full(ps.D, ps.ZERO_P + 1e-9))
    assert just_on['g_RIS'] == pytest.approx(.05, rel=1e-3)


def test_reference_rows_are_the_unmodified_network_and_the_e177_setting():
    control, e177 = ps.reference_values()
    assert all(control[n] == 0. for n, _, _ in ps.GAIN_DIMS) and control['s_riar_rmdr'] == 1. and control['s_asel_riar'] == 1.
    assert e177['g_RIS'] == e177['g_URXR'] == e177['g_IL2L'] == e177['g_RMFL'] == .3 and e177['tau_start'] == 2. and e177['g_ASEL_RMDR'] == 0.


def test_candidate_arrays_follow_the_group_and_entry_order():
    vals = [dict(g_RIS=1., g_URXR=2., g_IL2L=3., g_RMFL=4., g_ASEL_RMDR=5., g_ASEL_AVB=6., tau_start=2., tau_stop=7., s_riar_rmdr=1., s_asel_riar=1.)]
    entry_group = (0, 0, 1, 1, 2, 2, 3, 3, 4, 5)
    g, tau = ps.candidate_arrays(vals, entry_group)
    assert g.tolist() == [[1., 2., 3., 4., 5., 6.]] and tau.shape == (1, 10)
    assert tau[0].tolist() == [2.]*8 + [7., 7.]


def fake_row(i, control, total, u=True):
    return dict(id='s0b0i%d' % i, control=control, total=total, u=[.5]*ps.D if u else None, values={}, rest_range=[1e-4])


def test_propose_is_deterministic_and_switches_to_elite_resampling_in_phase_b():
    pytest.importorskip('scipy')
    rows = [fake_row(i, i < 3, float(i)) for i in range(40)]
    a1, u1 = ps.propose(np.random.default_rng([1, 0, 5]), 16, .1, rows)
    a2, u2 = ps.propose(np.random.default_rng([1, 0, 5]), 16, .1, rows)
    assert a1 == 'A' and np.array_equal(u1, u2) and u1.shape == (16, ps.D) and u1.min() >= 0. and u1.max() <= 1.
    phase, u = ps.propose(np.random.default_rng([1, 0, 6]), 200, .8, rows)
    assert phase == 'B' and u.min() >= 0. and u.max() <= 1.
    near_elite = np.mean(np.all(np.abs(u - .5) < .4, axis=1))
    assert near_elite > .5
    assert ps.propose(np.random.default_rng(1), 8, .8, rows[:3])[0] == 'A'      # too few elites: stay in phase A


def test_select_candidates_keeps_references_passers_and_best_near_misses_without_duplicates():
    rows = [fake_row(0, False, 9., u=False), fake_row(1, False, 9., u=False)]
    rows += [fake_row(i, i % 5 == 0, 10. - i*.1) for i in range(2, 40)]
    rows.append(dict(id='bad', error='x', control=False, total=1e9, u=[.5]*ps.D))
    chosen = ps.select_candidates(rows, n_pass=3, n_near=4)
    ids = [r['id'] for r in chosen]
    assert len(ids) == len(set(ids)) and 's0b0i0' in ids and 's0b0i1' in ids and 'bad' not in ids
    passers = [r for r in chosen if r['control']]
    assert len(passers) == 3 and all(p['total'] <= sorted(r['total'] for r in rows if r['control'])[2] for p in passers)
    assert len(chosen) == 2 + 3 + 4


def test_summarize_counts_positives_and_negatives_and_flags_the_full_ensemble():
    nominal = [dict(id='a', control=True, total=1., values={'x': 1}, rest_range=[5e-5]), dict(id='b', control=True, total=2., values={}, rest_range=[5e-5])]
    stage2 = [dict(id='a', case=c, control=True) for c in ps.POSITIVE if c != 'nominal'] + [dict(id='a', case=c, control=False) for c in ps.NEGATIVE]
    stage2 += [dict(id='b', case='repeat', control=False), dict(id='b', case='no-cue', control=True)]
    out = ps.summarize(nominal, stage2)
    assert out[0]['id'] == 'a' and out[0]['full'] and out[0]['positives_passed'] == 7 and out[0]['negatives_failed'] == 3
    b = out[1]
    assert b['id'] == 'b' and not b['full'] and b['positives_passed'] == 1 and b['negatives_failed'] == 0 and b['cases_run'] == 3
    json.dumps(out)


def test_row_from_metrics_keeps_flags_frequencies_and_rest_ranges():
    m = dict(control_passed=False, total=1.5, restart_loss=1., stop_loss=.5, safety_passed=True,
             on=[dict(passed=True, frequency_hz=[1.9, 1.95, None]), dict(passed=False, frequency_hz=[None, None, None])],
             off=[dict(maximum_raw_joint_range_rad=2.9e-4, passed=False)])
    r = ps.row_from_metrics(m)
    assert r['active'] == [True, False] and r['freq'] == [[1.9, 1.95], None] and r['rest_range'] == [2.9e-4] and r['rest_passed'] == [False]


def test_row_from_metrics_gap_loss_is_the_log_excess_of_the_longest_gap_over_one_second():
    def m(*gaps):
        return dict(control_passed=False, total=1., restart_loss=1., stop_loss=.5, safety_passed=True,
                    on=[dict(passed=False, frequency_hz=[1.9]*3, maximum_interpeak_gap_s=list(g)) for g in gaps], off=[])
    assert ps.row_from_metrics(m([.7, .9, .97]))['gap_loss'] == 0.
    assert ps.row_from_metrics(m([.7, 3.4, .5], [1.45, .6, .6]))['gap_loss'] == pytest.approx(np.log(3.4))


def test_phase_a_rates_split_gains_into_off_low_high_and_the_rest_into_thirds():
    rows = []
    for i in range(30):
        u = [(i + .5)/30]*ps.D
        rows.append(dict(id='r%d' % i, phase='A', u=u, control=bool(u[0] > .6), values={}))
    rows.append(dict(id='b', phase='B', u=[.9]*ps.D, control=True, values={}))
    r = ps.phase_a_rates(rows)
    off, low, high = r['g_RIS']['off'], r['g_RIS']['low'], r['g_RIS']['high']
    assert off[1] + low[1] + high[1] == 30 and off[0] == 0 and high[0] == high[1]
    assert sum(n for _, n in r['tau_start'].values()) == 30 and r['tau_start']['hi'][0] == r['tau_start']['hi'][1]


def test_print_report_runs_on_small_synthetic_files(tmp_path, capsys):
    from types import SimpleNamespace
    vals = {name: .5 for name, _, _ in ps.DIMS}
    rows = []
    for i in range(12):
        rows.append(dict(id='s0b0i%d' % i, shard=0, batch=0, idx=i, phase='A', u=[(i + .5)/12]*ps.D, values=vals, control=i % 2 == 0, total=float(i),
                         active=[True, True, True], freq=[[1.9, 1.9]]*3, rest_range=[5e-5], rest_passed=[True], safety=True, restart_loss=0., stop_loss=0.))
    (tmp_path/'explore-s0-00000.jsonl').write_text(''.join(json.dumps(r) + '\n' for r in rows))
    cands = ps.select_candidates(rows, n_pass=3, n_near=2)
    (tmp_path/'stage2-candidates.json').write_text(json.dumps(cands))
    s2 = [dict(id=c['id'], case=case, control=case in ps.POSITIVE and case != 'redundant', active=[True, False, True], freq=[[1.9, 1.9], None, [1.9, 1.9]],
               rest_range=[3e-4], rest_passed=[False]) for c in cands for case in ps.CASES2]
    (tmp_path/'stage2-repeat-0000.jsonl').write_text(''.join(json.dumps(r) + '\n' for r in s2))
    ps.print_report(SimpleNamespace(out_dir=tmp_path))
    text = capsys.readouterr().out
    assert 'failing positive case: {' in text and 'redundant' in text and 'phase-A nominal control pass rate' in text and 'nominal passers' in text


def test_candidate_reversals_use_minus_the_coordinate_or_the_bank_default():
    vals = [dict(neg_e=12.), dict(neg_e=20.)]
    r = ps.candidate_reversals(vals, (None, 'neg_e'), np.array([0., -85.]))
    assert np.allclose(r, [[0., -12.], [0., -20.]])
