import json

import numpy as np
import pytest

from scripts import gait_access as ga
from scripts import gait_ensemble as ge

IDS = ['AVAL', 'AVAR', 'RIBL', 'RIBR', 'AWAL', 'ASEL', 'AIYL', 'SMDDL', 'RMDL', 'DD01']


def rec(task_id, ranges, pulses=(), **extra):
    return dict(id=task_id, status='ok', pulses=list(pulses), metrics=dict(finite=True, ranges_rad=ranges, **extra))


def screen_records(effects):
    """effects: {(polarity, name): during_range}; sham during .04."""
    records = {'S__sham': rec('S__sham', dict(pre=.04, during=.04, recov=.04))}
    for (polarity, name), during in effects.items():
        records[f'S__{polarity}__{name}'] = rec(f'S__{polarity}__{name}', dict(pre=.04, during=during, recov=.04), [ga.pulse(IDS.index(name), name, polarity, .1, 10., 16.)])
    return records


def test_screen_tasks_cover_every_neuron_and_polarity():
    tasks = ga.screen_tasks(IDS)
    assert len(tasks) == 1 + 2 * len(IDS) and tasks[0]['pulses'] == []
    t = next(t for t in tasks if t['id'] == 'S__inhibit__RIBL')
    assert t['pulses'][0]['reversal_mV'] == -80. and t['pulses'][0]['strength_nS'] == .1 and t['pulses'][0]['neuron'] == 2
    assert next(t for t in tasks if t['id'] == 'S__excite__AVAL')['pulses'][0]['reversal_mV'] == 0.


def test_suppression_clipped_and_rows():
    assert ga.suppression(0., .04) == 1. and ga.suppression(.08, .04) == -1. and ga.suppression(.02, .04) == pytest.approx(.5)
    rows = ga.screen_rows(screen_records({('inhibit', 'RIBL'): .001, ('excite', 'AVAL'): .05}), IDS)
    by = {(r['polarity'], r['name']): r for r in rows}
    assert by[('inhibit', 'RIBL')]['S'] == pytest.approx(.975) and by[('excite', 'AVAL')]['S'] < 0
    assert ga.screen_rows({}, IDS) == []


def test_select_refine_caps_threshold_and_order():
    effects = {('inhibit', n): .04 * (1 - s) for n, s in zip(IDS, np.linspace(.05, .99, len(IDS)))}
    effects[('excite', 'AVAL')] = .02
    rows = ga.screen_rows(screen_records(effects), IDS)
    chosen = ga.select_refine(rows)
    inhibit = [r for r in chosen if r['polarity'] == 'inhibit']
    assert inhibit[0]['S'] >= inhibit[-1]['S'] and all(r['S'] >= ga.MIN_SCREEN_S for r in chosen)
    assert len(inhibit) == len([r for r in rows if r['polarity'] == 'inhibit' and r['S'] >= ga.MIN_SCREEN_S])
    assert [r['name'] for r in chosen if r['polarity'] == 'excite'] == ['AVAL']
    tasks = ga.refine_tasks(chosen)
    assert tasks[0]['id'] == 'R__sham' and len(tasks) == 1 + len(chosen) * len(ga.REFINE['strengths'])


def refine_record(name, during, recov, gait_pass, strength=.1, polarity='inhibit'):
    return rec(f'R__{polarity}__{name}__s{strength:g}', dict(pre=.04, during=during, recov=recov),
               [ga.pulse(IDS.index(name), name, polarity, strength, 10., 18.)], gait_recov=dict(passed=gait_pass))


def test_classify_states():
    sham = dict(pre=.04, during=.04, recov=.04)
    cases = {'none': (.039, .04, True), 'partial': (.02, .04, True), 'reversible': (.0005, .04, True), 'latched': (.0004, 5e-5, False), 'altered': (.0004, .02, False)}
    for state, (during, recov, gait) in cases.items():
        assert ga.classify_refine(refine_record('RIBL', during, recov, gait), sham)['state'] == state
    bad = refine_record('RIBL', .0, .0, False)
    bad['metrics']['finite'] = False
    assert ga.classify_refine(bad, sham)['state'] == 'nonfinite'


def test_latch_sites_distinct_best_first():
    records = {'R__sham': rec('R__sham', dict(pre=.04, during=.04, recov=.04))}
    for r in (refine_record('RIBL', 1e-5, 1e-5, False, .3), refine_record('RIBL', 1e-5, 1e-5, False, .1), refine_record('RIBR', 2e-3, 1e-5, False, .1),
              refine_record('AVAL', 1e-5, 1e-5, False, 1.), refine_record('SMDDL', 1e-5, .04, True, .1)):
        records[r['id']] = r
    table = ga.refine_table(records)
    sites = ga.latch_sites(table)
    assert [s['name'] for s in sites] == ['RIBL', 'AVAL'] and sites[0]['strength_nS'] == .1                 # weakest drive among equal S; cap of two
    assert ga.refine_table({}) == []


def test_restart_tasks_and_table():
    sites = [dict(name='RIBL', polarity='inhibit', strength_nS=.1)]
    tasks = ga.restart_tasks(sites, IDS)
    assert tasks[0]['id'].endswith('__noY') and len(tasks[0]['pulses']) == 1
    assert all(len(t['pulses']) == 2 and t['pulses'][1]['polarity'] == 'excite' and t['pulses'][1]['onset_s'] == ga.RESTART['y_onset'] for t in tasks[1:])
    assert len(tasks) == 1 + len(ga.start_candidates(IDS)) and 'DD01' not in [t['pulses'][1]['name'] for t in tasks[1:]]
    stop = ga.pulse(2, 'RIBL', 'inhibit', .1, 10., 18.)
    records = {'L__a__noY': rec('L__a__noY', dict(pre=.04, rest=2e-5, restart=2e-5), [stop], gait_restart=dict(passed=False)),
               'L__a__AVAL': rec('L__a__AVAL', dict(pre=.04, rest=2e-5, restart=.04), [stop, ga.pulse(0, 'AVAL', 'excite', .3, 28., 34.)], gait_restart=dict(passed=True)),
               'L__a__AVAR': rec('L__a__AVAR', dict(pre=.04, rest=3e-3, restart=.04), [stop, ga.pulse(1, 'AVAR', 'excite', .3, 28., 34.)], gait_restart=dict(passed=True))}
    table = {r['id']: r for r in ga.restart_table(records)}
    assert table['L__a__AVAL']['controllable'] and not table['L__a__noY']['controllable'] and not table['L__a__AVAR']['controllable'] and table['L__a__noY']['rest']


def test_hop_distances_chemical_directed_gap_undirected():
    n = len(IDS)
    chem = np.zeros((n, n), bool)
    gap = np.zeros((n, n), bool)
    chem[IDS.index('AIYL'), IDS.index('AWAL')] = True             # AWAL -> AIYL
    chem[IDS.index('SMDDL'), IDS.index('AIYL')] = True            # AIYL -> SMDDL
    gap[IDS.index('SMDDL'), IDS.index('RMDL')] = gap[IDS.index('RMDL'), IDS.index('SMDDL')] = True
    chem[IDS.index('ASEL'), IDS.index('AVAL')] = True             # AVAL -> ASEL only, so AVAL unreachable
    hops = ga.hop_distances(dict(ids=IDS, chemical=chem, gap=gap))
    assert hops['AWAL'] == 0 and hops['ASEL'] == 0 and hops['AIYL'] == 1 and hops['SMDDL'] == 2 and hops['RMDL'] == 3 and 'AVAL' not in hops


def test_trace_metrics_windows_and_finite():
    t = np.arange(0., 24.001, .01)
    q = np.where(t[:, None] < 12., .02, .0005) * np.sin(2 * np.pi * 1.8 * t[:, None] - np.linspace(0, 1, 11)[None, :])
    trace = dict(dense_time_s=t, dense_joints=q)
    m = ga.trace_metrics(trace, ga.SCREEN['windows'], 24., lambda w: dict(passed=True), ('recov',))
    assert m['finite'] and m['ranges_rad']['pre'] > 10 * m['ranges_rad']['during'] and m['gait_recov']['passed']
    q2 = q.copy()
    q2[3, 3] = np.nan
    assert ga.trace_metrics(dict(dense_time_s=t, dense_joints=q2), ga.SCREEN['windows'], 24.)['finite'] is False
    with pytest.raises(ValueError):
        ga.trace_metrics(dict(dense_time_s=t[:100], dense_joints=q[:100]), ga.SCREEN['windows'], 24.)


def test_board_and_report_from_results(tmp_path):
    (tmp_path/'results').mkdir()
    records = screen_records({('inhibit', 'RIBL'): .0005, ('excite', 'AVAL'): .05})
    for r in records.values():
        (tmp_path/'results'/f"{r['id']}.json").write_text(json.dumps(r))
    board = ga.build_board(tmp_path)
    assert board['screen']['screened'] == 2 and board['screen']['pre_identical_to_sham'] is True
    assert board['screen']['inhibit']['top'][0]['name'] == 'RIBL' and board['screen']['inhibit']['count_S_ge_0_9'] == 1 and board['screen']['excite']['count_negative'] == 1
    assert 'RIBL' in ga.board_markdown(board)


def test_make_probe_pulse_envelope_and_timing():
    jnp = pytest.importorskip('jax.numpy')
    probe = ga.make_probe(len(IDS), [ga.pulse(2, 'RIBL', 'inhibit', .1, 10., 18.), ga.pulse(0, 'AVAL', 'excite', .3, 28., 34.)])
    off, on, second = probe(5.), probe(12.), probe(30.)
    assert float(jnp.sum(off.conductance_nS)) == 0. and float(on.conductance_nS[2]) == pytest.approx(.1) and float(on.weighted_reversal_pA[2]) == pytest.approx(-8.)
    assert float(second.conductance_nS[0]) == pytest.approx(.3) and float(second.weighted_reversal_pA[0]) == 0. and float(second.conductance_nS[2]) == 0.
    assert ga.make_probe(len(IDS), []) is None
    with pytest.raises(ValueError):
        ga.make_probe(len(IDS), [ga.pulse(2, 'RIBL', 'inhibit', 5., 10., 18.)])
