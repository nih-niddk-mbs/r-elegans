import json
import math
from pathlib import Path

import numpy as np
import pytest

from scripts import behavior_scoreboard as sb
from scripts import gait_control as gc
from scripts import gait_ensemble as ge
from scripts import gait_sensitivity as gs
from tests import test_gait_subspace as tg

BASE = dict(members=['pre:AVA'], edges=[[1, 2]], cca1=.02)
E071 = dict(members=[], edges=[], cca1=0.)


def synthetic_trace(duration=50., dt=.01, pre_amp=.02, post_amp=.002, cue_at=22.):
    t = np.arange(0., duration + 1e-9, dt)
    phase = np.linspace(0., 1.5, 11)
    amp = np.where(t < cue_at + 8., pre_amp, post_amp)
    q = amp[:, None] * np.sin(2 * np.pi * 1.8 * t[:, None] - phase[None, :])
    return dict(dense_time_s=t, dense_joints=q, dense_voltage_mV=np.zeros((len(t), 3)))


def gait_ok(window):
    return dict(passed=True, median_hz=1.8)


def test_cue_rows_channels_and_none():
    t, rows = gc.cue_rows(None)
    assert t == [0., gc.DURATION] and rows[0] == rows[1] == list(gc.BACKGROUND)
    t, rows = gc.cue_rows('NaCl', dose=2.)
    assert t == [0., gc.ONSET, gc.OFFSET, gc.DURATION] and rows[1] == [0., 0., 50000. + 20000.] and rows[0] == rows[2] == rows[3] == list(gc.BACKGROUND)
    assert gc.cue_rows('diacetyl')[1][1] == [1., 0., 50000.] and gc.cue_rows('benzaldehyde')[1][1] == [0., 1., 50000.]


def test_window_and_range_helpers():
    trace = synthetic_trace()
    sl = gc.window_trace(trace, 10., 20.)
    assert sl['dense_time_s'].min() >= 10. - 1e-9 and sl['dense_time_s'].max() < 20. and sl['dense_joints'].shape[1] == 11
    assert gc.max_range(sl['dense_joints']) == pytest.approx(.04, rel=.02)
    assert len(gc.regional_ranges(sl['dense_joints'])) == 3 and gc.max_range(np.zeros((0, 11))) == 0.


def test_probe_metrics_suppression_and_rest():
    m = gc.probe_metrics(synthetic_trace(post_amp=.002), gait_ok)
    assert m['suppression_post'] == pytest.approx(.9, abs=.02) and not m['rest_passed'] and m['gait_pre_passed']
    quiet = gc.probe_metrics(synthetic_trace(post_amp=2e-5), gait_ok)
    assert quiet['rest_passed'] and quiet['suppression_post'] > .99 and quiet['post_range_rad'] <= gc.REST_RANGE_RAD
    none = gc.probe_metrics(synthetic_trace(post_amp=.02), gait_ok)
    assert none['suppression_post'] == pytest.approx(0., abs=.02)
    boosted = gc.probe_metrics(synthetic_trace(post_amp=.04), gait_ok)
    assert boosted['suppression_post'] == -1. or boosted['suppression_post'] < 0                # clipped, never above 1
    bad = synthetic_trace()
    bad['dense_joints'][5, 3] = np.nan
    with pytest.raises(ValueError):
        gc.probe_metrics(bad, gait_ok)
    assert gc.probe_metrics(synthetic_trace(), lambda w: dict(passed=False))['gait_pre_passed'] is False


def metrics_record(task_id, s, gait=True, **extra):
    return dict(id=task_id, status='ok', metrics=dict(suppression_post=s, suppression_late=s / 2, gait_pre_passed=gait, post_range_rad=.01, pre_range_rad=.02), **extra)


def test_stage_a_tasks_and_best_probe():
    tasks = gc.stage_a_tasks(BASE, E071)
    ids = [t['id'] for t in tasks]
    assert len(ids) == len(set(ids)) == 2 * (1 + len(gc.CUES) * len(gc.GAINS)) and 'A__base__sham' in ids and 'A__e071__NaCl__g1000' in ids
    records = {'A__base__NaCl__g100': metrics_record('x', .10), 'A__base__diacetyl__g300': metrics_record('x', .25),
               'A__base__benzaldehyde__g1000': metrics_record('x', .60, gait=False), 'A__base__NaCl__g1000': metrics_record('x', .25)}
    best = gc.best_probe(records)
    assert best == dict(channel='diacetyl', gain=300., suppression_post=.25)            # tie with NaCl at g1000 goes to the smaller gain
    assert gc.best_probe({}) is None and gc.best_probe(records, 'e071') is None


def test_pathway_groups_and_stage_b():
    m = tg.masks()
    groups = gs.enumerate_groups(m)
    kept = gc.pathway_groups(groups)
    assert kept and all(g['gtype'] in gc.PATHWAY_GTYPES and g['group'] in gc.PATHWAY_CLASSES for g in kept)
    tasks = gc.stage_b_tasks(BASE, dict(channel='NaCl', gain=100.), groups)
    assert len(tasks) == 4 * len(kept) and len({t['id'] for t in tasks}) == len(tasks)
    assert {round(t['shifts'][0][2], 6) for t in tasks} == {round(x, 6) for m in gc.EDGE_SHIFTS for x in (m, -m)}
    assert {t['id'].rsplit('__', 1)[1] for t in tasks} == {'p2', 'm2', 'p4', 'm4'}
    assert all(t['gain0'] == 100. and t['channel'] == 'NaCl' and t['stage'] == 'B' for t in tasks)


def test_ranked_gains_filters_gait_and_threshold():
    records = {'B__gap__RMD__m': metrics_record('x', .30, gait=False, shifts=[['gap', 'RMD', -gc.EDGE_SHIFT]]),
               'B__chem_out__AVA__p': metrics_record('x', .20, shifts=[['chem_out', 'AVA', gc.EDGE_SHIFT]]),
               'B__chem_in__AVA__p': metrics_record('x', .105, shifts=[['chem_in', 'AVA', gc.EDGE_SHIFT]]),
               'B__gap__AVA__p': metrics_record('x', .10, shifts=[['gap', 'AVA', gc.EDGE_SHIFT]])}
    ranked = gc.ranked_gains(records, .10)
    assert [r[1] for r in ranked] == ['B__chem_out__AVA__p'] and ranked[0][0] == pytest.approx(.10)
    assert gc.ranked_gains(records, .30) == []
    two = dict(records, **{'B__chem_out__AVA__p4': metrics_record('x', .35, shifts=[['chem_out', 'AVA', math.log(4.)]])})
    best = gc.ranked_gains(two, .10)
    assert [r[1] for r in best] == ['B__chem_out__AVA__p4'] and best[0][2][2] == pytest.approx(math.log(4.))      # one shift per group, the best


def test_stage_c_prefixes_and_best_prefix():
    ordered = [['chem_out', 'AVA', .69], ['chem_in', 'RIM', -.69], ['gap', 'AVE', .69], ['chem_in', 'AIB', .69]]
    tasks = gc.stage_c_tasks(BASE, dict(channel='NaCl', gain=300.), ordered, 1, [['gap', 'X', .69]])
    assert [t['id'] for t in tasks] == [f'C__r1__{k:03d}' for k in ge.prefix_sizes(4)]
    assert tasks[-1]['shifts'] == [['gap', 'X', .69], ['chem_out', 'AVA', .69]] and len(tasks[0]['shifts']) == 5
    records = {'C__r1__004': metrics_record('x', .5, gait=False), 'C__r1__003': metrics_record('x', .4), 'C__r1__002': metrics_record('x', .45), 'C__r1__001': metrics_record('x', .2)}
    assert gc.best_prefix(records, 1, ge.prefix_sizes(4)) == (2, .45)
    assert gc.best_prefix({}, 1, [4]) is None


def test_stage_d_configs():
    tasks = gc.stage_d_tasks(BASE, E071, dict(channel='diacetyl', gain=300.), [['chem_out', 'AVA', .69]])
    assert [t['id'] for t in tasks] == [f'D__{l}__{p}' for l in ('best', 'base', 'e071') for p in ('h12-nominal', 'h12-sham')]
    assert tasks[0]['shifts'] == [['chem_out', 'AVA', .69]] and tasks[2]['shifts'] == [] and tasks[4]['spec'] == E071


def real_h12_metrics():
    from r_elegans import behavior_control as bc
    protocol = bc.ControlProtocol()
    t = np.arange(0., protocol.duration + 1e-9, .01)
    phase = np.linspace(0., 1.5, 11)
    amp = np.where((t < 42.) | (t >= 60.), .02, 0.)
    q = amp[:, None] * np.sin(2 * np.pi * 1.8 * t[:, None] - phase[None, :])
    trace = dict(dense_time_s=t, dense_joints=q, dense_position=np.zeros((len(t), 2)), dense_heading=np.zeros(len(t)))
    return bc.metrics(trace, protocol)


def test_real_control_metrics_feed_the_report(tmp_path):
    m = real_h12_metrics()
    assert m['control_passed'] and set(('off', 'on', 'transition_latencies', 'safety_passed', 'initial_movement_passed')) <= set(m)
    run = tmp_path/'run'
    (run/'results').mkdir(parents=True)
    sha = 'abc'
    for label in ('best', 'base', 'e071'):
        for protocol in ('h12-nominal', 'h12-sham'):
            row = gc.task_row(f'D__{label}__{protocol}', 'D', BASE, protocol=protocol, channel='NaCl', gain0=300.)
            sb.write_json(run/'results'/(row['id'] + '.json'), dict(row, status='ok', metrics=m, pre_cue_joints_sha256=sha if label != 'base' or protocol == 'h12-sham' else 'other'))
    board = gc.build_board(run)
    assert board['stage_D']['D__best__h12-nominal']['control_passed'] is True and board['stage_D']['D__best__h12-nominal']['pre_cue_identical_to_no_cue'] is True
    assert board['stage_D']['D__base__h12-nominal']['pre_cue_identical_to_no_cue'] is False


def test_pipeline_end_to_end_with_a_fake_evaluator(tmp_path, monkeypatch):
    m = tg.masks()
    groups = gs.enumerate_groups(m)
    kept = gc.pathway_groups(groups)
    assert any(g['gtype'] == 'chem_out' and g['group'] == 'AVA' for g in kept) and any(g['gtype'] == 'gap' and g['group'] == 'RMD' for g in kept)
    run = tmp_path/'run'
    (run/'results').mkdir(parents=True)
    h12 = real_h12_metrics()

    def fake(row):
        shifts = {(g, grp, round(d, 3)) for g, grp, d in row['shifts']}
        s, gait = 0., True
        if row['protocol'] == 'probe' and row['channel']:
            s = {'diacetyl': .0003, 'benzaldehyde': .0001, 'NaCl': .0002}[row['channel']] * row['gain0']
        if ('chem_out', 'AVA', round(gc.EDGE_SHIFT, 3)) in shifts:
            s += .2
        if ('chem_in', 'AIB', round(-gc.EDGE_SHIFT, 3)) in shifts or ('chem_in', 'AIB', round(gc.EDGE_SHIFT, 3)) in shifts:
            s += .05
        if ('gap', 'RMD', round(-gc.EDGE_SHIFT, 3)) in shifts:
            s += .3
            gait = False
        return min(s, .95), gait

    def fake_batch(run_dir, tasks, cpu, allowance_end, retry_errors, started):
        for t in tasks:
            path = Path(run_dir)/'results'/f"{t['id']}.json"
            if path.exists():
                continue
            if t['protocol'] == 'probe':
                s, gait = fake(t)
                sb.write_json(path, dict(t, status='ok', metrics=dict(suppression_post=s, suppression_late=s, gait_pre_passed=gait, post_range_rad=.01, pre_range_rad=.02, rest_passed=False)))
            else:
                sb.write_json(path, dict(t, status='ok', metrics=h12, pre_cue_joints_sha256='x'))
        return dict(finished=len(tasks), errors=0, abort_reason=None)
    monkeypatch.setattr(gc, 'batch', fake_batch)
    decisions = gc.run_stages(run, BASE, E071, groups, ['cpu'], float('inf'), 0., False)
    assert decisions['errors'] == []
    assert decisions['stages']['A']['probe']['channel'] == 'diacetyl' and decisions['stages']['A']['probe']['gain'] == 1000.
    chosen = {(g, grp) for g, grp, _ in decisions['best']['shifts']}
    assert ('chem_out', 'AVA') in chosen and ('gap', 'RMD') not in chosen                     # the gait-breaking group is never accepted
    assert decisions['best']['suppression_post'] > .3 - 1e-9
    board = gc.report(run)
    text = (run/'control.md').read_text()
    assert '## A.' in text and '## B.' in text and '## C.' in text and '## D.' in text and board['stage_B']['groups_run'] == 4 * len(kept)
    assert sum(k.startswith('D__') for k in board['stage_D']) == 6 and board['errors'] == []
