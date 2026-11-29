import json

import numpy as np
import pytest

from scripts import behavior_scoreboard as sb
from scripts import gait_sensitivity as gs

IDS = ['AVAL', 'AVAR', 'DA01', 'DA02', 'RMDDL', 'I1L', 'I1R', 'X1']


def masks(seed=0, n=len(IDS)):
    rng = np.random.default_rng(seed)
    channels = rng.random((n, 17)) < .6
    channels[:, gs.CHANNEL_NAMES.index('LEAK')] = False
    chemical = rng.random((n, n)) < .4
    np.fill_diagonal(chemical, False)
    gap = np.triu(rng.random((n, n)) < .25, 1)
    gap = gap | gap.T
    return dict(ids=list(IDS), channels=channels, chemical=chemical, gap=gap)


def test_neuron_class_heuristic():
    assert [gs.neuron_class(n) for n in ('DA01', 'VB11', 'AS03', 'VC06', 'AVAL', 'AVAR', 'RMDDL', 'I1L', 'I3', 'CANR', 'M4')] == \
        ['DA', 'VB', 'AS', 'VC', 'AVA', 'AVA', 'RMDD', 'I1', 'I3', 'CAN', 'M4']


def test_group_offsets_match_apply_joint_offsets_layout():
    m = masks()
    a, b, c = (int(m['channels'].sum()), int(m['chemical'].sum()), int(np.triu(m['gap'], 1).sum()))
    ci, ei, gi = np.nonzero(m['channels']), np.nonzero(m['chemical']), np.nonzero(np.triu(m['gap'], 1))
    # outgoing chemical edges of class AVA: presynaptic (column) in {AVAL, AVAR}
    offsets = gs.group_offsets(m, 'chem_out', 'AVA', .05)
    assert offsets.shape == (a + b + c,) and not offsets[:a].any() and not offsets[a + b:].any()
    expected = np.array([.05 if m['ids'][pre] in ('AVAL', 'AVAR') else 0. for post, pre in zip(*ei)])
    assert np.array_equal(offsets[a:a + b], expected)
    incoming = gs.group_offsets(m, 'chem_in', 'AVA', .05)
    assert np.array_equal(incoming[a:a + b], np.array([.05 if m['ids'][post] in ('AVAL', 'AVAR') else 0. for post, pre in zip(*ei)]))
    gap = gs.group_offsets(m, 'gap', 'DA', -.05)
    assert np.array_equal(gap[a + b:], np.array([-.05 if (m['ids'][i] in ('DA01', 'DA02') or m['ids'][j] in ('DA01', 'DA02')) else 0.
                                                 for i, j in zip(*gi)]))
    density = gs.group_offsets(m, 'cell_density', 'RMDD', .05)
    assert np.array_equal(density[:a], np.array([.05 if m['ids'][row] == 'RMDDL' else 0. for row, col in zip(*ci)]))
    channel = gs.group_offsets(m, 'channel', 'CCA1', .05)
    assert np.array_equal(channel[:a], np.array([.05 if col == gs.CHANNEL_NAMES.index('CCA1') else 0. for row, col in zip(*ci)]))


def test_enumerate_groups_counts_and_exclusions():
    m = masks(1)
    groups = gs.enumerate_groups(m)
    assert all(g['coordinates'] > 0 for g in groups)
    assert 'LEAK' not in [g['group'] for g in groups if g['gtype'] == 'channel']
    for g in groups:
        offsets = gs.group_offsets(m, g['gtype'], g['group'], .05)
        assert int(np.count_nonzero(offsets)) == g['coordinates']
    assert {g['gtype'] for g in groups} == set(gs.GTYPES)
    assert [g['group'] for g in groups if g['gtype'] == 'cell_density'] == sorted(set(gs.class_members(IDS)))


def test_make_tasks_order_and_uniqueness():
    groups = gs.enumerate_groups(masks(2))
    tasks = gs.make_tasks(groups)
    ids = [t['id'] for t in tasks]
    assert tasks[0]['id'] == 'baseline' and len(ids) == len(set(ids)) == 1 + 2 * len(groups)
    signs = [t['sign'] for t in tasks[1:]]
    assert signs == [1] * len(groups) + [-1] * len(groups)            # one full sign completes before the other starts
    assert [t['gtype'] for t in tasks[1:1 + len(groups)]] == [g['gtype'] for g in groups]


def test_network_masks_read_the_saved_network(tmp_path):
    m = masks(3)
    path = tmp_path/'net.npz'
    conductances = np.where(m['channels'], 1., 0.)
    conductances[:, gs.CHANNEL_NAMES.index('LEAK')] = 1.            # leak is positive in the file but never a coordinate
    np.savez(path, neuron_ids=np.array(IDS), cells_conductances_nS=conductances, fixed_chemical_mask=m['chemical'].astype(float),
             fixed_gap_mask=m['gap'].astype(float))
    read = gs.network_masks(path)
    assert np.array_equal(read['channels'], m['channels']) and np.array_equal(read['chemical'], m['chemical']) and np.array_equal(read['gap'], m['gap'])


def body(f):
    return [[dict(joints=[0], frequencies_hz=[f], median_hz=f) for _ in range(3)] for _ in range(2)]


def record(task_id, kind='sensitivity', gtype='channel', group='CCA1', sign=1, f=1.87, cycles=(.0032, .039, .013), coordinates=10, guard=True):
    ok = guard and all(c >= .003 for c in cycles)
    amp = dict(window_cycle_excursions_rad=[list(cycles)] * 2, minimum_cycle_excursions_rad=list(cycles), neural_guard=guard, safety_passed=True,
               target_passed=ok, reference_motor_profiles=[dict(amplitude_mV=5., frequency_hz=f, peaks=9, troughs=9)] * 2)
    return dict(id=task_id, kind=kind, gtype=gtype, group=group, sign=sign, coordinates=coordinates, status='ok', amplitude=amp,
                body_frequency=body(f) if f else [[dict(joints=[], frequencies_hz=[], median_hz=None) for _ in range(3)] for _ in range(2)])


def test_run_metrics_lost_and_ratios():
    base = gs.run_metrics(record('baseline', kind='baseline'))
    lost = gs.run_metrics(record('x', f=None, cycles=(0., 0., 0.), guard=False), base)
    assert lost['lost'] and lost['score'] == 100. and lost['median_hz'] is None
    shifted = gs.run_metrics(record('y', f=1.87 * np.exp(.1), cycles=(.0032, .039, .013)), base)
    assert not shifted['lost'] and shifted['score'] == pytest.approx(.1) and shifted['log_cycle_ratios'] == pytest.approx([0, 0, 0])
    small = gs.run_metrics(record('z', f=1.87, cycles=(.0032 * np.exp(-.3), .039, .013)), base)
    assert small['score'] == pytest.approx(.3) and not small['gate_passed']


def test_sensitivity_board_ranks_stiff_groups_first(tmp_path):
    run = tmp_path/'run'
    (run/'results').mkdir(parents=True)
    rows = [record('baseline', kind='baseline', gtype=None, group=None, sign=0),
            record('channel__CCA1__p', group='CCA1', sign=1, f=None, cycles=(0., 0., 0.), guard=False),
            record('channel__CCA1__m', group='CCA1', sign=-1, f=1.9),
            record('channel__KQT3__p', group='KQT3', sign=1, f=1.8706), record('channel__KQT3__m', group='KQT3', sign=-1, f=1.8694),
            record('gap__AVA__p', gtype='gap', group='AVA', sign=1, f=1.6, coordinates=40)]
    for r in rows:
        sb.write_json(run/'results'/(r['id'] + '.json'), r)
    sb.write_json(run/'results'/'broken.json', dict(id='broken', status='error', error='boom'))
    board = gs.report(run)
    ranked = [(r['gtype'], r['group']) for r in board['ranked']]
    assert ranked[0] == ('channel', 'CCA1') and ranked[-1] == ('channel', 'KQT3')
    assert board['by_type']['channel']['lost_any'] == 1 and board['by_type']['channel']['sloppy_below_2pct'] == 1
    assert board['completed_groups'] == 3 and board['task_errors'][0]['error'] == 'boom'
    text = (run/'sensitivity.md').read_text()
    assert 'LOST' in text and '| 1 | channel | CCA1 |' in text
    assert gs.sensitivity_board(tmp_path/'run')['experiment'] == 'E132a'


def test_missing_baseline_is_reported(tmp_path):
    (tmp_path/'results').mkdir()
    assert gs.sensitivity_board(tmp_path)['error'] == 'no baseline record'
