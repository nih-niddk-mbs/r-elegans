import json
import math

import numpy as np
import pytest

from scripts import gait_access as ga
from scripts import gait_route as gr

IDS = ['AWAL', 'AWAR', 'ASEL', 'AIYL', 'AIAL', 'RIAL', 'RMDR', 'RIS', 'RIVR', 'AWCL', 'X1']


def masks_with(chem_edges, gaps=()):
    n = len(IDS)
    chem = np.zeros((n, n), bool)
    for pre, post in chem_edges:
        chem[IDS.index(post), IDS.index(pre)] = True
    gap = np.zeros((n, n), bool)
    for a, b in gaps:
        gap[IDS.index(a), IDS.index(b)] = gap[IDS.index(b), IDS.index(a)] = True
    channels = np.ones((n, 3), bool)
    return dict(ids=IDS, chemical=chem, gap=gap, channels=channels)


EDGES = [('AWAL', 'AIYL'), ('AWAR', 'AIYL'), ('AIYL', 'RMDR'), ('AWAL', 'AIAL'), ('AIAL', 'RIAL'), ('RIAL', 'RMDR'), ('AIYL', 'RIAL'),
         ('ASEL', 'AIAL'), ('AIAL', 'RIS'), ('AWCL', 'X1'), ('X1', 'RIVR')]


def test_path_edges_only_shortest_paths_and_hops():
    m = masks_with(EDGES)
    path = gr.path_edges(m, 'AWA', 'RMDR')
    assert path['hops'] == 2
    pairs = {(IDS[post], IDS[pre]) for post, pre in path['edges']}
    assert pairs == {('AIYL', 'AWAL'), ('AIYL', 'AWAR'), ('RMDR', 'AIYL')}                  # the 3-hop route through AIAL/RIAL is not shortest
    assert gr.path_edges(m, 'ASE', 'RIS')['hops'] == 2
    assert gr.path_edges(m, 'AWA', 'RIVR') is None                                          # only reachable from AWC
    assert gr.path_edges(m, 'AWC', 'RIVR')['hops'] == 2
    assert gr.path_edges(m, 'AWA', 'AWAL') is None                                          # a source is not its own target


def test_path_edges_respects_hop_limit():
    chain = [('AWAL', 'AIYL'), ('AIYL', 'AIAL'), ('AIAL', 'RIAL'), ('RIAL', 'RIS'), ('RIS', 'RMDR')]
    assert gr.path_edges(masks_with(chain), 'AWA', 'RMDR', max_hops=4) is None
    assert gr.path_edges(masks_with(chain), 'AWA', 'RMDR', max_hops=5)['hops'] == 5


def test_edge_offsets_layout_matches_coordinate_order():
    m = masks_with(EDGES, gaps=[('RIS', 'RMDR')])
    post, pre = IDS.index('RMDR'), IDS.index('AIYL')
    off = gr.edge_offsets(m, [(post, pre)], .7)
    n_channels = int(m['channels'].sum())
    n_chem = int(m['chemical'].sum())
    n_gap = int(np.triu(m['gap'], 1).sum())
    assert off.size == n_channels + n_chem + n_gap and np.count_nonzero(off) == 1
    ei = np.nonzero(m['chemical'])
    k = [i for i, (p, q) in enumerate(zip(*ei)) if (p, q) == (post, pre)][0]
    assert off[n_channels + k] == .7 and not off[:n_channels].any() and not off[n_channels + n_chem:].any()
    with pytest.raises(KeyError):
        gr.edge_offsets(m, [(0, 0)], 1.)


def test_combo_tasks_structure_and_ids():
    tasks = gr.combo_tasks(IDS)
    assert len(tasks) == 1 + len(gr.STOPS) * (1 + len(gr.STARTS))
    assert len({t['id'] for t in tasks}) == len(tasks) and tasks[0]['pulses'] == [] and tasks[0]['gated'] == ['restart', 'late'] and tasks[0]['save']
    noy = [t for t in tasks if t['id'].endswith('__noY')]
    assert len(noy) == len(gr.STOPS) and all(len(t['pulses']) == 1 for t in noy)
    t = next(t for t in tasks if t['id'] == 'V__stop1nS2s__RMDR_inhibit0.01nS2s')
    stop, start = t['pulses']
    assert (stop['name'], stop['polarity'], stop['offset_s'] - stop['onset_s']) == ('RMDR', 'excite', 2.) and (start['polarity'], start['strength_nS'], start['onset_s'], start['offset_s']) == ('inhibit', .01, 30., 32.)
    assert t['windows']['late'] == [44., 54.] and t['duration'] == 54.


def combo_rec(task_id, pulses, rest, restart, late, gait_late, gait_restart=False, hz=1.9, pre=.0409):
    return dict(id=task_id, status='ok', pulses=pulses, metrics=dict(finite=True, ranges_rad=dict(pre=pre, rest=rest, restart=restart, late=late),
                                                                     gait_late=dict(passed=gait_late, median_hz=hz), gait_restart=dict(passed=gait_restart)))


def test_combo_table_logic_and_sham_gate():
    stop = ga.pulse(6, 'RMDR', 'excite', 1., 10., 18.)
    ris = ga.pulse(7, 'RIS', 'excite', .3, 30., 36.)
    recs = {'V__sham': combo_rec('V__sham', [], .0409, .0409, .0409, True, True),
            'V__stop1nS8s__noY': combo_rec('V__stop1nS8s__noY', [stop], 5e-5, 1e-6, 1e-7, False),
            'V__stop1nS8s__RIS': combo_rec('V__stop1nS8s__RIS', [stop, ris], 5e-5, .04, .0409, True),
            'V__stop1nS8s__SLOW': combo_rec('V__stop1nS8s__SLOW', [stop, ris], 5e-5, .04, .01, True),             # gate passes but amplitude only 25%
            'V__stop1nS8s__RUN': combo_rec('V__stop1nS8s__RUN', [stop, ris], 3e-3, .04, .0409, True)}              # never came to rest
    rows, sham = gr.combo_table(recs)
    by = {r['id']: r for r in rows}
    assert sham['restart'] and sham['late']
    assert by['V__stop1nS8s__RIS']['controllable'] and by['V__stop1nS8s__RIS']['restarted'] and by['V__stop1nS8s__RIS']['stop_holds']
    assert not by['V__stop1nS8s__SLOW']['restarted'] and not by['V__stop1nS8s__RUN']['controllable'] and not by['V__stop1nS8s__noY']['controllable']
    assert by['V__stop1nS8s__RIS']['start'] == 'RIS excite 0.3 nS 6 s'


def test_combo_table_stop_must_hold_without_restart():
    stop = ga.pulse(6, 'RMDR', 'excite', .03, 10., 12.)
    ris = ga.pulse(7, 'RIS', 'excite', .3, 30., 32.)
    recs = {'V__stop0.03nS2s__noY': combo_rec('V__stop0.03nS2s__noY', [stop], 5e-5, .03, .0409, True),         # drifted back on its own
            'V__stop0.03nS2s__RIS': combo_rec('V__stop0.03nS2s__RIS', [stop, ris], 5e-5, .04, .0409, True)}
    rows, _ = gr.combo_table(recs)
    assert not any(r['controllable'] for r in rows) and gr.combo_table({})[1] is None


def test_route_tasks_references_and_scaling():
    m = masks_with(EDGES)
    tasks, paths = gr.route_tasks(m)
    ids = [t['id'] for t in tasks]
    assert len(ids) == len(set(ids))
    refs = [t for t in tasks if not t['edges']]
    assert len(refs) == len(gr.CUE_SOURCES) * len(gr.ROUTE_GAINS) and all(t['target'] is None and t['log_scale'] == 0. for t in refs)
    scaled = [t for t in tasks if t['edges']]
    assert paths['diacetyl>RMDR'] == dict(hops=2, edges=3) and paths['diacetyl>RIVR'] is None
    assert {round(math.exp(t['log_scale'])) for t in scaled} == {4, 16, 64} and {t['gain0'] for t in scaled} == set(gr.ROUTE_GAINS)
    assert all(t['duration'] == 50. for t in tasks)


def test_transient_suppression_sees_a_short_dip_that_the_late_window_misses():
    t = np.arange(0., 50.001, .01)
    amp = np.where((t >= 24) & (t < 27.5), .0005, .04)                      # a 3.5 s dip after the cue, back to full by 30 s
    q = amp[:, None] * np.sin(2 * np.pi * 1.8 * t[:, None] - np.linspace(0, 1, 11)[None, :])
    trace = dict(dense_time_s=t, dense_joints=q)
    assert gr.transient_suppression(trace, .08) > .9
    flat = dict(dense_time_s=t, dense_joints=np.where(True, .04, 0) * np.sin(2 * np.pi * 1.8 * t[:, None] - np.linspace(0, 1, 11)[None, :]))
    assert abs(gr.transient_suppression(flat, .08)) < .02


def test_board_roundtrip(tmp_path):
    (tmp_path/'results').mkdir()
    stop = ga.pulse(6, 'RMDR', 'excite', 1., 10., 18.)
    route = dict(id='T__NaCl__ref__g100', status='ok', channel='NaCl', gain0=100., target=None, edges=[], log_scale=0.,
                 metrics=dict(suppression_post=.0, suppression_late=.0, suppression_transient=.1, gait_pre_passed=True, pre_range_rad=.04))
    for r in (combo_rec('V__sham', [], .04, .04, .04, True, True), combo_rec('V__stop1nS8s__noY', [stop], 5e-5, 1e-6, 1e-7, False), route):
        (tmp_path/'results'/f"{r['id']}.json").write_text(json.dumps(r))
    board = gr.build_board(tmp_path)
    assert len(board['combos']) == 1 and board['route'][0]['scale'] == 1 and board['sham_gate']['late']
    assert 'NaCl g100' in gr.board_markdown(board)
