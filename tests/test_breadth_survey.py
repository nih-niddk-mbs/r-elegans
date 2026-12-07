import numpy as np
import pytest

from r_elegans import behavior_control as bc
from scripts import breadth_survey as bs


def test_sample_tasks_start_with_the_parent_and_follow_the_e134_seed_convention():
    grid = ((.02, .05), (.05, 0.))
    tasks = bs.sample_tasks(3, grid)
    assert tasks[0]['id'] == 'parent' and tasks[0]['seed'] is None and len(tasks) == 1 + 3*2
    assert tasks[1]['id'] == 'sample__0__0000' and tasks[1]['seed'] == 0 and tasks[2]['id'] == 'sample__1__0000' and tasks[2]['seed'] == 100000
    assert tasks[-1]['id'] == 'sample__1__0002' and tasks[-1]['seed'] == 100002 and tasks[-1]['sigma_dens'] == 0.


def test_gain_tasks_cover_the_grid_once_and_the_gain_vector_scales_only_the_synapse_segments(capsys):
    tasks = bs.gain_tasks([1., 4.], [1., 2.])
    assert [t['id'] for t in tasks] == ['parent', 'gain__c1__g2', 'gain__c4__g1', 'gain__c4__g2']
    masks = dict(channels=np.array([[True, False], [True, True]]), chemical=np.array([[0, 1], [1, 0]], bool), gap=np.array([[0, 1], [1, 0]], bool))
    v = bs.gain_vector(masks, 4., 2.)
    assert v.shape == (3 + 2 + 1,) and np.allclose(v[:3], 0.) and np.allclose(v[3:5], np.log(4.)) and v[5] == pytest.approx(np.log(2.))
    assert bs.task_vector(dict(masks=masks), tasks[0]).size == 0
    row = dict(chem_scale=4., gap_scale=2., gait=True, frequency_hz=[1.9, None, 1.8], gap_s=.5, n_v1=7, n_v5=3, n_v20=1, n_i001=1, n_i005=1, pr_v=4.7, pr_i=1.1, top_indicator=[['RMDR', .07]])
    bs.print_gain_table([row])
    assert '    4 x 2' in capsys.readouterr().out


def test_participation_ratio_counts_equal_cells_and_one_dominant_cell():
    assert bs.participation_ratio([1., 1., 1., 1.]) == pytest.approx(4.) and bs.participation_ratio([10., 0., 0., 0.]) == pytest.approx(1.)
    assert 1. < bs.participation_ratio([10., 1., 1., 1.]) < 2.


def test_breadth_metrics_count_cells_above_thresholds_and_list_the_top_indicator_cells():
    v = np.array([0., 2., 6., 30.])
    i = np.array([.0, .02, .3, .06])
    m = bs.breadth_metrics(v, i, ['A', 'B', 'C', 'D'], top=2)
    assert (m['n_v1'], m['n_v5'], m['n_v20']) == (3, 2, 1) and (m['n_i001'], m['n_i005']) == (3, 2) and [c for c, _ in m['top_indicator']] == ['C', 'D']


def test_gait_window_protocol_runs_the_metrics_on_a_synthetic_gait():
    p = bs.GaitWindow()
    assert p.duration == 40. and p.events() == [] and p.sham and p.windows() == ([(30., 40.)], [(30., 39.)])
    t = (np.arange(int(40/.002)) + 1)*.002
    q = .04*np.sin(2*np.pi*1.8*t[:, None] - np.arange(11)[None, :]*.5)
    m = bc.metrics(dict(dense_time_s=t, dense_joints=q, dense_position=np.zeros((len(t), 2)), dense_heading=np.zeros(len(t))), p)
    assert m['on'][0]['passed'] and 1.6 < max(f for f in m['on'][0]['frequency_hz'] if f) < 2.
    bc.bath_schedule(p)


def test_summarize_reports_spreads_over_gait_passers_and_the_broadest_samples():
    def row(i, gait, n5, pair=0):
        return dict(id=i, pair=pair, seed=1, sigma_edges=.02, sigma_dens=.05, gait=gait, n_v5=n5, n_v20=2, n_i001=3, pr_v=4., pr_i=2., frequency_hz=[1.9, 1.9, 1.9], gap_s=.5, top_indicator=[['RMDR', .2]])
    rows = [dict(row('parent', True, 20), pair=None), row('a', True, 25), row('b', True, 40), row('c', False, 90)]
    s = bs.summarize(rows)
    assert s['n'] == 4 and s['n_gait'] == 3 and s['n_v5'][0] == 25 and s['n_v5'][4] == 40
    assert [r['id'] for r in s['broadest']] == ['b', 'a'] and s['per_pair'][0]['gait'] == 2 and s['per_pair'][0]['n'] == 3
