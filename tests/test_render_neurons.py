import sys

import numpy as np
import pytest

from scripts import render_neurons as rn
from scripts import render_traces as rt


def test_cord_layout_orders_by_neuron_number_within_classes_and_ignores_other_cells():
    ids = ['AWAL', 'DB03', 'DB01', 'DB02', 'VB01', 'RMDR', 'DD01']
    out = rn.cord_layout(ids)
    db = sorted([(x, i) for i, k, x in out if k == rn.VC_CLASSES.index('DB')])
    assert [ids[i] for _, i in db] == ['DB01', 'DB02', 'DB03'] and [x for x, _ in db] == [0., .5, 1.]
    assert {i for i, _, _ in out} == {1, 2, 3, 4, 6}


def test_place_returns_only_neurons_with_a_head_position():
    atlas = dict(names=['RMDR', 'AWAL'], xyz=np.array([[.1, .2, .3], [.4, .5, .6]]))
    idx, xyz = rn.place(['AWAL', 'DB01', 'RMDR'], atlas)
    assert idx == [0, 2] and np.allclose(xyz, [[.4, .5, .6], [.1, .2, .3]])


def test_activity_is_scaled_to_the_unit_interval_and_release_is_a_sigmoid_of_voltage():
    tr = rt.demo_trace()
    for signal in ('calcium', 'voltage'):
        a = rn.activity(tr, signal)
        assert a.shape == tr['voltage'].shape and a.min() >= 0. and a.max() <= 1.
    r = rn.release(dict(voltage=np.array([[-80., -40., 0.]]), release_threshold=np.full(3, -40.), release_slope=np.full(3, 5.)))
    assert r[0, 0] < .01 and r[0, 1] == pytest.approx(.5) and r[0, 2] > .99


def test_cell_scale_brightens_small_signals_but_keeps_cells_below_the_floor_dim():
    t = np.linspace(0, 1, 100)
    ind = np.stack((.2*np.sin(6*t)**2, .02*np.sin(6*t)**2, 2e-4*np.sin(6*t)**2), axis=1)
    tr = dict(indicator=ind)
    common, cell = rn.activity(tr, 'calcium', gamma=1.), rn.activity(tr, 'calcium', gamma=1., scale='cell')
    assert common[:, 1].max() < .15 and cell[:, 1].max() > .95
    assert cell[:, 2].max() < .3 and common[:, 0].max() > .95


def test_carpet_order_is_a_permutation_with_constant_rows_last():
    rng = np.random.default_rng(0)
    a = rng.random((200, 6))
    a[:, 2] = 1.
    order = rn.carpet_order(a)
    assert sorted(order) == list(range(6)) and order[-1] == 2


def test_stage_layout_places_the_present_cells_in_their_columns_and_edges_keep_the_strongest():
    tr = rt.demo_trace()
    pos, titles = rn.stage_layout(tr['ids'])
    assert pos['AWAL'][0] == 0 and pos['RMDR'][0] == 4 and len(titles) == len(rn.NETWORK_STAGES)
    chem, gap = rn.select_edges(tr, list(pos), n_chem=3, n_gap=2)
    assert len(chem) <= 3 and len(gap) <= 2 and [r[2] for r in chem] == sorted((r[2] for r in chem), reverse=True)


def test_mp4_without_ffmpeg_stops_with_an_instruction(monkeypatch):
    monkeypatch.setattr(rt.shutil, 'which', lambda name: None)
    monkeypatch.setitem(sys.modules, 'imageio_ffmpeg', None)
    with pytest.raises(SystemExit) as e:
        rt.save_animation(None, 'x.mp4', 10, 50)
    assert 'ffmpeg' in str(e.value)


def test_carpet_network_and_calcium_renderers_run_on_the_demo_trace(tmp_path):
    tr = rt.demo_trace()
    assert rn.carpet(tr, tmp_path/'c.png').stat().st_size > 5000
    assert rn.network_movie(tr, str(tmp_path/'n.gif'), t0=38., t1=39., fps=4, dpi=40) and (tmp_path/'n.gif').stat().st_size > 3000
    atlas = rn.demo_atlas(tr['ids'])
    assert rn.calcium_movie([tr], atlas, str(tmp_path/'k.gif'), t0=38., t1=39., fps=4, dpi=40) and (tmp_path/'k.gif').stat().st_size > 3000
    assert rn.calcium_movie([tr], atlas, str(tmp_path/'v.gif'), signal='voltage', view='dorsal', t0=38., t1=39., fps=4, dpi=40)
