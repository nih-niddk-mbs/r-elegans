import numpy as np
import pytest

from scripts import render_traces as rt


def test_body_points_of_a_straight_body_are_centred_on_the_position_and_rotate_with_the_heading():
    p = rt.body_points(np.zeros(11), 0., [1., 2.])
    assert p.shape == (13, 2) and np.allclose(p.mean(axis=0), [1., 2.]) and np.allclose(p[:, 1], 2.)
    assert p[-1, 0] - p[0, 0] == pytest.approx(rt.BODY_LENGTH_M)
    q = rt.body_points(np.zeros(11), np.pi/2, [0., 0.])
    assert np.allclose(q[:, 0], 0., atol=1e-12) and q[-1, 1] > q[0, 1]


def test_body_points_bend_with_the_joint_angles_and_keep_the_segment_lengths():
    p = rt.body_points(np.full(11, .2), .3, [0., 0.])
    lengths = np.linalg.norm(np.diff(p, axis=0), axis=1)
    assert np.allclose(lengths, rt.BODY_LENGTH_M/rt.SEGMENTS)
    assert np.linalg.norm(p[-1] - p[0]) < rt.BODY_LENGTH_M*.99


def test_sliding_range_finds_a_motion_burst_and_reports_the_quiet_floor():
    dt = .01
    a = np.zeros((1000, 3))
    a[300:400, 1] = np.sin(np.linspace(0, 12, 100))*.05
    t, r = rt.sliding_range(a, dt, window_s=1., hop_s=.1)
    assert t[0] == pytest.approx(1.) and r.max() == pytest.approx(.05*np.ptp(np.sin(np.linspace(0, 12, 100)))/1., rel=.1)
    assert r[0] == 0. and r[-1] == 0.


def test_state_label_and_gate_steady_state():
    assert rt.state_label(.01) == 'RUN' and rt.state_label(5e-5) == 'REST' and rt.state_label(5e-4) == 'moving'
    assert rt.gate_steady_state(-7.) == pytest.approx(.5) and rt.gate_steady_state(-40.) > .99 and rt.gate_steady_state(30.) < .01


def test_cue_now_lists_the_active_cues():
    ev = [[40., 42., 'stop'], [41., 43., 'start']]
    assert rt.cue_now(ev, 41.5) == ['stop', 'start'] and rt.cue_now(ev, 39.) == [] and rt.cue_now(ev, 42.5) == ['start']


def test_the_demo_trace_renders_every_figure_and_a_short_animation(tmp_path):
    tr = rt.demo_trace()
    for fn, args in ((rt.overview, (tr,)), (rt.compare, ([tr, tr],)), (rt.phase, ([tr],))):
        out = fn(*args, tmp_path/('%s.png' % fn.__name__))
        assert out.exists() and out.stat().st_size > 5000
    gif = rt.animate([tr], tmp_path/'a.gif', t0=38., t1=40., fps=5, speed=1., dpi=40)
    assert gif.exists() and gif.stat().st_size > 5000
