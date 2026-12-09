import pytest

from scripts import body_frequency_response as bf


def test_the_body_is_a_low_pass_and_opposite_waves_move_it_in_opposite_directions():
    from r_elegans.body.calibration import physical_muscle_body_params
    params = physical_muscle_body_params(12, medium='liquid')
    kw = dict(seconds=20., window=(5., 20.))
    slow = bf.response(params, .2, .3, 1., **kw)
    fast = bf.response(params, 1.8, .3, 1., **kw)
    assert 0. < fast['joint_mean'] < slow['joint_mean'] <= float(params.max_joint_angle)
    back = bf.response(params, .2, .3, -1., **kw)
    assert slow['axial_BL_s']*back['axial_BL_s'] < 0.


def test_required_activation_scales_with_the_target_and_inversely_with_the_gain():
    assert bf.required_activation(.06, .3, .15) == pytest.approx(.75)
    assert bf.required_activation(.03, .3, .15) == pytest.approx(1.5)
