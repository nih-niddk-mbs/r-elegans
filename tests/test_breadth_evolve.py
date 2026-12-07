import numpy as np
import pytest

from scripts import breadth_evolve as be
from scripts import peptide_scan as ps


def test_classify_assigns_the_four_groups_and_the_pharynx():
    ids = ['AWAL', 'ASER', 'AIYL', 'AVBL', 'PVCR', 'RMDR', 'SMDDL', 'RIS', 'DB01', 'VD13', 'AS05', 'I1L', 'M3R', 'URXR', 'RMFL', 'RIAR']
    c = be.classify(ids)
    assert c.tolist() == [0, 0, 1, 1, 1, 2, 2, 1, 3, 3, 3, 4, 4, 0, 2, 1]


def test_the_space_has_28_log_scale_coordinates_and_the_parent_is_the_neutral_point():
    assert len(be.DIMS) == 28 and len({d[0] for d in be.DIMS}) == 28
    vals = be.neutral()
    u = np.array(ps.encode(vals, be.DIMS))
    assert u.min() >= 0. and u.max() <= 1.
    back = ps.decode(u, be.DIMS)
    assert all(back[k] == pytest.approx(1., rel=1e-9) for k in vals)
    assert be.start_mean(0).shape == (28,) and not np.allclose(be.start_mean(0), be.start_mean(1))
    assert ps.decode(be.start_mean(1), be.DIMS)['blk_SH'] == pytest.approx(8., rel=1e-9)


def small_masks():
    ids = ['RMDR', 'AWAL', 'AVAL', 'DB01', 'I1L']
    channels = np.zeros((5, 17), bool)
    channels[:, [8, 13, 15]] = True                         # CCA1, KCNL, IRK
    chem = np.zeros((5, 5), bool)
    chem[2, 1] = chem[0, 2] = chem[3, 0] = chem[4, 1] = True  # post, pre: AWAL->AVAL (S->I), AVAL->RMDR (I->H), RMDR->DB01 (H->B), AWAL->I1L
    gap = np.zeros((5, 5), bool)
    gap[0, 3] = gap[3, 0] = True
    return dict(ids=ids, channels=channels, chemical=chem, gap=gap)


def test_layout_vector_scales_blocks_gap_and_non_rmd_densities_only():
    masks = small_masks()
    lay = be.Layout(masks)
    vals = be.neutral()
    assert np.allclose(lay.vector(vals), 0.)
    vals.update(blk_IS=4., blk_HI=2., gap_gain=3., dens_CCA1=1.2, exc_B=1.1)
    v = lay.vector(vals)
    n_dens = 15
    assert v.shape == (n_dens + 4 + 1,)
    chem = v[n_dens:n_dens + 4]
    ei = np.nonzero(masks['chemical'])
    expected = {(2, 1): np.log(4.), (0, 2): np.log(2.), (3, 0): 0., (4, 1): 0.}      # (post, pre): I<-S, H<-I, B<-H unset, pharynx unscaled
    assert np.allclose(chem, [expected[(a, b)] for a, b in zip(*ei)])
    assert v[-1] == pytest.approx(np.log(3.))
    ci = np.nonzero(masks['channels'])
    dens = v[:n_dens]
    assert np.allclose(dens[ci[0] == 0], 0.)                                          # RMDR untouched
    cca1 = (ci[0] == 1) & (ci[1] == 8)
    assert np.allclose(dens[cca1], np.log(1.2)) and np.allclose(dens[(ci[0] == 3) & (ci[1] == 8)], np.log(1.2) + np.log(1.1))
    assert np.allclose(dens[(ci[0] == 4) & (ci[1] == 8)], np.log(1.2))                # pharynx: the channel scale applies, no group scale


def test_fitness_orders_gait_failures_above_every_gait_passing_candidate_and_rewards_breadth():
    broad, narrow = be.fitness([True, True], 1., 40, 60), be.fitness([True, True], 1., 4, 3)
    assert broad < narrow < 0
    assert be.fitness([True, False], 2., 60, 100) > 5 > be.fitness([True, True], 2., 0, 0)
    assert be.fitness([False, False], 2., 60, 100) > be.fitness([True, False], 2., 0, 0) > be.fitness([True, True], 2., 0, 0)
    assert be.fitness(None, None, 0, 0) > 10


def test_release_range_follows_the_voltage_extremes_through_the_sigmoid():
    r = be.release_range(np.array([-80., -30.]), np.array([-20., -30.]), np.array([-40., -40.]), np.array([5., 5.]))
    assert r[0] > .95 and r[1] == 0.


def test_wave_lag_is_positive_for_a_head_to_tail_wave_negative_for_the_reverse_and_zero_for_a_standing_wave():
    t = np.arange(0, 10, .02)[:, None]
    j = np.arange(11)[None, :]
    forward = np.cos(2*np.pi*1.8*t + .4*j)          # phase increases with the joint index: travels from head (10) towards tail (0)
    backward = np.cos(2*np.pi*1.8*t - .4*j)
    standing = np.cos(2*np.pi*1.8*t) + 0*j
    lag, n = be.wave_lag(forward, .02)
    assert lag == pytest.approx(.4, abs=.02) and n == 11
    assert be.wave_lag(backward, .02)[0] == pytest.approx(-.4, abs=.02)
    assert abs(be.wave_lag(standing, .02)[0]) < .02
    middle = np.where((j >= 4) & (j <= 8), standing, 0.01*standing)
    assert be.wave_lag(middle, .02)[1] == 5


def test_wave_flux_is_positive_for_a_head_to_tail_wave_negative_for_the_reverse_and_zero_for_a_standing_wave():
    t = np.arange(0, 10, .02)[:, None]
    j = np.arange(11)[None, :]
    step = 2*np.pi/11
    forward, amp = be.wave_flux(.15*np.cos(2*np.pi*1.8*t + step*j), .02)
    assert amp == pytest.approx(.15, rel=.01) and forward == pytest.approx(.15**2*np.sin(step), rel=.02)
    assert be.wave_flux(.15*np.cos(2*np.pi*1.8*t - step*j), .02)[0] == pytest.approx(-forward, rel=.02)
    assert abs(be.wave_flux(.15*np.cos(2*np.pi*1.8*t) + 0*j, .02)[0]) < 1e-6


def test_wave_fitness_ranks_gait_passers_by_the_weaker_window_flux_and_keeps_failures_above_them():
    good, weak, backward = (be.wave_fitness([True, True], 1., f) for f in ([.0125, .03], [.0125, .002], [-.01, -.02]))
    assert good == -1. and good < weak < 0 < backward <= 1.
    assert be.wave_fitness([True, False], 2., [.05, .05]) > 5 > backward


def test_proprioceptive_coordinate_extends_the_space_and_starts_at_multiplier_ten():
    dims = be.DIMS + be.PROPRIO_DIMS
    assert len(dims) == 29 and be.neutral(dims)["prop_B"] == 1.
    start = be.start_mean(0, dims)
    assert start.shape == (29,) and ps.decode(start, dims)["prop_B"] == pytest.approx(10., rel=1e-9)
    assert np.allclose(start[:28], be.start_mean(0)) and be.start_mean(0).shape == (28,)


def test_summary_prints_the_validated_wave_measures(tmp_path, capsys):
    row = dict(id="e0g001i02", flags=[True, True, True], n_rel=3, n_v5=2, pr_v=5., fitness=-.4, flux=[.005, .006, .007], amp_rad=[.1, .1, .1],
               lag_rad=.3, speed_bl_s=.02, values={"prop_B": 12.})
    (tmp_path / "final-s0.json").write_text(__import__("json").dumps([row]))
    be.print_summary(tmp_path)
    out = capsys.readouterr().out
    assert "flux [\x270.00500\x27, \x270.00600\x27, \x270.00700\x27]" in out and "prop_B 12.0" in out and "speed 0.02 BL/s" in out
