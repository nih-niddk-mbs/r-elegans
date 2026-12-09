import numpy as np
import pytest

from scripts import cord_evolve as ce
from scripts import peptide_scan as ps


def masks():
    ids = ['RMDR', 'AVBL', 'DB01', 'DB02', 'AWAL']          # H, I, B, B, S
    channels = np.zeros((5, 17), bool)
    channels[:, [8, 13, 15]] = True                         # CCA1, KCNL, IRK
    chem = np.zeros((5, 5), bool)
    chem[2, 1] = chem[1, 2] = chem[2, 3] = chem[4, 1] = True  # post, pre: B<-I, I<-B, B<-B, S<-I
    gap = np.zeros((5, 5), bool)
    for i, j in ((1, 2), (2, 3), (0, 2)):                   # I-B, B-B, H-B
        gap[i, j] = gap[j, i] = True
    return dict(ids=ids, channels=channels, chemical=chem, gap=gap)


def test_space_has_17_coordinates_and_the_start_points_differ():
    assert len(ce.DIMS) == 17 and len({d[0] for d in ce.DIMS}) == 17
    a, b = ce.start_mean(0), ce.start_mean(1)
    assert a.shape == (17,) and not np.allclose(a, b)
    assert ps.decode(a, ce.DIMS)['prop_B'] == pytest.approx(10., rel=1e-9) and ps.decode(b, ce.DIMS)['blk_BB'] == pytest.approx(4., rel=1e-9)


def test_layout_scales_only_the_named_blocks_gaps_and_b_cell_densities():
    lay = ce.CordLayout(masks())
    vals = ce.neutral()
    assert np.allclose(lay.vector(vals), 0.)
    vals.update(blk_BI=4., blk_IB=2., gap_BB=3., gap_BI=5., bdens_CCA1=1.2, exc_B=1.1)
    v = lay.vector(vals)
    n_dens = 15
    dens, chem, gap = v[:n_dens], v[n_dens:n_dens + 4], v[n_dens + 4:]
    ci = np.nonzero(masks()["chemical"])
    expected = {(2, 1): np.log(4.), (1, 2): np.log(2.), (2, 3): 0., (4, 1): 0.}
    assert np.allclose(chem, [expected[(p, q)] for p, q in zip(*ci)])
    cols = np.nonzero(masks()['channels'])
    is_cca1 = cols[1] == 8
    b_cells = np.isin(cols[0], [2, 3])
    assert np.allclose(dens[~b_cells], 0.) and np.allclose(dens[b_cells & is_cca1], np.log(1.2) + np.log(1.1)) and np.allclose(dens[b_cells & ~is_cca1], np.log(1.1))
    assert sorted(np.round(gap, 6).tolist()) == sorted([0., round(np.log(3.), 6), round(np.log(5.), 6)])


def test_window_score_needs_a_rhythm_before_the_lag_counts_and_fitness_is_the_worst_window():
    def s(power, lag):
        return dict(band_power=power, lag_proxy=lag)
    assert ce.window_score(s(1e-12, .5)) == pytest.approx(0.)                    # no rhythm: the lag is ignored
    assert ce.window_score(s(2e-3, .5)) == pytest.approx(-2.)                    # full amplitude and a full lag
    assert ce.window_score(s(2e-3, 0.)) == pytest.approx(-1.) and ce.window_score(s(2e-3, -.5)) == pytest.approx(0.)
    assert ce.window_score(s(1e-4, 0.)) > ce.window_score(s(2e-3, 0.)) and ce.window_score(None) == 2.
    assert ce.cord_fitness([s(2e-3, .5), s(2e-3, 0.)]) == pytest.approx(-1.) and ce.cord_fitness([s(2e-3, .5), None]) == 2.


def test_b_cell_activity_gives_a_graded_score_before_any_body_rhythm():
    dead = dict(band_power=1e-40, lag_proxy=0.)
    assert ce.window_score(dead, 0.) == pytest.approx(0.)
    assert ce.window_score(dead, 5.) == pytest.approx(-.5) and ce.window_score(dead, .5) < ce.window_score(dead, .01) < 0
    assert ce.window_score(dict(band_power=2e-3, lag_proxy=.5), 5.) == pytest.approx(-2.5)
    assert ce.cord_fitness([dead, dead], [5., .01]) == pytest.approx(ce.window_score(dead, .01))


def test_axial_displacement_projects_the_net_movement_on_the_mean_heading():
    h = np.full(5, np.pi/2)
    pos = np.stack([np.zeros(5), np.linspace(0., .002, 5)], axis=1)
    axial, lateral = ce.axial_displacement(pos, h, .001)
    assert axial == pytest.approx(2.) and lateral == pytest.approx(0., abs=1e-9)
    back, side = ce.axial_displacement(pos[::-1], h, .001)
    assert back == pytest.approx(-2.) and side == pytest.approx(0., abs=1e-9)
    ax2, lat2 = ce.axial_displacement(np.array([[0., 0.], [.001, 0.]]), np.zeros(2), .001)
    assert ax2 == pytest.approx(1.) and lat2 == pytest.approx(0., abs=1e-9)


def _profile(coverage=1., amp=.06, lag=.5, per_cycle=.004):
    return dict(coverage=coverage, amp_mean=amp, lag=lag, axial_per_cycle=per_cycle, frequency=.5)


def test_window_score2_rewards_breadth_coverage_amplitude_and_propulsion():
    s = dict(band_power=1e-3, lag_proxy=.5)
    best = ce.window_score2(s, 5., 30, _profile())
    assert best == pytest.approx(-4.3)
    assert ce.window_score2(s, 5., 6, _profile()) > best                       # few active cells
    assert ce.window_score2(s, 5., 30, _profile(coverage=.27)) > best          # a localised wave: the lag counts less
    assert ce.window_score2(s, 5., 30, _profile(per_cycle=.0001)) > best + 1.4  # no propulsion
    assert ce.window_score2(s, 5., 30, _profile(per_cycle=-.004)) > ce.window_score2(s, 5., 30, _profile(per_cycle=0.))   # backward is worse than none
    assert ce.window_score2(None, 5., 30, _profile()) == 2. and ce.window_score2(s, 5., 30, None) == 2.


def test_window_profile_of_a_body_wide_wave_has_full_coverage_and_a_localised_one_does_not():
    t = np.arange(30000)[:, None]*.002
    j = np.arange(11)[None, :]
    wide = .08*np.cos(2*np.pi*.5*t + .5*j)
    prof = ce.window_profile(wide, .002, 60.)
    assert prof['coverage'] == 1. and prof['amp_mean'] == pytest.approx(.08, abs=.004) and prof['frequency'] == pytest.approx(.5, abs=.02) and prof['lag'] == pytest.approx(np.sin(.5), abs=.03)
    local = wide*np.exp(-((j - 2)/1.0)**2)
    assert ce.window_profile(local, .002, 60.)['coverage'] < .5


def test_wave2_success_needs_every_window_to_meet_every_level():
    def window(cells=36, cov=.73, amp=.05, lag=.35, per_cycle=.004):
        return dict(n_b_v5=cells, profile=dict(coverage=cov, amp_mean=amp, lag=lag, axial_per_cycle=per_cycle, frequency=.4))
    good = dict(windows=[window(), window(), window()])
    assert ce.wave2_success(good)
    for bad in (dict(cells=19), dict(cov=.64), dict(amp=.02), dict(lag=.29), dict(per_cycle=.0009)):
        assert not ce.wave2_success(dict(windows=[window(), window(**bad), window()]))
    assert not ce.wave2_success(dict(windows=[window(), dict(n_b_v5=40, profile=None)]))


def test_gate_drops_the_wave_and_speed_terms_below_0_3_hz_and_the_profile_finds_a_slow_fundamental():
    s = dict(band_power=1e-3, lag_proxy=.5)
    slow = dict(_profile(), frequency=.18)
    assert ce.window_score2(s, 5., 30, slow, gate=True) == pytest.approx(-2.3)                              # ramp: 20 percent of the wave and speed terms at 0.18 Hz
    assert ce.window_score2(s, 5., 30, dict(slow, frequency=.15), gate=True) == pytest.approx(-1.8)       # only the B-swing, cell and amplitude terms
    assert ce.window_score2(s, 5., 30, slow) == pytest.approx(-4.3)
    assert ce.window_score2(s, 5., 30, dict(_profile(), frequency=.3), gate=True) == pytest.approx(-4.3)
    t = np.arange(30000)[:, None]*.002
    q = .1*np.cos(2*np.pi*.18*t + .5*np.arange(11)[None, :]) + .04*np.cos(2*np.pi*.4*t)
    assert ce.window_profile(q, .002, 60.)['frequency'] > .3
    assert ce.window_profile(q, .002, 60., fmin=.05)['frequency'] == pytest.approx(.18, abs=.02)
    row = dict(windows=[dict(n_b_v5=36, profile=dict(coverage=.73, amp_mean=.05, lag=.35, axial_per_cycle=.004, frequency=.18))]*3)
    assert not ce.wave2_success(row)


def test_band_objective_rewards_the_gait_band_and_a_rise_toward_it():
    s = dict(band_power=1e-3, lag_proxy=.5)

    def score(f):
        return ce.window_score2(s, 5., 30, dict(_profile(), frequency=f), band=True)
    assert score(1.8) == pytest.approx(-5.3) and score(1.5) == pytest.approx(-5.3) and score(2.1) == pytest.approx(-5.3)
    assert score(.12) == pytest.approx(-1.8)                                              # slow: only the cell, amplitude and B-swing terms
    assert score(.12) > score(.3) > score(.8) > score(1.5)                                # a log ramp, then the gated wave and speed terms
    assert score(2.6) > score(2.1) and score(4.) == pytest.approx(-1.8)                   # too fast is not rewarded
    wins = [dict(summary=s, b_range_max=5., n_b_v5=30, profile=dict(_profile(), frequency=1.8))]*2
    assert ce.cord_fitness2(wins, band=True) == pytest.approx(-5.3)


def test_wave2_success_accepts_a_frequency_band_and_wave4_uses_20_s_windows():
    win = dict(n_b_v5=36, profile=dict(coverage=.73, amp_mean=.05, lag=.35, axial_per_cycle=.004, frequency=1.8))
    row = dict(windows=[win]*3)
    assert ce.wave2_success(row) and ce.wave2_success(row, (1.5, 2.1)) and not ce.wave2_success(row, (.3, 1.0))
    seconds, search, final = ce.windows_for('wave4')
    assert seconds == 60. and all(b - a == 20. for a, b in search + final) and max(b for _, b in search) <= seconds
    assert ce.windows_for('wave3')[0] == 50.
