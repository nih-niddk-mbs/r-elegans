import numpy as np
import pytest

from scripts import breadth_evolve as be
from scripts import wave_sensitivity as ws


def synthetic(lag, amplitude=.1, seconds=10., dt=.002, frequency=1.8):
    import jax.numpy as jnp
    t = jnp.arange(int(seconds/dt))[:, None]*dt
    j = jnp.arange(11)[None, :]
    return amplitude*jnp.cos(2*jnp.pi*frequency*t + lag*j)


def test_wave_measures_match_the_numpy_versions_and_the_breadth_search_flux():
    q = np.asarray(synthetic(.5))
    flux, power, k = ws.wave_measures(synthetic(.5))
    f2, p2, hz = ws.numpy_measures(q)
    assert float(flux) == pytest.approx(f2, rel=1e-4) and float(power) == pytest.approx(p2, rel=1e-4)
    assert hz == pytest.approx(1.8, abs=.1) and float(flux) == pytest.approx(.1**2*np.sin(.5), rel=.02)
    assert float(flux) == pytest.approx(be.wave_flux(q, .002)[0], rel=1e-4)
    assert int(k)*.1 == pytest.approx(1.8, abs=.1)


def test_flux_has_a_nonzero_gradient_at_a_standing_wave_and_power_does_not_depend_on_the_lag():
    import jax
    gradient = jax.grad(lambda lag: ws.wave_measures(synthetic(lag))[0])(0.)
    assert float(gradient) == pytest.approx(.1**2, rel=.02)
    assert abs(float(jax.grad(lambda lag: ws.wave_measures(synthetic(lag))[1])(0.))) < 1e-6


def small_masks():
    ids = ['RMDR', 'AWAL', 'AVAL', 'DB01', 'I1L']
    channels = np.zeros((5, 17), bool)
    channels[:, [8, 13, 15]] = True
    chem = np.zeros((5, 5), bool)
    chem[2, 1] = chem[0, 2] = chem[3, 0] = chem[4, 1] = True
    gap = np.zeros((5, 5), bool)
    gap[0, 3] = gap[3, 0] = True
    return dict(ids=ids, channels=channels, chemical=chem, gap=gap)


def test_coordinate_gradient_sums_over_the_coordinates_a_scale_moves_and_labels_match_the_layout():
    masks = small_masks()
    lay = be.Layout(masks)
    n = 15 + 4 + 1
    assert len(ws.coordinate_labels(masks)) == n
    g = np.arange(1., n + 1)
    cg = ws.coordinate_gradient(lay, g)
    edges = g[15:19]
    ei = np.nonzero(masks['chemical'])
    assert cg['blk_IS'] == pytest.approx(edges[[k for k, (a, b) in enumerate(zip(*ei)) if (a, b) == (2, 1)][0]])
    assert cg['gap_gain'] == pytest.approx(g[-1])
    ci = np.nonzero(masks['channels'])
    rmd = ci[0] == 0
    assert cg['dens_CCA1'] == pytest.approx(g[:15][(ci[1] == 8) & ~rmd].sum())
    shares = ws.class_shares(lay, g)
    assert sum(shares.values()) == pytest.approx(1.) and shares['gaps'] == pytest.approx(g[-1]**2/np.sum(g**2))


def test_spectral_summary_finds_the_gait_band_peak_under_a_larger_slow_mode_and_its_lag():
    t = np.arange(10000)[:, None]*.002
    j = np.arange(11)[None, :]
    q = .05*np.cos(2*np.pi*1.8*t + .5*j) + .3*np.cos(2*np.pi*.1*t + 0*j)
    s = ws.spectral_summary(q)
    assert s["peak_hz"] == pytest.approx(.1, abs=.06) and s["band_hz"] == pytest.approx(1.8, abs=.06)
    assert s["lag_proxy"] == pytest.approx(np.sin(.5), rel=.03) and s["band_power"] == pytest.approx(.05**2, rel=.03)
