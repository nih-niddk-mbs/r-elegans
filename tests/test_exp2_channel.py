"""EXP-2 channel wrapper: neutral at zero conductance, steady state, scaling, and agreement with the Jiang 2022 port."""

import os
import sys

import jax
import jax.numpy as jnp
import numpy as np
import pytest

jax.config.update("jax_enable_x64", True)

from r_elegans.brain.single_compartment import (  # noqa: E402
    CHANNEL_INDEX,
    CHANNEL_NAMES,
    SingleCompartmentParams,
    initial_single_compartment_state,
    integrate_single_compartment,
)
from r_elegans.brain.single_compartment_exp2 import (  # noqa: E402
    Exp2Tweaks,
    exp2_derivatives,
    exp2_equilibrium,
    initial_exp2_state,
    integrate_exp2,
    neutral_exp2_tweaks,
)

MATLAB_DIR = os.path.expanduser("~/OneDrive/r-elegans/raw/physiology/jiang2022_avl_modeling/base")


def _params():
    g = np.zeros(len(CHANNEL_NAMES))
    for k, v in {"SHL1": 4.0, "EGL36": 1.35, "EGL19": 0.75, "UNC2": 1.0, "CCA1": 0.25, "NCA": 0.02, "LEAK": 0.27}.items():
        g[CHANNEL_INDEX[k]] = v
    return SingleCompartmentParams(
        capacitance_pF=jnp.asarray(5.0), conductances_nS=jnp.asarray(g), potassium_reversal_mV=jnp.asarray(-84.0),
        calcium_reversal_mV=jnp.asarray(100.0), sodium_reversal_mV=jnp.asarray(30.0), leak_reversal_mV=jnp.asarray(-60.0),
        cell_volume_um3=jnp.asarray(31.16), calcium_equilibrium_uM=jnp.asarray(0.05), calcium_removal_ms=jnp.asarray(50.0),
        free_calcium_fraction=jnp.asarray(0.001),
    )


def test_zero_conductance_leaves_base_trajectory_unchanged():
    p = _params()
    s0 = initial_single_compartment_state(-60.0, p)
    ref = integrate_single_compartment(s0, p, 5.0, 100.0)
    out = integrate_exp2(initial_exp2_state(-60.0, p), p, 5.0, 100.0, 0.0)
    assert abs(float(out.base.voltage_mV) - float(ref.voltage_mV)) < 1e-3
    assert float(jnp.max(jnp.abs(out.base.gates - ref.gates))) < 1e-4


@pytest.mark.parametrize("v", [-90.0, -60.0, -20.0, 0.0, 40.0])
def test_equilibrium_is_stationary_and_a_probability_vector(v):
    tw = neutral_exp2_tweaks()
    x = exp2_equilibrium(jnp.asarray(v), tw)
    assert float(jnp.max(jnp.abs(exp2_derivatives(x, jnp.asarray(v), tw)))) < 1e-10
    assert float(jnp.min(x)) >= -1e-12 and float(jnp.sum(x)) <= 1.0 + 1e-12


def test_tau_scale_divides_the_derivatives_and_shift_moves_voltage():
    x = jnp.array([0.3, 0.2, 0.1, 0.05])
    v = jnp.asarray(-30.0)
    d1 = exp2_derivatives(x, v, neutral_exp2_tweaks())
    d2 = exp2_derivatives(x, v, Exp2Tweaks(jnp.asarray(0.0), jnp.asarray(2.0)))
    np.testing.assert_allclose(np.asarray(d2), np.asarray(d1) / 2.0, rtol=1e-10)
    d3 = exp2_derivatives(x, v, Exp2Tweaks(jnp.asarray(10.0), jnp.asarray(1.0)))
    d4 = exp2_derivatives(x, v - 10.0, neutral_exp2_tweaks())
    np.testing.assert_allclose(np.asarray(d3), np.asarray(d4), rtol=1e-10)


@pytest.mark.skipif(not os.path.exists(f"{MATLAB_DIR}/AVLParameters.m"), reason="Jiang MATLAB files are outside Git")
def test_matches_the_jiang_port_derivatives_and_current():
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts"))
    import avl_hh_model as m

    p = m.load_params("wt")
    rng = np.random.default_rng(0)
    for v in (-80.0, -55.0, -30.0, 0.0, 25.0):
        c = rng.dirichlet(np.ones(5))[:4]
        y = [v] + [0.3] * 12 + list(c)
        d = m._rhs(0.0, y, lambda t: 0.0, p)
        mine = exp2_derivatives(jnp.asarray(c), jnp.asarray(v), neutral_exp2_tweaks())
        np.testing.assert_allclose(np.asarray(mine), np.asarray(d[13:17]), rtol=1e-9, atol=1e-14)
        # current term: dV with and without EXP-2 differ by g O (V - E_K) / C
        p0 = dict(p)
        p0["g_EXP2"] = 0.0
        dv = m._rhs(0.0, y, lambda t: 0.0, p)[0] - m._rhs(0.0, y, lambda t: 0.0, p0)[0]
        assert abs(dv - (-p["g_EXP2"] * c[3] * (v - p["v_K"]) / p["C"])) < 1e-12


def test_slope_scale_default_is_neutral_and_scales_the_voltage_argument():
    x = jnp.array([0.3, 0.2, 0.1, 0.05])
    v = jnp.asarray(-30.0)
    d1 = exp2_derivatives(x, v, neutral_exp2_tweaks())
    d2 = exp2_derivatives(x, v, Exp2Tweaks(jnp.asarray(0.0), jnp.asarray(1.0), jnp.asarray(1.0)))
    np.testing.assert_allclose(np.asarray(d1), np.asarray(d2), rtol=1e-12)
    d3 = exp2_derivatives(x, v, Exp2Tweaks(jnp.asarray(0.0), jnp.asarray(1.0), jnp.asarray(2.0)))
    d4 = exp2_derivatives(x, v / 2.0, neutral_exp2_tweaks())
    np.testing.assert_allclose(np.asarray(d3), np.asarray(d4), rtol=1e-10)
