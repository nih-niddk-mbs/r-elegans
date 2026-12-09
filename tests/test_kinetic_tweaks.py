import jax
import jax.numpy as jnp
import numpy as np

from r_elegans.brain.single_compartment import (
    GATE_COUNT,
    KINETIC_FAMILIES,
    KineticTweaks,
    _FAMILY_GATES,
    _gate_targets_and_taus,
    initial_single_compartment_state,
    integrate_single_compartment,
    neutral_kinetics,
)
from r_elegans.data.physiology import load_neuron_parameters


def _with(family, **kw):
    n = neutral_kinetics()
    i = KINETIC_FAMILIES.index(family)
    return KineticTweaks(
        n.shift_mV.at[i].set(kw.get("shift", 0.0)),
        n.slope_scale.at[i].set(kw.get("slope", 1.0)),
        n.tau_scale.at[i].set(kw.get("tau", 1.0)),
    )


def test_every_gate_belongs_to_one_family_or_a_bk_cav_copy():
    covered = sorted(g for gates in _FAMILY_GATES.values() for g in gates)
    assert covered == sorted(set(covered))
    assert set(covered) <= set(range(GATE_COUNT))


def test_neutral_kinetics_reproduce_the_untouched_gates():
    v, ca, g = jnp.asarray(-30.0), jnp.asarray(0.1), jnp.full((GATE_COUNT,), 0.3)
    t0, tau0 = _gate_targets_and_taus(v, ca, g)
    t1, tau1 = _gate_targets_and_taus(v, ca, g, neutral_kinetics())
    np.testing.assert_allclose(t1, t0, rtol=1e-6, atol=1e-9)
    np.testing.assert_allclose(tau1, tau0, rtol=1e-6, atol=1e-9)


def test_shift_moves_one_family_only():
    v, ca, g = jnp.asarray(-20.0), jnp.asarray(0.1), jnp.full((GATE_COUNT,), 0.3)
    t0, _ = _gate_targets_and_taus(v, ca, g)
    shifted, _ = _gate_targets_and_taus(v, ca, g, _with("SHL1", shift=10.0))
    # the SHL-1 activation gate evaluated 10 mV to the right equals the untouched gate at V - 10
    t_ref, _ = _gate_targets_and_taus(v - 10.0, ca, g)
    np.testing.assert_allclose(shifted[0], t_ref[0], rtol=1e-6)
    others = [i for i in range(GATE_COUNT) if i not in _FAMILY_GATES["SHL1"]]
    np.testing.assert_allclose(np.asarray(shifted)[others], np.asarray(t0)[others], rtol=1e-6, atol=1e-9)


def test_tau_scale_multiplies_time_constants():
    v, ca, g = jnp.asarray(-20.0), jnp.asarray(0.1), jnp.full((GATE_COUNT,), 0.3)
    _, tau0 = _gate_targets_and_taus(v, ca, g)
    _, tau1 = _gate_targets_and_taus(v, ca, g, _with("EGL36", tau=2.0))
    idx = list(_FAMILY_GATES["EGL36"])
    np.testing.assert_allclose(np.asarray(tau1)[idx], 2.0 * np.asarray(tau0)[idx], rtol=1e-6)


def test_slope_scale_is_neutral_at_the_family_reference_voltage():
    ref = -6.8  # SHL-1 reference
    v, ca, g = jnp.asarray(ref), jnp.asarray(0.1), jnp.full((GATE_COUNT,), 0.3)
    t0, _ = _gate_targets_and_taus(v, ca, g)
    t1, _ = _gate_targets_and_taus(v, ca, g, _with("SHL1", slope=1.5))
    np.testing.assert_allclose(t1[0], t0[0], rtol=1e-6)


def test_integrator_accepts_kinetics_and_neutral_matches_default():
    params = load_neuron_parameters("RMD").params
    state = initial_single_compartment_state(-60.0, params)
    a = integrate_single_compartment(state, params, 2.0, 20.0)
    b = integrate_single_compartment(state, params, 2.0, 20.0, kinetics=neutral_kinetics())
    np.testing.assert_allclose(float(a.voltage_mV), float(b.voltage_mV), rtol=1e-5, atol=1e-6)
    c = integrate_single_compartment(state, params, 2.0, 20.0, kinetics=_with("SHL1", shift=15.0))
    assert abs(float(c.voltage_mV) - float(a.voltage_mV)) > 1e-4
