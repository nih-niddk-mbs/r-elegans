import pytest

jnp = pytest.importorskip("jax.numpy")

from r_elegans.brain import single_compartment as m
from r_elegans.brain.ephys_priors import center_from_preset
from r_elegans.brain.voltage_clamp import clamp_step_current_density


def _params():
    try:
        c, _ = center_from_preset("RMD")
    except FileNotFoundError:
        pytest.skip("bundled presets live in the external data root")
    return m.SingleCompartmentParams(
        capacitance_pF=jnp.asarray(c["capacitance_pF"]),
        conductances_nS=jnp.asarray([c["conductances_nS"][n] for n in __import__("r_elegans.brain.ephys_priors", fromlist=["x"]).CHANNEL_NAMES]),
        potassium_reversal_mV=jnp.asarray(c["potassium_reversal_mV"]),
        calcium_reversal_mV=jnp.asarray(c["calcium_reversal_mV"]),
        sodium_reversal_mV=jnp.asarray(c["sodium_reversal_mV"]),
        leak_reversal_mV=jnp.asarray(c["leak_reversal_mV"]),
        cell_volume_um3=jnp.asarray(c["cell_volume_um3"]),
        calcium_equilibrium_uM=jnp.asarray(c["calcium_equilibrium_uM"]),
        calcium_removal_ms=jnp.asarray(c["calcium_removal_ms"]),
        free_calcium_fraction=jnp.asarray(c["free_calcium_fraction"]),
    )


def test_leak_only_clamp_current_is_ohmic():
    p = _params()
    p = p._replace(conductances_nS=jnp.zeros_like(p.conductances_nS).at[16].set(0.5))
    cur = clamp_step_current_density(p, None, -60.0, 20.0, hold_ms=20.0, step_ms=120.0)
    expected = 0.5 * (20.0 - float(p.leak_reversal_mV)) / float(p.capacitance_pF)
    assert cur == pytest.approx(expected, rel=1e-6)


def test_zero_conductance_gives_zero_current():
    p = _params()
    p = p._replace(conductances_nS=jnp.zeros_like(p.conductances_nS))
    assert clamp_step_current_density(p, None, -60.0, 70.0, hold_ms=20.0, step_ms=120.0) == pytest.approx(0.0, abs=1e-9)
