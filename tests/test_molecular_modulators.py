"""Unit tests and dt/2 numerical stability check for the H3.2 molecular modulator layer."""

import os
import sys

import jax
import jax.numpy as jnp
import numpy as np

jax.config.update("jax_enable_x64", True)

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts"))
import fit_core_h31 as fc
from r_elegans.brain.conductance_network_h31 import (
    H31NetworkConfig,
    advance_h31_network,
    build_h31_network_from_core_sample,
    initial_h31_network_state,
)
from r_elegans.brain.molecular_modulators import (
    TYRAMINE_E_CL_MV,
    advance_h31_with_modulators,
    initial_molecular_modulator_params,
    initial_molecular_modulator_state,
    load_molecular_modulator_assets,
    modulator_membrane_input,
)
from r_elegans.model import load_builtin_model


def _make_base():
    c_pri, _ = fc.build("CORE")
    net, _ = build_h31_network_from_core_sample({p.name: p.center for p in c_pri}, H31NetworkConfig())
    st0 = initial_h31_network_state(net, H31NetworkConfig())
    assets = load_molecular_modulator_assets()
    return net, st0, assets


def test_molecular_assets_alignment():
    ids = list(load_builtin_model().neuron_ids)
    assets = load_molecular_modulator_assets()
    assert assets.n_peptide_pairs == 269
    assert int(assets.avb_mask.sum()) == 2
    assert int(assets.head_mask.sum()) == 6
    for nm in ("RIML", "RIMR"):
        assert ids.index(nm) in [int(x) for x in assets.rim_indices]
    for nm in ("AVBL", "AVBR"):
        assert float(assets.avb_mask[ids.index(nm)]) == 1.0
    for nm in ("RMDL", "RMDR", "SMDDL", "SMDDR", "SMDVL", "SMDVR"):
        assert float(assets.head_mask[ids.index(nm)]) == 1.0


def test_zero_gain_matches_baseline_h31():
    net, st0, assets = _make_base()
    mp = initial_molecular_modulator_params(assets, g_lgc55_avb_nS=0.0, g_lgc55_head_nS=0.0, peptide_unit_nS=0.0)
    ms0 = initial_molecular_modulator_state()
    mem = modulator_membrane_input(ms0, mp, assets)
    assert float(jnp.max(jnp.abs(mem.conductance_nS))) == 0.0
    b_ref = advance_h31_network(st0, net, dt_s=0.004, substeps=20)
    b_mod, _ = advance_h31_with_modulators(st0, ms0, net, mp, assets, dt_s=0.004, substeps=20)
    assert float(jnp.max(jnp.abs(b_ref.voltage_mV - b_mod.voltage_mV))) < 1e-12


def test_rim_tyramine_lgc55_inhibits_avb_and_head_only():
    ids = list(load_builtin_model().neuron_ids)
    net, st0, assets = _make_base()
    mp = initial_molecular_modulator_params(assets, g_lgc55_avb_nS=2.0, g_lgc55_head_nS=1.5, tau_ta_s=0.2)
    ms0 = initial_molecular_modulator_state()

    # Depolarize RIML/R directly to trigger activity-dependent tyramine release
    i_rim = jnp.zeros((302,), dtype=jnp.float64).at[assets.rim_indices].set(40.0)
    b_on, m_on = st0, ms0
    b_off, m_off = st0, ms0
    for _ in range(50):
        b_on, m_on = advance_h31_with_modulators(
            b_on, m_on, net, mp, assets, dt_s=0.004, substeps=10,
            injected_current_pA=i_rim, enable_tyramine=True, enable_peptides=False,
        )
        b_off, m_off = advance_h31_with_modulators(
            b_off, m_off, net, mp, assets, dt_s=0.004, substeps=10,
            injected_current_pA=i_rim, enable_tyramine=False, enable_peptides=False,
        )

    assert float(m_on.ta_level) > 0.10
    mem = modulator_membrane_input(m_on, mp, assets, enable_tyramine=True, enable_peptides=False)
    assert float(mem.weighted_reversal_pA[ids.index("AVBL")]) < 0.0
    assert TYRAMINE_E_CL_MV == -85.0
    # Non-target AVA receives zero direct LGC-55 conductance
    assert float(mem.conductance_nS[ids.index("AVAL")]) == 0.0
    # AVBL/R and SMDVL/R hyperpolarize relative to tyramine-ablated control
    dv_avb = float(b_on.voltage_mV[ids.index("AVBL")] - b_off.voltage_mV[ids.index("AVBL")])
    dv_smd = float(b_on.voltage_mV[ids.index("SMDVL")] - b_off.voltage_mV[ids.index("SMDVL")])
    assert dv_avb < -0.5, f"expected AVBL hyperpolarization, got {dv_avb:.4f} mV"
    assert dv_smd < -0.2, f"expected SMDVL hyperpolarization, got {dv_smd:.4f} mV"


def test_dt_half_numerical_stability_with_all_modulators():
    net, st0, assets = _make_base()
    mp = initial_molecular_modulator_params(
        assets, g_lgc55_avb_nS=1.0, g_lgc55_head_nS=0.5, tau_ta_s=0.3,
        peptide_unit_nS=0.5, peptide_tau_s=2.0,
    )
    ms0 = initial_molecular_modulator_state()

    def _run(dt_s: float, n_steps: int, substeps: int):
        def _body(carry, _):
            b, m = carry
            b2, m2 = advance_h31_with_modulators(b, m, net, mp, assets, dt_s=dt_s, substeps=substeps)
            return (b2, m2), None
        (bf, mf), _ = jax.lax.scan(_body, (st0, ms0), None, length=n_steps)
        return bf, mf

    b_coarse, m_coarse = jax.jit(lambda: _run(0.004, 25, 10))()
    b_fine, m_fine = jax.jit(lambda: _run(0.002, 50, 20))()
    max_dv = float(jnp.max(jnp.abs(b_coarse.voltage_mV - b_fine.voltage_mV)))
    assert np.isfinite(max_dv) and max_dv < 0.5, f"dt/2 voltage error too large: {max_dv:.4f} mV"
    assert np.isfinite(float(m_coarse.ta_level)) and np.isfinite(float(jnp.max(m_coarse.peptide_level)))
