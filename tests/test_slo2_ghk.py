import math
import pytest

jnp = pytest.importorskip("jax.numpy")

from r_elegans.brain import single_compartment as m
from r_elegans.brain.ephys_priors import CHANNEL_NAMES, center_from_preset
from r_elegans.brain.single_compartment_slo2_ghk import (
    DEFAULT_CA_OUT_MM,
    VT_CA_MV,
    Slo2FreeParams,
    clamp_step_current_density_slo2_ghk,
    ghk_ca_driving_mV,
    settle_rest_slo2_ghk,
)


def _params():
    c, _ = center_from_preset("RMD")
    return m.SingleCompartmentParams(
        capacitance_pF=jnp.asarray(c["capacitance_pF"]),
        conductances_nS=jnp.asarray([c["conductances_nS"][n] for n in CHANNEL_NAMES]),
        potassium_reversal_mV=jnp.asarray(-84.0),
        calcium_reversal_mV=jnp.asarray(c["calcium_reversal_mV"]),
        sodium_reversal_mV=jnp.asarray(c["sodium_reversal_mV"]),
        leak_reversal_mV=jnp.asarray(c["leak_reversal_mV"]),
        cell_volume_um3=jnp.asarray(c["cell_volume_um3"]),
        calcium_equilibrium_uM=jnp.asarray(c["calcium_equilibrium_uM"]),
        calcium_removal_ms=jnp.asarray(c["calcium_removal_ms"]),
        free_calcium_fraction=jnp.asarray(c["free_calcium_fraction"]),
    )


def _zero_slo2():
    return Slo2FreeParams(jnp.asarray(0.0), jnp.asarray(-35.0), jnp.asarray(15.0), jnp.asarray(20.0))


def test_ghk_driving_smooth_through_zero_and_reverses_at_nernst():
    ca_i_uM = 0.05
    ca_o_mM = DEFAULT_CA_OUT_MM
    e_nernst = VT_CA_MV * math.log(ca_o_mM / (ca_i_uM * 1e-3))
    assert float(ghk_ca_driving_mV(e_nernst, ca_i_uM, ca_o_mM)) == pytest.approx(0.0, abs=1e-4)
    # Continuity through 0 mV and no outward reversal at +70 mV
    v0 = float(ghk_ca_driving_mV(0.0, ca_i_uM, ca_o_mM))
    vm = float(ghk_ca_driving_mV(-1e-4, ca_i_uM, ca_o_mM))
    vp = float(ghk_ca_driving_mV(1e-4, ca_i_uM, ca_o_mM))
    assert v0 == pytest.approx(-VT_CA_MV, rel=1e-4)
    assert vm == pytest.approx(v0, rel=1e-3)
    assert vp == pytest.approx(v0, rel=1e-3)
    assert float(ghk_ca_driving_mV(70.0, ca_i_uM, ca_o_mM)) < 0.0
    assert float(ghk_ca_driving_mV(70.0, ca_i_uM, ca_o_mM)) > -1.0
    assert float(ghk_ca_driving_mV(e_nernst + 20.0, ca_i_uM, ca_o_mM)) > 0.0


def test_slo2_free_hyperpolarizes_rest_and_adds_plus70_outward_current():
    p = _params()
    # Keep leak + NCA so rest is depolarized without SLO2_FREE
    g = jnp.zeros_like(p.conductances_nS).at[14].set(0.08).at[16].set(0.15)
    p = p._replace(conductances_nS=g, leak_reversal_mV=jnp.asarray(-40.0))
    rest_ko = float(settle_rest_slo2_ghk(p, _zero_slo2(), duration_ms=1000.0))
    slo2 = Slo2FreeParams(jnp.asarray(1.0), jnp.asarray(-35.0), jnp.asarray(15.0), jnp.asarray(20.0))
    rest_wt = float(settle_rest_slo2_ghk(p, slo2, duration_ms=1000.0))
    assert rest_ko - rest_wt > 15.0
    i_ko = float(clamp_step_current_density_slo2_ghk(p, _zero_slo2(), None, -60.0, 70.0, hold_ms=50.0, step_ms=200.0))
    i_wt = float(clamp_step_current_density_slo2_ghk(p, slo2, None, -60.0, 70.0, hold_ms=50.0, step_ms=200.0))
    expected_delta = 1.0 / (1.0 + math.exp(-(70.0 - (-35.0)) / 15.0)) * (70.0 - (-84.0)) / float(p.capacitance_pF)
    assert (i_wt - i_ko) == pytest.approx(expected_delta, rel=1e-3)


def test_ghk_eliminates_fake_outward_ca_current_at_plus70():
    p = _params()
    # Only EGL-19 active: under GHK with 5 mM Ca_o, +70 mV current must stay <= 0 (inward), not outward.
    g = jnp.zeros_like(p.conductances_nS).at[6].set(2.0)
    p = p._replace(conductances_nS=g)
    i70 = float(clamp_step_current_density_slo2_ghk(p, _zero_slo2(), None, -60.0, 70.0, hold_ms=50.0, step_ms=200.0))
    assert i70 <= 0.0
    assert i70 > -2.0


def test_cord_fitter_prior_counts_and_no_fixed_params():
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
    import fit_cord_slo2_ghk as fc

    for cls, expected in (("VA5", 68), ("VB6", 68), ("VD5", 68), ("CORD", 116)):
        pri, _ = fc.build(cls)
        assert len(pri) == expected
        assert not any(q.kind == "fixed" for q in pri)
        assert not any(q.name.endswith("calcium_reversal_mV") for q in pri)


def test_report_passing_respects_penalty_limit_and_all_classes_ok():
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
    import report_h3_fit as rep

    c_ok = {"response": {"chi2": 20.0, "chi2_limit": 30.14, "penalty_limit": 60.0, "all_classes_ok": 1}}
    c_bad_cls = {"response": {"chi2": 20.0, "chi2_limit": 30.14, "penalty_limit": 60.0, "all_classes_ok": 0}}
    assert rep.passing("CORD", c_ok, 35.0) is True
    assert rep.passing("CORD", c_ok, 65.0) is False
    assert rep.passing("CORD", c_bad_cls, 10.0) is False


def test_single_pass_kinetics_matches_reference_loop():
    import numpy as np
    from r_elegans.brain.single_compartment import KINETIC_FAMILIES, KineticTweaks, _FAMILY_GATES, _FAMILY_REFERENCE_MV
    from r_elegans.brain.single_compartment_slo2_ghk import _gate_core_ghk, _gate_targets_and_taus_ghk

    rng = np.random.default_rng(7)
    sh = jnp.asarray(rng.normal(0.0, 10.0, len(KINETIC_FAMILIES)))
    sl = jnp.asarray(np.exp(rng.normal(0.0, 0.1, len(KINETIC_FAMILIES))))
    ta = jnp.asarray(np.exp(rng.normal(0.0, 0.3, len(KINETIC_FAMILIES))))
    kin = KineticTweaks(sh, sl, ta)
    v = jnp.asarray(-32.5)
    ca = jnp.asarray(0.42)
    gates = jnp.asarray(rng.uniform(0.05, 0.95, 35))

    t_fast, tau_fast = _gate_targets_and_taus_ghk(v, ca, gates, kin)
    t_ref, tau_ref = _gate_core_ghk(v, ca, gates)
    for i, fam in enumerate(KINETIC_FAMILIES):
        ref = _FAMILY_REFERENCE_MV[fam]
        v_eff = ref + (v - sh[i] - ref) / sl[i]
        t_f, tau_f = _gate_core_ghk(v_eff, ca, gates)
        idx = jnp.asarray(_FAMILY_GATES[fam])
        t_ref = t_ref.at[idx].set(t_f[idx])
        tau_ref = tau_ref.at[idx].set(tau_f[idx] * ta[i])
    assert np.allclose(np.asarray(t_fast), np.asarray(t_ref), rtol=1e-6, atol=1e-7)
    assert np.allclose(np.asarray(tau_fast), np.asarray(tau_ref), rtol=1e-6, atol=1e-7)



