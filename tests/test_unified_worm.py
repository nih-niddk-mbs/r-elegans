"""Unit tests for the single UnifiedNeuromodWorm combining all 5 validated skill circuits."""

import jax
import jax.numpy as jnp
import numpy as np

jax.config.update("jax_enable_x64", True)


def test_unified_worm_smoke_and_causal_modulators():
    import sys
    import os
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts"))
    import fit_core_h31 as fc
    from r_elegans.body.embodied_sensory import ChemicalBathSchedule
    from r_elegans.body.h31_worm import build_worm_static_assets
    from r_elegans.body.unified_worm import (
        NeuromodConfig,
        build_unified_params_from_z,
        rollout_unified_worm,
    )
    from r_elegans.brain.conductance_network_h31 import H31NetworkConfig, build_h31_network_from_core_sample

    c_pri, _ = fc.build("CORE")
    base_net, _ = build_h31_network_from_core_sample({p.name: p.center for p in c_pri}, H31NetworkConfig())
    ast = build_worm_static_assets(base_net, medium="agar", proprio_mode="boyle2012")
    up = build_unified_params_from_z(
        np.zeros(68), np.zeros(67), np.zeros(63), np.zeros(63)
    )
    assert up.z_forage.shape == (72,) and up.z_escape.shape == (72,)

    w = ChemicalBathSchedule(
        times_s=jnp.asarray([0.0, 0.4, 0.8], dtype=jnp.float64),
        concentration_um=jnp.asarray([
            [5.0, 0.0, 50000.0],
            [0.0, 0.0, 250000.0],
            [5.0, 0.0, 50000.0],
        ], dtype=jnp.float64),
    )
    nm = NeuromodConfig(omega_hold_s=0.4, tau_esc_on_s=0.05, tau_esc_off_s=0.05)
    out = jax.jit(
        lambda: rollout_unified_worm(up, ast, w, neuromod=nm, dt_s=0.04, n_steps=40, brain_substeps=5, stride=2)
    )()
    assert out["angles"].shape == (20, 11)
    assert float(jnp.max(out["m_esc"])) > 0.50
    assert float(jnp.max(out["m_omega"])) > 0.30
    assert np.all(np.isfinite(np.asarray(out["pos"])))

    out_ab = jax.jit(
        lambda: rollout_unified_worm(
            up, ast, w, neuromod=nm, dt_s=0.04, n_steps=40, brain_substeps=5, stride=2,
            ablate_escape=True, ablate_omega=True,
        )
    )()
    assert float(jnp.max(out_ab["m_esc"])) == 0.0
    assert float(jnp.max(out_ab["m_omega"])) == 0.0


def test_unified_transition_scorer_compile():
    import os
    import sys
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts"))
    import fit_core_h31 as fc
    from r_elegans.body.embodied_sensory import ChemicalBathSchedule
    from r_elegans.body.h31_worm import build_worm_static_assets
    from r_elegans.body.unified_worm import NeuromodConfig, build_unified_params_from_z
    from r_elegans.brain.conductance_network_h31 import H31NetworkConfig, build_h31_network_from_core_sample
    from train_unified_worm import score_unified_transition_jax

    c_pri, _ = fc.build("CORE")
    base_net, _ = build_h31_network_from_core_sample({p.name: p.center for p in c_pri}, H31NetworkConfig())
    ast = build_worm_static_assets(base_net, medium="agar", proprio_mode="boyle2012")
    up = build_unified_params_from_z(np.zeros(68), np.zeros(67), np.zeros(63), np.zeros(63))
    w = ChemicalBathSchedule(
        times_s=jnp.asarray([0.0, 0.2, 5.0, 10.0], dtype=jnp.float64),
        concentration_um=jnp.asarray([
            [0.0, 0.0, 50000.0],
            [5.0, 0.0, 50000.0],
            [0.0, 0.0, 250000.0],
            [5.0, 0.0, 50000.0],
        ], dtype=jnp.float64),
    )
    nm = NeuromodConfig()
    le, me = jax.jit(
        lambda zs: score_unified_transition_jax(
            zs, up, ast, w, nm, stage="escape", dt_s=0.04, n_steps=500, brain_substeps=5, stride=5,
        )
    )(jnp.zeros((67,), dtype=jnp.float64))
    assert np.isfinite(float(le)) and "esc_fwd" in me and "post_fwd" in me
    lo, mo = jax.jit(
        lambda zs: score_unified_transition_jax(
            zs, up, ast, w, nm, stage="omega", dt_s=0.04, n_steps=500, brain_substeps=5, stride=5,
        )
    )(jnp.zeros((63,), dtype=jnp.float64))
    assert np.isfinite(float(lo)) and "omega_deg" in mo and "peak_head" in mo


def test_unified_tier1_sensory_modalities():
    import os
    import sys
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts"))
    import fit_core_h31 as fc
    from r_elegans.body.embodied_sensory import ChemicalBathSchedule
    from r_elegans.body.h31_worm import build_worm_static_assets
    from r_elegans.body.unified_worm import NeuromodConfig, Tier1World, build_unified_params_from_z, rollout_unified_worm
    from r_elegans.brain.conductance_network_h31 import H31NetworkConfig, build_h31_network_from_core_sample

    c_pri, _ = fc.build("CORE")
    base_net, _ = build_h31_network_from_core_sample({p.name: p.center for p in c_pri}, H31NetworkConfig())
    ast = build_worm_static_assets(base_net, medium="agar", proprio_mode="boyle2012")
    up = build_unified_params_from_z(np.zeros(68), np.zeros(67), np.zeros(63), np.zeros(63))
    w = ChemicalBathSchedule(times_s=jnp.array([0.0, 0.2]), concentration_um=jnp.array([[0., 0., 50000.], [5., 0., 50000.]]))
    t1 = Tier1World(
        times_s=jnp.array([0.0, 0.4, 0.8]),
        co2_pct=jnp.array([0.0, 5.0, 0.0]),
        o2_pct=jnp.array([21.0, 21.0, 21.0]),
        touch_ant=jnp.array([0.0, 0.0, 0.0]),
        touch_post=jnp.array([0.0, 0.0, 0.0]),
    )
    nm = NeuromodConfig(tau_esc_on_s=0.05, tau_esc_off_s=0.05)
    r_on = jax.jit(lambda: rollout_unified_worm(up, ast, w, neuromod=nm, dt_s=0.04, n_steps=30, brain_substeps=5, stride=2, tier1_world=t1))()
    r_ab = jax.jit(lambda: rollout_unified_worm(up, ast, w, neuromod=nm, dt_s=0.04, n_steps=30, brain_substeps=5, stride=2, tier1_world=t1, ablate_aero=True))()
    assert float(jnp.max(r_on["m_esc"])) > 0.50
    assert float(jnp.max(r_ab["m_esc"])) < 0.01


def test_unified_tier2_internal_states():
    import os
    import sys
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts"))
    import fit_core_h31 as fc
    from r_elegans.body.embodied_sensory import ChemicalBathSchedule
    from r_elegans.body.h31_worm import build_worm_static_assets
    from r_elegans.body.unified_worm import NeuromodConfig, Tier2Config, build_unified_params_from_z, rollout_unified_worm
    from r_elegans.brain.conductance_network_h31 import H31NetworkConfig, build_h31_network_from_core_sample

    c_pri, _ = fc.build("CORE")
    base_net, _ = build_h31_network_from_core_sample({p.name: p.center for p in c_pri}, H31NetworkConfig())
    ast = build_worm_static_assets(base_net, medium="agar", proprio_mode="boyle2012")
    up = build_unified_params_from_z(np.zeros(68), np.zeros(67), np.zeros(63), np.zeros(63))
    w = ChemicalBathSchedule(times_s=jnp.array([0.0, 0.2]), concentration_um=jnp.array([[0., 0., 50000.], [5., 0., 50000.]]))
    t2 = Tier2Config(food_present=1.0, sleep_drive=1.0, dmp_enabled=True, dmp_period_s=1.0, dmp_exp_width_s=0.3, feeding_enabled=True)
    r = jax.jit(lambda: rollout_unified_worm(up, ast, w, neuromod=NeuromodConfig(), dt_s=0.04, n_steps=40, brain_substeps=5, stride=2, tier2_config=t2))()
    assert float(jnp.max(r["m_dwell"])) > 0.50
    assert float(jnp.max(r["m_sleep"])) > 0.50
    assert float(jnp.max(r["dmp_exp"])) == 1.0
    assert float(jnp.max(r["pharynx_act"])) > 0.10


def test_unified_tier3_plasticity():
    import os
    import sys
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts"))
    import fit_core_h31 as fc
    from r_elegans.body.embodied_sensory import ChemicalBathSchedule
    from r_elegans.body.h31_worm import build_worm_static_assets
    from r_elegans.body.unified_worm import NeuromodConfig, Tier1World, Tier3Config, build_unified_params_from_z, rollout_unified_worm
    from r_elegans.brain.conductance_network_h31 import H31NetworkConfig, build_h31_network_from_core_sample

    c_pri, _ = fc.build("CORE")
    base_net, _ = build_h31_network_from_core_sample({p.name: p.center for p in c_pri}, H31NetworkConfig())
    ast = build_worm_static_assets(base_net, medium="agar", proprio_mode="boyle2012")
    up = build_unified_params_from_z(np.zeros(68), np.zeros(67), np.zeros(63), np.zeros(63))
    w = ChemicalBathSchedule(times_s=jnp.array([0.0, 0.2]), concentration_um=jnp.array([[0., 0., 50000.], [5., 0., 50000.]]))
    t1 = Tier1World(
        times_s=jnp.array([0.0]),
        co2_pct=jnp.array([5.0]),
        o2_pct=jnp.array([21.0]),
        touch_ant=jnp.array([0.0]),
        touch_post=jnp.array([0.0]),
    )
    t3 = Tier3Config(
        adapt_enabled=True, adapt_strength=0.90, tau_adapt_s=0.3,
        assoc_enabled=True, assoc_cs_present=1.0, assoc_us_aversive=1.0,
        assoc_cond_end_s=0.8, assoc_test_start_s=0.8, tau_assoc_learn_s=0.2,
    )
    r_on = jax.jit(lambda: rollout_unified_worm(up, ast, w, neuromod=NeuromodConfig(), dt_s=0.04, n_steps=40, brain_substeps=5, stride=2, tier1_world=t1, tier3_config=t3))()
    r_ab = jax.jit(lambda: rollout_unified_worm(up, ast, w, neuromod=NeuromodConfig(), dt_s=0.04, n_steps=40, brain_substeps=5, stride=2, tier1_world=t1, tier3_config=t3, ablate_adaptation=True, ablate_learning=True))()
    assert float(jnp.max(r_on["m_adapt"])) > 0.50
    assert float(jnp.max(r_ab["m_adapt"])) == 0.0
    assert float(jnp.max(r_on["m_assoc"])) > 0.50
    assert float(jnp.max(r_ab["m_assoc"])) == 0.0
