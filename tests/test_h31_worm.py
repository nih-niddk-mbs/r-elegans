import sys
from pathlib import Path

import numpy as np
import pytest

jnp = pytest.importorskip("jax.numpy")

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))


def test_h31_bridge_v3_interneuron_split_and_per_cell_release_threshold():
    import fit_core_h31 as fc
    from r_elegans.brain.conductance_network import MembraneConductanceInput
    from r_elegans.brain.conductance_network_h31 import (
        H31NetworkConfig,
        advance_h31_network,
        build_h31_network_from_core_sample,
        initial_h31_network_state,
    )

    pri, _ = fc.build("CORE")
    base = {p.name: p.center for p in pri}
    cfg = H31NetworkConfig()
    assert cfg.chemical_unit_nS == 0.035
    assert cfg.gap_unit_nS == 0.012
    assert cfg.release_offset_mV == 20.0
    assert cfg.release_slope_mV == 4.0

    net, meta = build_h31_network_from_core_sample(base, cfg)
    assert meta["archetype_counts"]["AVA"] == 10
    assert meta["bias_pA"] == 0.0
    assert meta["chemical_unit_nS"] == 0.035 and meta["gap_unit_nS"] == 0.012
    diff = np.asarray(net.release_threshold_mV) - np.asarray(net.initial_voltage_mV)
    assert np.allclose(diff, cfg.release_offset_mV, atol=1e-6)

    st0 = initial_h31_network_state(net, cfg)
    st_zero = advance_h31_network(st0, net, 0.004, 10, cfg)
    g_in = jnp.zeros((302,), dtype=jnp.float64).at[0].set(0.5)
    mem = MembraneConductanceInput(g_in, jnp.zeros((302,), dtype=jnp.float64))
    st_dep = advance_h31_network(st0, net, 0.004, 10, cfg, membrane_input=mem)
    assert float(np.asarray(st_dep.voltage_mV)[0] - np.asarray(st_zero.voltage_mV)[0]) > 1.0


def test_h31_worm_v2_63_priors_controls_and_fenyves_preservation():
    import jax
    import fit_core_h31 as fc
    from train_h31_stage2_control import make_sensory_h12_worlds
    from r_elegans.body.h31_worm import (
        apply_circuit_params,
        build_worm_static_assets,
        circuit_priors,
        decode_circuit_z,
        rollout_h31_worm,
    )
    from r_elegans.brain.conductance_network_h31 import H31NetworkConfig, build_h31_network_from_core_sample
    from r_elegans.brain.edge_polarity import load_edge_polarity

    priors = circuit_priors()
    assert len(priors) == 63
    assert not any(p.kind == "fixed" for p in priors)

    c_pri, _ = fc.build("CORE")
    base_core = {p.name: p.center for p in c_pri}
    base_net, _ = build_h31_network_from_core_sample(base_core, H31NetworkConfig())
    assets = build_worm_static_assets(base_net)
    assert assets.avb_indices.shape == (2,)
    assert assets.rib_indices.shape == (2,)
    assert assets.smdv_indices.shape == (2,)

    # Verify zero signed Fenyves edges change under arbitrary smd_cross_rev_mV
    z_rand = jnp.full((63,), 1.5, dtype=jnp.float64)
    vals_rand = decode_circuit_z(z_rand, priors)
    net_mod, *_ = apply_circuit_params(vals_rand, assets)
    pol = load_edge_polarity()["sign"]
    signed_mask = pol != 0
    assert np.allclose(
        np.asarray(net_mod.synapse_reversal_mV)[signed_mask],
        np.asarray(base_net.synapse_reversal_mV)[signed_mask],
        atol=1e-12,
    )

    vals = decode_circuit_z(jnp.zeros((63,), dtype=jnp.float64), priors)
    world_a, world_b = make_sensory_h12_worlds(varied=False)

    ang_a, pos_a, head_a = rollout_h31_worm(vals, assets, world_a, dt_s=0.004, n_steps=20, brain_substeps=10, stride=5)
    assert ang_a.shape == (4, 11) and pos_a.shape == (4, 2) and head_a.shape == (4,)
    assert np.isfinite(np.asarray(ang_a)).all()

    # Sensory-blocked Trial A must equal Trial B identically
    ang_sb, _, _ = rollout_h31_worm(vals, assets, world_a, dt_s=0.004, n_steps=20, brain_substeps=10, stride=5, zero_chemical=True)
    ang_b, _, _ = rollout_h31_worm(vals, assets, world_b, dt_s=0.004, n_steps=20, brain_substeps=10, stride=5, zero_chemical=True)
    assert np.allclose(np.asarray(ang_sb), np.asarray(ang_b), atol=1e-12)

    # Held-voltage control remains finite
    ang_hv, _, _ = rollout_h31_worm(vals, assets, world_a, dt_s=0.004, n_steps=20, brain_substeps=10, stride=5, hold_voltage=True)
    assert np.isfinite(np.asarray(ang_hv)).all()

    # Batched jax.vmap over 2 candidates works cleanly
    zs = jnp.stack([jnp.zeros((63,), dtype=jnp.float64), jnp.full((63,), 0.1, dtype=jnp.float64)], axis=0)
    batched = jax.jit(jax.vmap(lambda z: rollout_h31_worm(decode_circuit_z(z, priors), assets, world_a, dt_s=0.004, n_steps=20, brain_substeps=10, stride=5)))
    b_ang, _, _ = batched(zs)
    assert b_ang.shape == (2, 4, 11) and np.isfinite(np.asarray(b_ang)).all()


def test_phaseA_and_phaseB_scoring_and_anti_curl_cycle_counter():
    import jax
    import fit_core_h31 as fc
    from train_h31_stage2_control import make_command_schedule, make_sensory_h12_worlds, score_stage2_jax
    from train_h31_swim_stage1b import make_drive_current, make_neutral_world, score_stage1b_jax, window_wave_metrics
    from r_elegans.body.h31_worm import build_worm_static_assets, circuit_priors
    from r_elegans.brain.conductance_network_h31 import H31NetworkConfig, build_h31_network_from_core_sample

    # 1. Pure synthetic unit check of anti-curl cycle counter & traveling-wave detector
    sample_dt = 0.02
    t = jnp.arange(300, dtype=jnp.float64) * sample_dt  # 6 s
    j_pos = jnp.linspace(0.0, 1.0, 11)  # 0=tail, 1=head
    # True 1.5 Hz head->tail traveling wave (9 cycles in 6 s): head leads tail
    wave_ang = 0.25 * jnp.sin(2.0 * np.pi * (1.5 * t[:, None] + 0.8 * j_pos[None, :]))
    # Single slow monotonic C-curl (0.60 rad range, < 1 cycle!)
    curl_ang = 0.30 * jnp.tanh((t[:, None] - 3.0) / 1.0) * jnp.ones((1, 11))
    zeros_pos = jnp.zeros((300, 2))
    zeros_h = jnp.zeros((300,))
    zeros_cv = jnp.zeros((300, 37))
    zeros_hv = jnp.zeros((300, 10))
    zeros_dv = jnp.zeros((300, 11))

    m_wave = window_wave_metrics(wave_ang, zeros_pos, zeros_h, zeros_cv, zeros_hv, zeros_dv, 0, 300, sample_dt)
    m_curl = window_wave_metrics(curl_ang, zeros_pos, zeros_h, zeros_cv, zeros_hv, zeros_dv, 0, 300, sample_dt)
    assert float(m_wave["min_cyc"]) > 7.5 and float(m_wave["wave_fwd"]) > 0.3
    assert float(m_curl["min_cyc"]) < 0.7 and abs(float(m_curl["wave_fwd"])) < 0.05

    # 2. Micro-rollout compile & finite check for both Phase A and Phase B
    c_pri, _ = fc.build("CORE")
    base_core = {p.name: p.center for p in c_pri}
    base_net, _ = build_h31_network_from_core_sample(base_core, H31NetworkConfig())
    assets = build_worm_static_assets(base_net)
    priors = circuit_priors()
    world = make_neutral_world()
    drive_cur = make_drive_current(assets, "avb_rib", 10.0, 5.0)

    # Phase A micro-rollout (n_steps=2500 -> 10 s; wait: i8=400 -> use n_steps=2200 -> 8.8 s, stride=5 -> 440 samples)
    z0 = jnp.zeros((63,), dtype=jnp.float64)
    lA, mA = jax.jit(lambda z: score_stage1b_jax(z, assets, priors, world, drive_cur, dt_s=0.004, n_steps=2200, brain_substeps=5, stride=5))(z0)
    assert np.isfinite(float(lA))

    # Phase B schedule shape check (full 24 s schedule built cleanly)
    wa, wb = make_sensory_h12_worlds(varied=False)
    sa, sb = make_command_schedule(assets, "avb_rib", 10.0, 5.0, 1200, 0.02, varied=False)
    assert sa.shape == (1200, 302) and sb.shape == (1200, 302)
    assert float(sa[0].sum()) == 0.0 and float(sa[200].sum()) > 0.0 and float(sa[700].sum()) == 0.0 and float(sa[900].sum()) > 0.0


def test_locked_swim_loss_rejects_fast_buzz_and_subharmonic_mismatch():
    from train_h31_paired_onoff import locked_window_swim_loss, make_paired_sensory_worlds, score_paired_onoff_jax
    from train_h31_swim_stage1b import window_wave_metrics
    import jax, fit_core_h31 as fc
    from r_elegans.body.h31_worm import build_worm_static_assets, circuit_priors
    from r_elegans.brain.conductance_network_h31 import H31NetworkConfig, build_h31_network_from_core_sample

    # Synthetic 3.75 s window at 50 Hz (188 samples): compare 1:1 locked 1.6 Hz wave vs 6.4 Hz buzz vs 5.3/1.5 Hz mismatch
    sample_dt = 0.02
    t = jnp.arange(188, dtype=jnp.float64) * sample_dt
    j_pos = jnp.linspace(0.0, 1.0, 11)
    good = 0.25 * jnp.sin(2.0 * np.pi * (1.6 * t[:, None] + 0.8 * j_pos[None, :]))
    buzz = 0.25 * jnp.sin(2.0 * np.pi * (6.4 * t[:, None] + 0.8 * j_pos[None, :]))
    mismatch = jnp.concatenate(
        [
            0.25 * jnp.sin(2.0 * np.pi * 1.5 * t[:, None]) * jnp.ones((1, 7)),
            0.25 * jnp.sin(2.0 * np.pi * 5.0 * t[:, None]) * jnp.ones((1, 4)),
        ],
        axis=1,
    )
    zpos = jnp.zeros((188, 2))
    zh = jnp.zeros((188,))
    zcv = jnp.zeros((188, 37))
    zhv = jnp.zeros((188, 10))
    zdv = jnp.zeros((188, 11))

    l_good = float(locked_window_swim_loss(window_wave_metrics(good, zpos, zh, zcv, zhv, zdv, 0, 188, sample_dt), 3.75))
    l_buzz = float(locked_window_swim_loss(window_wave_metrics(buzz, zpos, zh, zcv, zhv, zdv, 0, 188, sample_dt), 3.75))
    l_mis = float(locked_window_swim_loss(window_wave_metrics(mismatch, zpos, zh, zcv, zhv, zdv, 0, 188, sample_dt), 3.75))
    assert l_buzz > l_good + 30.0
    assert l_mis > l_good + 20.0

    # Fast JAX compile check of paired ON/OFF trainer
    c_pri, _ = fc.build("CORE")
    base_net, _ = build_h31_network_from_core_sample({p.name: p.center for p in c_pri}, H31NetworkConfig())
    assets = build_worm_static_assets(base_net)
    priors = circuit_priors()
    won, woff = make_paired_sensory_worlds()
    l0, m0 = jax.jit(
        lambda z: score_paired_onoff_jax(
            z, assets, priors, won, woff, None, None,
            dt_s=0.04, n_steps_on=250, n_steps_off=150, brain_substeps=10, stride=5,
        )
    )(jnp.zeros((63,), dtype=jnp.float64))
    assert np.isfinite(float(l0))


def test_s2_propulsion_trainer_unlock_wave_and_compile():
    import jax
    import fit_core_h31 as fc
    from train_h31_s2_propulsion import boost_stroke_params, make_compact_h12_worlds, score_s2_propulsion_jax, unlock_wave_params
    from r_elegans.body.h31_worm import build_worm_static_assets, circuit_priors
    from r_elegans.brain.conductance_network_h31 import H31NetworkConfig, build_h31_network_from_core_sample

    priors = circuit_priors()
    x_corner = np.full(63, -3.3, dtype=np.float64)
    x_un = unlock_wave_params(x_corner, priors)
    x_bs = boost_stroke_params(np.zeros(63, dtype=np.float64), priors)
    idx = {p.name: i for i, p in enumerate(priors)}
    assert x_un[idx["b_bend_gain_VB_nS"]] == 0.6
    assert x_un[idx["smdd_bend_gain_nS"]] == 0.5
    assert x_un[idx["chem_sens_to_inter"]] == -3.3  # sensory routing untouched
    assert x_bs[idx["nmj_gain_DB"]] == 0.8 and x_bs[idx["chem_sens_to_inter"]] == 0.0

    c_pri, _ = fc.build("CORE")
    base_net, _ = build_h31_network_from_core_sample({p.name: p.center for p in c_pri}, H31NetworkConfig())
    assets = build_worm_static_assets(base_net)
    wa, wb = make_compact_h12_worlds()
    l0, m0 = jax.jit(
        lambda z: score_s2_propulsion_jax(
            z, assets, priors, wa, wb,
            dt_s=0.04, n_steps_a=500, n_steps_b=200, brain_substeps=10, stride=5,
        )
    )(jnp.zeros((63,), dtype=jnp.float64))
    assert np.isfinite(float(l0))


def test_tonic_rms_h12_floor_medium_and_anti_transient():
    import jax
    import fit_core_h31 as fc
    from r_elegans.body.h31_worm import build_worm_static_assets, circuit_priors, decode_circuit_z, rollout_h31_worm
    from r_elegans.brain.conductance_network_h31 import H31NetworkConfig, build_h31_network_from_core_sample
    from train_h31_tonic_rms_h12 import (
        MEDIUM_SPECS,
        _sustained_window_loss,
        make_tonic_h12_worlds,
        score_tonic_rms_h12_jax,
        window_rms_wave_metrics,
    )

    # 1. Sustained periodic sine wave vs single decaying onset transient of identical max-min
    sample_dt = 0.02
    t = jnp.arange(200, dtype=jnp.float64) * sample_dt  # 4 s
    j_pos = jnp.linspace(0.0, 1.0, 11)
    sustained = 0.35 * jnp.sin(2.0 * np.pi * (1.5 * t[:, None] + 0.8 * j_pos[None, :]))
    transient = 0.70 * jnp.exp(-t[:, None] / 0.35) * jnp.sin(2.0 * np.pi * (1.5 * t[:, None] + 0.8 * j_pos[None, :]))
    zpos = jnp.zeros((200, 2))
    zh = jnp.zeros((200,))
    zcv = jnp.zeros((200, 37))
    zhv = jnp.zeros((200, 10))
    zdv = jnp.full((200, 11), 0.0)

    m_sus = window_rms_wave_metrics(sustained, zpos, zh, zcv, zhv, zdv, 0, 200, sample_dt)
    m_trn = window_rms_wave_metrics(transient, zpos, zh, zcv, zhv, zdv, 0, 200, sample_dt)
    assert float(m_sus["min_reg_rms"]) > 0.65  # ~0.70 rad peak-to-peak
    assert float(m_sus["min_reg_brms"]) > 0.65  # Parseval exact for 1.5 Hz sine
    assert float(m_trn["min_reg_rms"]) < 0.35  # decays sharply vs max-min!
    l_sus = float(_sustained_window_loss(m_sus, 4.0, MEDIUM_SPECS["agar"]))
    l_trn = float(_sustained_window_loss(m_trn, 4.0, MEDIUM_SPECS["agar"]))
    assert l_trn > l_sus + 15.0

    # Parseval band_rms must reject BOTH a 0.5-cycle slow ramp (which fools raw rms_p2p!) and a 6 Hz buzz
    ramp = 0.35 * jnp.tanh((t[:, None] - 2.0) / 0.25) * jnp.ones((1, 11))
    buzz = 0.35 * jnp.sin(2.0 * np.pi * (6.0 * t[:, None] + 0.8 * j_pos[None, :]))
    m_ramp = window_rms_wave_metrics(ramp, zpos, zh, zcv, zhv, zdv, 0, 200, sample_dt)
    m_buzz = window_rms_wave_metrics(buzz, zpos, zh, zcv, zhv, zdv, 0, 200, sample_dt)
    assert float(m_ramp["min_reg_rms"]) > 0.60  # raw rms fooled by step/ramp
    assert float(m_ramp["min_reg_brms"]) < 0.20  # Parseval band_rms rejects 0.5-cycle ramp
    assert float(m_buzz["min_reg_brms"]) < 0.05  # Parseval band_rms rejects 6 Hz buzz
    l_sus_b = float(_sustained_window_loss(m_sus, 4.0, MEDIUM_SPECS["agar"], scoring_mode="band_rms"))
    l_ramp_b = float(_sustained_window_loss(m_ramp, 4.0, MEDIUM_SPECS["agar"], scoring_mode="band_rms"))
    assert l_ramp_b > l_sus_b + 80.0

    # 2. Medium switch (agar vs liquid) + chemo_tonic_min=0.35/1.0 + JAX compile check
    c_pri, _ = fc.build("CORE")
    base_net, _ = build_h31_network_from_core_sample({p.name: p.center for p in c_pri}, H31NetworkConfig())
    ast_agar = build_worm_static_assets(base_net, medium="agar")
    ast_liq = build_worm_static_assets(base_net, medium="liquid")
    assert float(ast_agar.body_params.mechanics.perpendicular_drag / ast_agar.body_params.mechanics.parallel_drag) == pytest.approx(40.0)
    assert float(ast_liq.body_params.mechanics.perpendicular_drag / ast_liq.body_params.mechanics.parallel_drag) < 2.0

    priors = circuit_priors()
    wa, wb = make_tonic_h12_worlds()
    z0 = jnp.zeros((63,), dtype=jnp.float64)
    # Zero-chemical control remains identical under chemo_tonic_min=1.0
    vals = decode_circuit_z(z0, priors)
    a_sb, _, _ = rollout_h31_worm(vals, ast_agar, wa, dt_s=0.04, n_steps=20, brain_substeps=5, stride=5, zero_chemical=True, chemo_tonic_min=1.0)
    a_b, _, _ = rollout_h31_worm(vals, ast_agar, wb, dt_s=0.04, n_steps=20, brain_substeps=5, stride=5, zero_chemical=True, chemo_tonic_min=1.0)
    assert np.allclose(np.asarray(a_sb), np.asarray(a_b), atol=1e-12)

    for med, ast, tmin, smode in (
        ("agar", ast_agar, 0.35, "rms"),
        ("liquid", ast_liq, 1.0, "band_rms"),
    ):
        loss, m = jax.jit(
            lambda z, a=ast, md=med, tm=tmin, sm=smode: score_tonic_rms_h12_jax(
                z, a, priors, wa, wb,
                medium=md, chemo_tonic_min=tm, scoring_mode=sm,
                dt_s=0.04, n_steps_a=400, n_steps_b=125, brain_substeps=5, stride=5,
            )
        )(z0)
        assert np.isfinite(float(loss))
        assert "swim1b_rms" in m and "swim1b_brms" in m and "swim1b_fwd" in m and "decay_pen" in m


def test_avb_cpg_non_aliasing_wave_quad_and_compile():
    import jax
    import fit_core_h31 as fc
    from r_elegans.body.h31_worm import build_worm_static_assets, circuit_priors
    from r_elegans.brain.conductance_network_h31 import H31NetworkConfig, build_h31_network_from_core_sample
    from train_h31_avb_cpg import make_avb_onoff_schedules, quadrature_wave_fwd, score_avb_cpg_jax
    from train_h31_swim_stage1b import make_neutral_world

    # 1. Verify quadrature_wave_fwd cannot phase-alias at 2.4 Hz (where lag=0.22s aliased backward waves positive!)
    sample_dt = 0.02
    t = jnp.arange(200, dtype=jnp.float64) * sample_dt  # 4 s
    j_pos = jnp.linspace(0.0, 1.0, 11)
    for freq in (1.5, 2.4):
        fwd = 0.35 * jnp.sin(2.0 * np.pi * (freq * t[:, None] + 0.8 * j_pos[None, :]))
        bwd = 0.35 * jnp.sin(2.0 * np.pi * (freq * t[:, None] - 0.8 * j_pos[None, :]))
        assert float(quadrature_wave_fwd(fwd, 0, 200, sample_dt)) > 0.85
        assert float(quadrature_wave_fwd(bwd, 0, 200, sample_dt)) < -0.85

    standing = 0.35 * jnp.sin(2.0 * np.pi * 1.5 * t[:, None]) * jnp.ones((1, 11))
    buzz_bwd = 0.35 * jnp.sin(2.0 * np.pi * (6.0 * t[:, None] - 0.8 * j_pos[None, :]))
    assert abs(float(quadrature_wave_fwd(standing, 0, 200, sample_dt))) < 0.05
    assert abs(float(quadrature_wave_fwd(buzz_bwd, 0, 200, sample_dt))) < 0.05

    # 2. Fast JAX compile check on agar & liquid
    c_pri, _ = fc.build("CORE")
    base_net, _ = build_h31_network_from_core_sample({p.name: p.center for p in c_pri}, H31NetworkConfig())
    priors = circuit_priors()
    world = make_neutral_world()
    z0 = jnp.zeros((63,), dtype=jnp.float64)
    for med in ("agar", "liquid"):
        ast = build_worm_static_assets(base_net, medium=med)
        sa, sb = make_avb_onoff_schedules(ast, n_chunks_a=55, n_chunks_b=18, sample_dt=0.20)
        loss, m = jax.jit(
            lambda z, a=ast, md=med, s_a=sa, s_b=sb: score_avb_cpg_jax(
                z, a, priors, world, s_a, s_b,
                medium=md, dt_s=0.04, n_steps_a=275, n_steps_b=90, brain_substeps=5, stride=5,
            )
        )(z0)
        assert np.isfinite(float(loss))
        assert "on_wquad" in m and "stop_rng" in m and "off_rng" in m


def test_boyle2012_proprio_mode_adj_wquad_and_h12_compile():
    import jax
    import fit_core_h31 as fc
    from r_elegans.body.h31_worm import build_worm_static_assets, circuit_priors
    from r_elegans.brain.conductance_network_h31 import H31NetworkConfig, build_h31_network_from_core_sample
    from train_h31_boyle_h12 import (
        adjacent_quadrature_wave_fwd,
        make_avb_pvc_h12_schedules,
        make_boyle_init_z,
        score_boyle_h12_jax,
    )
    from train_h31_swim_stage1b import make_neutral_world
    from train_h31_tonic_rms_h12 import make_tonic_h12_worlds

    # 1. Verify adjacent_quadrature_wave_fwd is positive across 0.7..1.6 waves/BL and negative for backward waves
    sample_dt = 0.02
    t = jnp.arange(200, dtype=jnp.float64) * sample_dt
    j_pos = jnp.linspace(0.0, 1.0, 11)
    for freq, waves in ((1.3, 0.8), (1.3, 1.4), (2.4, 1.1)):
        fwd = 0.35 * jnp.sin(2.0 * np.pi * (freq * t[:, None] + waves * j_pos[None, :]))
        bwd = 0.35 * jnp.sin(2.0 * np.pi * (freq * t[:, None] - waves * j_pos[None, :]))
        assert float(adjacent_quadrature_wave_fwd(fwd, 0, 200, sample_dt)) > 0.65
        assert float(adjacent_quadrature_wave_fwd(bwd, 0, 200, sample_dt)) < -0.65

    # 2. Verify boyle2012 vs legacy proprio_mode assets & fast JAX compile for both command and sensory
    c_pri, _ = fc.build("CORE")
    base_net, _ = build_h31_network_from_core_sample({p.name: p.center for p in c_pri}, H31NetworkConfig())
    ast_leg = build_worm_static_assets(base_net, medium="agar", proprio_mode="legacy")
    ast_boy = build_worm_static_assets(base_net, medium="agar", proprio_mode="boyle2012")
    assert ast_leg.proprio_curv_sign == 1.0 and ast_boy.proprio_curv_sign == -1.0
    assert ast_boy.pvc_indices.shape == (2,)
    assert not np.allclose(np.asarray(ast_leg.sensory_maps.b_receptive_weights), np.asarray(ast_boy.sensory_maps.b_receptive_weights))

    priors = circuit_priors()
    z_cmd = jnp.asarray(make_boyle_init_z(priors, control_mode="command"), dtype=jnp.float64)
    z_sen = jnp.asarray(make_boyle_init_z(priors, control_mode="sensory"), dtype=jnp.float64)
    assert z_cmd.shape == (63,) and np.all(np.abs(np.asarray(z_cmd)) <= 3.21)

    wn = make_neutral_world()
    sa, sb = make_avb_pvc_h12_schedules(ast_boy, n_chunks_a=80, n_chunks_b=25, sample_dt=0.20)
    l_cmd, m_cmd = jax.jit(
        lambda z: score_boyle_h12_jax(
            z, ast_boy, priors, wn, wn, sa, sb,
            medium="agar", dt_s=0.04, n_steps_a=400, n_steps_b=125, brain_substeps=5, stride=5,
        )
    )(z_cmd)
    assert np.isfinite(float(l_cmd)) and "swim1_wquad" in m_cmd

    wa, wb = make_tonic_h12_worlds()
    l_sen, m_sen = jax.jit(
        lambda z: score_boyle_h12_jax(
            z, ast_boy, priors, wa, wb, None, None,
            medium="agar", chemo_tonic_min=0.50, dt_s=0.04, n_steps_a=400, n_steps_b=125, brain_substeps=5, stride=5,
        )
    )(z_sen)
    assert np.isfinite(float(l_sen)) and "swim1b_fwd" in m_sen



def test_chemo_bridge_init_freeze_motor_and_10s_nocue():
    import jax
    import fit_core_h31 as fc
    from r_elegans.body.h31_worm import build_worm_static_assets, circuit_priors
    from r_elegans.brain.conductance_network_h31 import H31NetworkConfig, build_h31_network_from_core_sample
    from train_h31_boyle_h12 import (
        UPSTREAM_CHEMO_ROUTING_PARAMS,
        apply_chemo_bridge_init,
        make_boyle_init_z,
        score_boyle_h12_jax,
    )
    from train_h31_tonic_rms_h12 import make_tonic_h12_worlds

    priors = circuit_priors()
    idx = {p.name: i for i, p in enumerate(priors)}
    assert len(UPSTREAM_CHEMO_ROUTING_PARAMS) == 17
    assert all(nm in idx for nm in UPSTREAM_CHEMO_ROUTING_PARAMS)

    # Simulate G0A parent with deaf rel_off_sensory (+3.44) and chem_global (+0.2)
    z_g0a = make_boyle_init_z(priors, control_mode="command")
    z_g0a[idx["rel_off_sensory"]] = 3.44
    z_g0a[idx["chem_global"]] = 0.2
    z_g0a[idx["chem_B_to_D"]] = 0.5
    z_bridge = apply_chemo_bridge_init(z_g0a, priors)

    # Deaf sensory reset, gap_sens_inter lowered to prevent latch, chem_B_to_D compensated by +(0.2 - (-1.0))=+1.2
    assert abs(z_bridge[idx["rel_off_sensory"]] - 1.5) < 1e-9
    assert abs(z_bridge[idx["gap_sens_inter"]] - (-1.5)) < 1e-9
    assert abs(z_bridge[idx["chem_global"]] - (-1.0)) < 1e-9
    assert abs(z_bridge[idx["chem_B_to_D"]] - 1.7) < 1e-9
    # All 46 frozen motor-CPG params untouched identically
    active_set = set(UPSTREAM_CHEMO_ROUTING_PARAMS)
    for p in priors:
        if p.name not in active_set:
            assert z_bridge[idx[p.name]] == z_g0a[idx[p.name]], f"frozen param {p.name} was modified"

    # Verify 10 s No-Cue (n_steps_b = 250 in coarse dt=0.04s -> 10.0s) compiles and scores finite
    c_pri, _ = fc.build("CORE")
    base_net, _ = build_h31_network_from_core_sample({p.name: p.center for p in c_pri}, H31NetworkConfig())
    ast_boy = build_worm_static_assets(base_net, medium="agar", proprio_mode="boyle2012")
    wa, wb = make_tonic_h12_worlds()
    l_10s, m_10s = jax.jit(
        lambda z: score_boyle_h12_jax(
            z, ast_boy, priors, wa, wb, None, None,
            medium="agar", chemo_tonic_min=0.50, dt_s=0.04, n_steps_a=400, n_steps_b=250, brain_substeps=5, stride=5,
        )
    )(jnp.asarray(z_bridge, dtype=jnp.float64))
    assert np.isfinite(float(l_10s)) and np.isfinite(float(m_10s["nocue_rng"]))



def test_h31_movie_rollout_parity_and_render_smoke(tmp_path):
    import jax
    import fit_core_h31 as fc
    from r_elegans.body.h31_worm import (
        build_worm_static_assets,
        circuit_priors,
        decode_circuit_z,
        rollout_h31_worm,
    )
    from r_elegans.brain.conductance_network_h31 import H31NetworkConfig, build_h31_network_from_core_sample
    from r_elegans.model import load_builtin_model
    from render_h31_movies import (
        compute_forward_speed,
        render_behavior_cinema,
        render_brain_and_body,
        render_overview_png,
        rollout_h31_full_trace,
    )
    from scripts import render_neurons as rn
    from train_h31_boyle_h12 import make_boyle_init_z
    from train_h31_stage2_control import make_sensory_h12_worlds

    c_pri, _ = fc.build("CORE")
    base_net, _ = build_h31_network_from_core_sample({p.name: p.center for p in c_pri}, H31NetworkConfig())
    ast = build_worm_static_assets(base_net, medium="agar", proprio_mode="boyle2012")
    priors = circuit_priors()
    vals = decode_circuit_z(jnp.asarray(make_boyle_init_z(priors, control_mode="sensory"), dtype=jnp.float64), priors)
    wa, _ = make_sensory_h12_worlds(varied=False)

    # 1. Bit-for-bit parity with rollout_h31_worm
    ang_ref, pos_ref, head_ref = jax.jit(
        lambda v: rollout_h31_worm(
            v, ast, wa, dt_s=0.02, n_steps=50, brain_substeps=5, stride=5, chemo_tonic_min=0.50,
        )
    )(vals)
    tr_raw = rollout_h31_full_trace(
        vals, ast, wa, dt_s=0.02, n_steps=50, brain_substeps=5, stride=5, chemo_tonic_min=0.50,
    )
    assert np.max(np.abs(np.asarray(ang_ref) - tr_raw["angles"])) < 1e-12
    assert np.max(np.abs(np.asarray(pos_ref) - tr_raw["position"])) < 1e-12
    assert np.max(np.abs(np.asarray(head_ref) - tr_raw["heading"])) < 1e-12
    assert tr_raw["voltage"].shape == (10, 302) and tr_raw["indicator"].shape == (10, 302)

    # 2. Smoke-test overview PNG, 302-neuron carpet PNG, behavior cinema GIF, and brain-and-body GIF
    sample_dt = 0.10
    spd, cum_bl = compute_forward_speed(tr_raw["position"], tr_raw["heading"], sample_dt, win_s=0.2)
    tr = {
        **tr_raw,
        "angles_full": tr_raw["angles"].astype(np.float32),
        "h_rmdr": np.zeros(len(tr_raw["t"]), dtype=np.float32),
        "fwd_speed_bl_s": spd.astype(np.float32),
        "cum_fwd_bl": cum_bl.astype(np.float32),
        "ids": list(load_builtin_model().neuron_ids),
        "meta": {
            "schema": 2,
            "id": "smoke",
            "case": "nominal",
            "control_mode": "sensory",
            "medium": "agar",
            "proprio_mode": "boyle2012",
            "dt": sample_dt,
            "events": [[0.2, 0.6, "start"], [0.6, 0.9, "stop"]],
            "cue_labels": {"start": "5 uM Diacetyl", "stop": "100 mM NaCl"},
            "metrics": {"control_passed": True, "on": [], "off": []},
        },
    }
    p_ov = render_overview_png(tr, tr, tmp_path / "ov.png", tr_sb=tr)
    p_cp = rn.carpet(tr, tmp_path / "carpet.png")
    p_m1 = render_behavior_cinema([tr, tr], ["A", "B"], tmp_path / "m1.gif", fps=4, speed=0.5, dpi=50, t_end=0.8)
    p_m2 = render_brain_and_body(tr, tmp_path / "m2.gif", fps=4, speed=0.5, dpi=50, t_end=0.8)
    for p in (p_ov, p_cp, p_m1, p_m2):
        assert p.exists() and p.stat().st_size > 1000



def test_realistic_agar_bio_band_and_compile():
    import jax
    import fit_core_h31 as fc
    from r_elegans.body.h31_worm import build_worm_static_assets, circuit_priors
    from r_elegans.brain.conductance_network_h31 import H31NetworkConfig, build_h31_network_from_core_sample
    from train_h31_boyle_h12 import make_boyle_init_z
    from train_h31_realistic_agar import (
        adjacent_quadrature_wave_band,
        apply_realistic_agar_init,
        make_bio_agar_h12_worlds,
        score_realistic_agar_h12_jax,
    )

    # 1. Verify [0.35, 1.15] Hz adjacent quadrature wave detects 0.65 Hz forward vs backward waves
    sample_dt = 0.02
    t = jnp.arange(250, dtype=jnp.float64) * sample_dt
    j_pos = jnp.linspace(0.0, 1.0, 11)
    fwd = 0.50 * jnp.sin(2.0 * np.pi * (0.65 * t[:, None] + 1.2 * j_pos[None, :]))
    bwd = 0.50 * jnp.sin(2.0 * np.pi * (0.65 * t[:, None] - 1.2 * j_pos[None, :]))
    assert float(adjacent_quadrature_wave_band(fwd, 0, 250, sample_dt, 0.35, 1.15)) > 0.70
    assert float(adjacent_quadrature_wave_band(bwd, 0, 250, sample_dt, 0.35, 1.15)) < -0.70

    # 2. Verify smooth & head_active inits and fast JAX compile
    c_pri, _ = fc.build("CORE")
    base_net, _ = build_h31_network_from_core_sample({p.name: p.center for p in c_pri}, H31NetworkConfig())
    ast = build_worm_static_assets(base_net, medium="agar", proprio_mode="boyle2012")
    priors = circuit_priors()
    z_base = make_boyle_init_z(priors, control_mode="sensory")
    z_sm = apply_realistic_agar_init(z_base, priors, mode="smooth")
    z_ha = apply_realistic_agar_init(z_base, priors, mode="head_active")
    assert z_sm.shape == (63,) and z_ha.shape == (63,)
    assert not np.allclose(z_sm, z_ha)

    wa, wb = make_bio_agar_h12_worlds()
    loss, m = jax.jit(
        lambda z: score_realistic_agar_h12_jax(
            z, ast, priors, wa, wb,
            chemo_tonic_min=0.50, dt_s=0.04, n_steps_a=450, n_steps_b=250, brain_substeps=5, stride=5,
        )
    )(jnp.asarray(z_sm, dtype=jnp.float64))
    assert np.isfinite(float(loss)) and "swim1_head_brms" in m and "swim1_peak_f" in m



def test_bidir_a_proprio_parity_and_liquid_init():
    import jax
    import fit_core_h31 as fc
    from r_elegans.body.h31_worm import (
        build_worm_static_assets,
        circuit_priors,
        circuit_priors_bidir,
        decode_circuit_z,
        rollout_h31_worm,
    )
    from r_elegans.brain.conductance_network_h31 import H31NetworkConfig, build_h31_network_from_core_sample
    from train_h31_bidir_agar import make_bidir_init_z, make_bidir_schedules, score_bidir_agar_jax
    from train_h31_boyle_h12 import make_boyle_init_z
    from train_h31_swim_stage1b import make_neutral_world

    c_pri, _ = fc.build("CORE")
    base_net, _ = build_h31_network_from_core_sample({p.name: p.center for p in c_pri}, H31NetworkConfig())
    ast = build_worm_static_assets(base_net, medium="agar", proprio_mode="boyle2012")
    assert ast.a_indices.shape == (21,) and ast.a_receptive_weights.shape == (21, 11)
    assert ast.ava_indices.shape == (2,) and float(ast.va_neuron_mask.sum()) == 12.0

    # 1. Verify enable_a_proprio=False with 63-param vals works identically and liquid init is in bounds
    p63 = circuit_priors()
    p67 = circuit_priors_bidir()
    assert len(p67) == 67
    z_liq = make_boyle_init_z(p63, control_mode="command", medium="liquid")
    assert z_liq.shape == (63,) and np.all(np.abs(z_liq) <= 3.21)

    wn = make_neutral_world()
    z_b67 = make_bidir_init_z(p67)
    assert z_b67.shape == (67,) and np.all(np.abs(z_b67) <= 3.46)
    sa, sb = make_bidir_schedules(ast, n_chunks_a=110, n_chunks_b=40, sample_dt=0.20, protocol="train_22s")
    loss, m = jax.jit(
        lambda z: score_bidir_agar_jax(
            z, ast, p67, wn, sa, sb,
            dt_s=0.04, n_steps_a=550, n_steps_b=200, brain_substeps=5, stride=5,
        )
    )(jnp.asarray(z_b67, dtype=jnp.float64))
    assert np.isfinite(float(loss)) and "rev_wquad" in m and "rev_fwd" in m

    # 2. Regression check: validator-style JIT wrapper works for distinct n_steps without ConcretizationTypeError
    import validate_h31_bidir_agar as vb
    assert hasattr(vb, "validate_bidir_agar")
    vals67 = decode_circuit_z(jnp.asarray(z_b67, dtype=jnp.float64), p67)
    def _vrun(v, n_st: int, sc):
        return jax.jit(
            lambda vv, ss: rollout_h31_worm(
                vv, ast, wn, dt_s=0.04, n_steps=n_st, brain_substeps=5,
                injected_schedule_pA=ss, enable_a_proprio=True, stride=5, return_diagnostics=True,
            )
        )(v, sc)
    a1 = _vrun(vals67, 50, sa[:10])[0]
    a2 = _vrun(vals67, 25, sb[:5])[0]
    assert a1.shape == (10, 11) and a2.shape == (5, 11)


def test_rev_only_bidir_from_rev_and_chemotaxis_2d_smoke():
    import jax
    import fit_core_h31 as fc
    from r_elegans.body.h31_worm import (
        build_worm_static_assets,
        circuit_priors,
        circuit_priors_bidir,
        decode_circuit_z,
        rollout_h31_worm,
    )
    from r_elegans.brain.conductance_network_h31 import H31NetworkConfig, build_h31_network_from_core_sample
    from train_h31_bidir_agar import make_bidir_init_z, make_bidir_schedules, score_rev_only_agar_jax
    from train_h31_boyle_h12 import make_boyle_init_z
    from train_h31_chemotaxis_2d import apply_chemo_steer_init, make_chemotaxis_worlds, score_chemotaxis_2d_jax
    from train_h31_stage2_control import make_sensory_h12_worlds
    from train_h31_swim_stage1b import make_neutral_world
    import validate_h31_chemotaxis_2d as vc

    c_pri, _ = fc.build("CORE")
    base_net, _ = build_h31_network_from_core_sample({p.name: p.center for p in c_pri}, H31NetworkConfig())
    ast = build_worm_static_assets(base_net, medium="agar", proprio_mode="boyle2012")
    p63 = circuit_priors()
    p67 = circuit_priors_bidir()
    wn = make_neutral_world()

    # 1. Pure MOV-02 rev_only + rev_sensory (0 pA high-NaCl escape) + warm-start 67->67 bidir init + splice/freeze helpers
    from train_h31_bidir_agar import (
        ORTHOGONAL_FWD_B_PARAMS,
        ORTHOGONAL_REV_A_PARAMS,
        UPSTREAM_REV_ROUTING_PARAMS,
        make_nacl_escape_worlds,
        rev_chemo_bridge_z,
        splice_fwd_onto_rev_z,
        wake_fwd_b_on_rev_z,
    )
    from train_h31_boyle_h12 import transplant_upstream_sensory_z
    p67_names = {p.name for p in p67}
    assert len(ORTHOGONAL_FWD_B_PARAMS) == 14 and set(ORTHOGONAL_FWD_B_PARAMS).issubset(p67_names)
    assert len(ORTHOGONAL_REV_A_PARAMS) == 12 and set(ORTHOGONAL_REV_A_PARAMS).issubset(p67_names)
    assert len(UPSTREAM_REV_ROUTING_PARAMS) == 11 and set(UPSTREAM_REV_ROUTING_PARAMS).issubset(p67_names)
    z_rev = make_bidir_init_z(p67, mode="rev_only")
    z_esc = rev_chemo_bridge_z(p67, z_rev)
    assert z_esc.shape == (67,) and np.all(np.abs(z_esc) <= 3.46)
    wa_e, wb_e = make_nacl_escape_worlds("rev_train_16s")
    l_e, m_e = jax.jit(
        lambda z: score_rev_only_agar_jax(
            z, ast, p67, wa_e, None, None, world_b=wb_e, chemo_tonic_min=0.50, decouple_avb_gap=True,
            dt_s=0.04, n_steps_a=400, n_steps_b=250, brain_substeps=5, stride=5,
        )
    )(jnp.asarray(z_esc, dtype=jnp.float64))
    assert np.isfinite(float(l_e)) and "rev1_wquad" in m_e and "rev2_fwd" in m_e
    z_fwd = make_boyle_init_z(p63, control_mode="command", medium="agar")
    z_spliced = splice_fwd_onto_rev_z(p67, z_rev, z_fwd)
    assert z_spliced.shape == (67,) and np.all(np.abs(z_spliced) <= 3.46)
    z_low_gap = z_rev.copy()
    idx67 = {p.name: i for i, p in enumerate(p67)}
    z_low_gap[idx67["gap_global"]] = -3.23
    z_woke = wake_fwd_b_on_rev_z(p67, z_low_gap)
    assert z_woke.shape == (67,) and z_woke[idx67["gap_global"]] >= -0.61 and z_woke[idx67["gap_AVA_A"]] < z_low_gap[idx67["gap_AVA_A"]]
    z_woke_dec = wake_fwd_b_on_rev_z(p67, z_low_gap, decouple_avb_gap=True)
    assert z_woke_dec[idx67["gap_global"]] == -3.23 and z_woke_dec[idx67["gap_AVA_A"]] == z_low_gap[idx67["gap_AVA_A"]]
    z_up = make_boyle_init_z(p63, control_mode="sensory", medium="agar")
    z_tr = transplant_upstream_sensory_z(z_fwd, z_up, p63)
    assert z_tr.shape == (63,) and np.all(np.abs(z_tr) <= 3.46)
    sa_r, sb_r = make_bidir_schedules(ast, n_chunks_a=80, n_chunks_b=50, sample_dt=0.20, protocol="rev_train_16s")
    l_r, m_r = jax.jit(
        lambda z: score_rev_only_agar_jax(
            z, ast, p67, wn, sa_r, sb_r, decouple_avb_gap=True,
            dt_s=0.04, n_steps_a=400, n_steps_b=250, brain_substeps=5, stride=5,
        )
    )(jnp.asarray(z_rev, dtype=jnp.float64))
    assert np.isfinite(float(l_r)) and "rev1_wquad" in m_r and "rev2_fwd" in m_r
    z_from_rev = make_bidir_init_z(p67, parent_z=z_rev, mode="bidir")
    assert z_from_rev.shape == (67,) and np.allclose(z_from_rev[63:], z_rev[63:])

    # 2. Pure 0 pA 2D spatial chemotaxis (68-param AWC OFF-cell + Hendricks 2012 RIA nrD/nrV + --freeze-crawl)
    from r_elegans.body.h31_worm import circuit_priors_chemotaxis_awc
    from train_h31_chemotaxis_2d import AWC_RIA_STEERING_PARAMS
    p68 = circuit_priors_chemotaxis_awc()
    assert len(p68) == 68 and ast.ria_indices.shape == (2,) and float(ast.awc_mask.sum()) == 2.0
    assert len(AWC_RIA_STEERING_PARAMS) == 11 and set(AWC_RIA_STEERING_PARAMS).issubset({p.name for p in p68})
    z_r2 = make_boyle_init_z(p63, control_mode="sensory")
    z_s = apply_chemo_steer_init(z_r2, p68, enable_ria=True, enable_awc=True, plume_mode="awc_benzaldehyde")
    assert np.allclose(z_s[:63], z_r2)  # enable_awc=True preserves all 63 R2 crawling params verbatim!
    wl, wr, wf, wz = make_chemotaxis_worlds(plume_mode="awc_benzaldehyde", awc_pre_adapted=True)
    assert float(wl.onset_s[1]) == 0.0 and float(wl.peak_um[0]) > 0.0 and float(wl.peak_um[1]) > 0.0 and float(wz.peak_um[0]) == 0.0 and float(wz.peak_um[1]) == 0.0
    l_c, m_c = jax.jit(
        lambda z: score_chemotaxis_2d_jax(
            z, ast, p68, wl, wr, wf, wz, enable_ria_compartments=True, enable_awc_steering=True,
            smooth_penalty=True, steer_priority=True,
            dt_s=0.04, n_steps=375, n_steps_zero=150, brain_substeps=5, stride=5,
        )
    )(jnp.asarray(z_s, dtype=jnp.float64))
    assert np.isfinite(float(l_c)) and "ci_L" in m_c and "lat_sep_mm" in m_c and "zero_rng" in m_c

    # Verify validator _arena_summary works with RIA + AWC steering and ChemicalBathSchedule
    vals68 = decode_circuit_z(jnp.asarray(z_s, dtype=jnp.float64), p68)
    res_w = jax.jit(
        lambda v, w: rollout_h31_worm(
            v, ast, w, dt_s=0.04, n_steps=100, brain_substeps=5,
            enable_ria_compartments=True, enable_awc_steering=True, stride=5, return_diagnostics=True,
        )
    )(vals68, wl)
    res_z = jax.jit(
        lambda v, w: rollout_h31_worm(
            v, ast, w, dt_s=0.04, n_steps=100, brain_substeps=5,
            enable_ria_compartments=True, enable_awc_steering=True, zero_ria_compartments=True, stride=5, return_diagnostics=True,
        )
    )(vals68, wl)
    summ = vc._arena_summary(*res_w, 1.8, 1.4, 0.20)
    assert "ci_end" in summ and np.isfinite(summ["end_x_mm"]) and res_z[0].shape == (20, 11)
    wa_h12, _ = make_sensory_h12_worlds()
    res_b = jax.jit(
        lambda v, w: rollout_h31_worm(
            v, ast, w, dt_s=0.04, n_steps=100, brain_substeps=5,
            enable_ria_compartments=True, enable_awc_steering=True, stride=5, return_diagnostics=True,
        )
    )(vals68, wa_h12)
    assert res_b[0].shape == (20, 11)


def test_chemo_smooth_subset_and_omega_turn_compile():
    import jax
    import fit_core_h31 as fc
    from r_elegans.body.h31_worm import build_worm_static_assets, circuit_priors, circuit_priors_chemotaxis_awc
    from r_elegans.brain.conductance_network_h31 import H31NetworkConfig, build_h31_network_from_core_sample
    from train_h31_boyle_h12 import make_boyle_init_z
    from train_h31_chemotaxis_2d import AWC_RIA_STEERING_SMOOTH_PARAMS
    from train_h31_omega_turn import make_omega_worlds, make_riv_schedule, riv_indices, score_omega_turn_jax

    p68 = circuit_priors_chemotaxis_awc()
    p68_names = {p.name for p in p68}
    assert len(AWC_RIA_STEERING_SMOOTH_PARAMS) == 13
    assert "muscle_slope" in AWC_RIA_STEERING_SMOOTH_PARAMS
    assert "release_slope_mV" in AWC_RIA_STEERING_SMOOTH_PARAMS
    assert set(AWC_RIA_STEERING_SMOOTH_PARAMS).issubset(p68_names)

    c_pri, _ = fc.build("CORE")
    base_net, _ = build_h31_network_from_core_sample({p.name: p.center for p in c_pri}, H31NetworkConfig())
    ast = build_worm_static_assets(base_net, medium="agar", proprio_mode="boyle2012")
    p63 = circuit_priors()
    il, ir = riv_indices()
    assert il != ir and 0 <= il < 302 and 0 <= ir < 302
    wb, wz = make_omega_worlds(5.0)
    sched = make_riv_schedule(70, 0.20, t_on_s=4.0, t_off_s=6.0, riv_pA=20.0)
    assert sched.shape == (70, 302) and float(sched[:, il].max()) == 20.0
    z0 = jnp.asarray(make_boyle_init_z(p63, control_mode="sensory"), dtype=jnp.float64)
    l_o, m_o = jax.jit(
        lambda z: score_omega_turn_jax(
            z, ast, p63, wb, wz, sched,
            t_on_s=4.0, t_off_s=6.0, dt_s=0.04, n_steps=350, n_steps_zero=150, brain_substeps=5, stride=5,
        )
    )(z0)
    assert np.isfinite(float(l_o)) and "peak_head_rad" in m_o and "dir_cos" in m_o and "straight_dh" in m_o


def test_unified_72p_forage_escape_and_omega_compile():
    import jax
    import fit_core_h31 as fc
    from r_elegans.body.h31_worm import build_worm_static_assets, circuit_priors_chemotaxis_awc, circuit_priors_unified
    from r_elegans.brain.conductance_network_h31 import H31NetworkConfig, build_h31_network_from_core_sample
    from train_h31_chemotaxis_2d import make_chemotaxis_worlds
    from train_h31_omega_turn import make_omega_worlds, make_riv_schedule
    from train_h31_unified import make_nacl_escape_single_world, score_unified_jax

    p72 = circuit_priors_unified()
    p68 = circuit_priors_chemotaxis_awc()
    assert len(p72) == 72 and len(p68) == 68
    c_pri, _ = fc.build("CORE")
    base_net, _ = build_h31_network_from_core_sample({p.name: p.center for p in c_pri}, H31NetworkConfig())
    ast = build_worm_static_assets(base_net, medium="agar", proprio_mode="boyle2012")
    wl, wr, wf, wz = make_chemotaxis_worlds(2.6, 1.6, 4.0, 1.8, plume_mode="awc_benzaldehyde", awc_pre_adapted=True)
    w_esc = make_nacl_escape_single_world()
    l_e, m_e = jax.jit(
        lambda z: score_unified_jax(
            z, ast, p72, wl, wr, wf, wz, mode="forage_escape", w_extra=w_esc,
            dt_s=0.04, n_steps_chemo=375, n_steps_zero=150, n_steps_extra=300, brain_substeps=5, stride=5,
        )
    )(jnp.zeros((72,), dtype=jnp.float64))
    assert np.isfinite(float(l_e)) and "rev_fwd" in m_e and "lat_sep_mm" in m_e

    w_om, _ = make_omega_worlds(5.0)
    sched = make_riv_schedule(60, 0.20, t_on_s=3.0, t_off_s=5.0, riv_pA=20.0)
    l_o, m_o = jax.jit(
        lambda z: score_unified_jax(
            z, ast, p68, wl, wr, wf, wz, mode="forage_omega", w_extra=w_om, sched_riv=sched,
            dt_s=0.04, n_steps_chemo=375, n_steps_zero=150, n_steps_extra=300, brain_substeps=5, stride=5,
        )
    )(jnp.zeros((68,), dtype=jnp.float64))
    assert np.isfinite(float(l_o)) and "omega_deg" in m_o and "lat_sep_mm" in m_o
