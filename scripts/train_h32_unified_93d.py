"""H3.2 Unified 93-D Biological Worm Trainer (0 pA, zero state machines).

Combines in ONE static biological parameter vector on unified 9-class CORE_V2 (CV2_G0b_s3):
  - 67 circuit params (circuit_priors_bidir)
  -  3 RIM tyramine -> LGC-55 Cl- params (Pirri 2009)
  - 14 Beets/Ripoll-Sanchez 2023 neuropeptide-GPCR params (6 verified hub pairs + tau + unit_nS)
  -  4 per-pathway release thresholds (AWA, AIY, ASE, AIB)
  -  5 AWC OFF-cell + RIA dendritic compartment steering params (Chalasani 2007 / Hendricks 2012)
    = 93 biological parameters, ALL floating under priors, 0 frozen, 0 state machines, 0 pA injected.

Jointly optimizes:
  - Agar Forage (5 uM diacetyl), Escape (250 mM NaCl), Stop (neutral), Sensory-Blocked (0 nS)
  - Preserves 7/7 strict PASS barrier + RIM tyramine release + Liquid swimming wave (optional)
  - 2D spatial benzaldehyde chemotaxis (LEFT +y, RIGHT -y, FLAT uniform control, AWC plate-adapted)
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

jax.config.update("jax_enable_x64", True)

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ablate_core_h31 import sample_from_fit
from r_elegans.body.actuation import initialize_muscle_body, muscle_body_step
from r_elegans.body.embodied_sensory import (
    ChemicalBathSchedule,
    ChemicalWorld,
    EmbodiedSensoryConfig,
    initial_embodied_sensory_state,
    transduce_sensory_signals,
)
from r_elegans.body.h31_worm import (
    WormStaticAssets,
    apply_circuit_params,
    build_worm_static_assets,
    circuit_priors_bidir,
    decode_circuit_z,
)
from r_elegans.body.neuromuscular import project_muscles_to_joints
from r_elegans.brain.conductance_network import MembraneConductanceInput
from r_elegans.brain.conductance_network_h31 import (
    H31NetworkConfig,
    build_h31_network_from_core_sample,
    initial_h31_network_state,
)
from r_elegans.brain.molecular_modulators import (
    MolecularModulatorAssets,
    advance_h31_with_modulators,
    initial_molecular_modulator_params,
    initial_molecular_modulator_state,
    load_molecular_modulator_assets,
)
from train_h31_chemotaxis_2d import make_chemotaxis_worlds
from train_h31_realistic_agar import window_bio_agar_metrics
from train_h31_swim_stage1b import save_atomic
from train_h32_biounify import (
    PATHWAY_REL_NAMES,
    PEP_PARAM_NAMES,
    TYR_PARAM_NAMES,
    _pathway_neuron_indices,
    decode_peptide_subset_z,
    decode_tyramine_z,
    make_train_worlds,
)

# 5 AWC/RIA steering params appended at z[88:93] (matching circuit_priors_chemotaxis_awc()[63:68])
STEER_PARAM_NAMES = (
    "ria_steer_gain_nS",
    "ria_tau_s",
    "ria_gate_slope",
    "awc_phasic_gain_nS",
    "rel_off_AWC_mV",
)


def decode_steer_z(z_steer: jax.Array) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
    """Decode z[88:93] using the exact priors from circuit_priors_chemotaxis_awc()[63:68]."""
    zc = jnp.clip(z_steer, -3.5, 3.5)
    ria_gain = 0.0 + 2.5 * zc[0]                             # normal(0.0, 2.5)
    ria_tau_s = jnp.clip(jnp.exp(math.log(0.8) + 0.8 * zc[1]), 0.05, 4.0)  # lognormal(0.8, 0.8)
    ria_slope = jnp.clip(jnp.exp(math.log(3.0) + 0.7 * zc[2]), 0.2, 20.0)  # lognormal(3.0, 0.7)
    awc_phasic_g = jnp.exp(math.log(6.0) + 0.9 * zc[3])      # lognormal(6.0, 0.9)
    rel_off_awc = -2.0 + 10.0 * zc[4]                        # normal(-2.0, 10.0)
    return ria_gain, ria_tau_s, ria_slope, awc_phasic_g, rel_off_awc


def unified_param_names() -> list[str]:
    priors = circuit_priors_bidir()
    return [p.name for p in priors] + list(TYR_PARAM_NAMES) + list(PEP_PARAM_NAMES) + list(PATHWAY_REL_NAMES) + list(STEER_PARAM_NAMES)


class UnifiedState(NamedTuple):
    brain: object
    mod: object
    body: object
    sens: object
    b_curv: jax.Array
    a_curv: jax.Array
    head_f: jax.Array
    ria_slow: jax.Array


def rollout_h32_unified(
    z_full: jax.Array,
    assets: WormStaticAssets,
    mod_assets: MolecularModulatorAssets,
    world,  # ChemicalBathSchedule OR ChemicalWorld
    *,
    enable_tyramine: bool = True,
    enable_peptides: bool = True,
    enable_pathway_rel: bool = True,
    enable_ria_compartments: bool = True,
    enable_awc_steering: bool = True,
    dt_s: float = 0.004,
    n_steps: int = 2500,
    brain_substeps: int = 20,
    stride: int = 5,
    chemo_tonic_min: float = 0.50,
    zero_chemical: bool = False,
    zero_tyramine: bool = False,
    zero_ria_compartments: bool = False,
    hold_voltage: bool = False,
    config: H31NetworkConfig = H31NetworkConfig(),
) -> dict[str, jax.Array]:
    """Single 93-D static biological parameter vector rollout (supports bath schedules & 2D odor plumes)."""

    priors = circuit_priors_bidir()
    vals = decode_circuit_z(z_full[:67], priors)
    net, sp, nmj_gain, nmj_thr, rel_slope, m_params = apply_circuit_params(vals, assets)
    pidx = _pathway_neuron_indices()

    # Molecular modulators: RIM->LGC-55 tyramine (67:70) + Beets/Ripoll-Sanchez peptides (70:84)
    mp = initial_molecular_modulator_params(mod_assets, g_lgc55_avb_nS=0.0, g_lgc55_head_nS=0.0, peptide_unit_nS=0.0)
    lg_avb, lg_head, l_tau = decode_tyramine_z(z_full[67:70])
    mp = mp._replace(tyramine=mp.tyramine._replace(log_g_avb_nS=lg_avb, log_g_head_nS=lg_head, log_tau_ta_s=l_tau))
    use_ta = bool(enable_tyramine) and (not zero_tyramine)

    use_pep = bool(enable_peptides)
    if use_pep:
        r_exc, r_inh, l_ptau, p_unit = decode_peptide_subset_z(z_full[70:84], mod_assets.n_peptide_pairs)
        mp = mp._replace(
            peptide=mp.peptide._replace(raw_exc=r_exc, raw_inh=r_inh, log_tau_s=l_ptau),
            peptide_unit_nS=p_unit,
        )

    # Per-pathway release thresholds (84:88)
    if enable_pathway_rel:
        pr = 35.0 * jnp.clip(z_full[84:88], -3.5, 3.5) / 3.5
        rt = net.release_threshold_mV
        rt = rt.at[pidx["AWA"]].add(pr[0])
        rt = rt.at[pidx["AIY"]].add(pr[1])
        rt = rt.at[pidx["ASE"]].add(pr[2])
        rt = rt.at[pidx["AIB"]].add(pr[3])
        net = net._replace(release_threshold_mV=rt)

    # AWC OFF-cell + RIA dendritic compartment steering (88:93)
    ria_gain_raw, ria_tau_s, ria_slope, awc_phasic_raw, rel_off_awc = decode_steer_z(z_full[88:93])
    if enable_awc_steering:
        rt_awc = jnp.where(assets.awc_mask > 0.5, assets.v_rest_iso + rel_off_awc, net.release_threshold_mV)
        net = net._replace(release_threshold_mV=rt_awc)
    ria_gain = jnp.where((not enable_ria_compartments) or zero_ria_compartments, 0.0, ria_gain_raw)
    awc_phasic_g_nS = jnp.where(zero_chemical or (not enable_awc_steering), 0.0, awc_phasic_raw)
    ria_alpha = -jnp.expm1(-dt_s / ria_tau_s)

    chem_g_nS = jnp.where(zero_chemical, 0.0, sp[0])
    chemo_tonic = chemo_tonic_min + (1.0 - chemo_tonic_min) * jax.nn.sigmoid(sp[1])
    b_db_g, b_vb_g = sp[2], sp[3]
    b_tau_s = jnp.clip(sp[4], 0.005, 0.5)
    dva_g_nS = sp[5]
    smdd_g_nS, smdv_g_nS = sp[6], sp[7]
    smd_tau_s = jnp.clip(sp[8], 0.01, 0.6)
    a_da_g, a_va_g = vals[63], vals[64]
    a_tau_s = jnp.clip(vals[65], 0.005, 0.5)
    a_gains_21 = jnp.where(assets.da_local_mask > 0.5, a_da_g, a_va_g)
    b_gains_18 = jnp.where(assets.db_local_mask > 0.5, b_db_g, b_vb_g)

    s_cfg = EmbodiedSensoryConfig(chemical_gain_nS=1.0, b_bend_gain_nS=0.0, dva_gain_nS=1.0, smdd_gain_nS=0.0)
    brain0 = initial_h31_network_state(net, config)
    mod0 = initial_molecular_modulator_state()
    body0 = initialize_muscle_body(12)
    j_idx = jnp.arange(11, dtype=jnp.float64)
    body0 = body0._replace(joint_angles=0.05 * jnp.sin(2.0 * math.pi * j_idx / 11.0))
    sens0 = initial_embodied_sensory_state(body0, assets.body_params, world, s_cfg)
    curv0 = assets.proprio_curv_sign * body0.joint_angles / assets.body_params.mechanics.segment_length
    head0 = assets.sensory_maps.head_weights @ curv0 / s_cfg.curvature_reference_per_m
    ria_slow0 = jnp.mean(brain0.voltage_mV[assets.ria_indices])
    occ0 = sens0.receptor

    eff_nmj_w = assets.nmj_weights * nmj_gain[None, :]
    nmj_denom = jnp.maximum(eff_nmj_w.sum(axis=1), 1.0)
    signed_nmj = eff_nmj_w * assets.nmj_signs
    m_thr_vec = jnp.where(assets.dorsal_muscle_mask > 0.5, m_params[0], m_params[1])
    m_slope = jnp.maximum(m_params[2], 0.10)

    b_alpha = -jnp.expm1(-dt_s / b_tau_s)
    a_alpha = -jnp.expm1(-dt_s / a_tau_s)
    s_alpha = -jnp.expm1(-dt_s / smd_tau_s)

    def _step(st: UnifiedState, _):
        sens1, mem, obs = transduce_sensory_signals(
            st.sens, st.body, assets.body_params, world, assets.sensory_maps, dt_s, s_cfg,
            gain_multipliers=jnp.array([chem_g_nS * (1.0 - chemo_tonic), 0.0, dva_g_nS], dtype=jnp.float64),
        )
        tonic_resp = sens1.receptor - occ0
        signed_tonic = jnp.array([
            tonic_resp[0], tonic_resp[0],
            -tonic_resp[1], -tonic_resp[1],
            tonic_resp[2], -tonic_resp[2],
        ])
        tonic_exc = chem_g_nS * chemo_tonic * jnp.maximum(signed_tonic, 0.0)
        if enable_awc_steering:
            # Pure Chalasani 2007 phasic bidirectional AWC OFF-cell steering (0 at NO-ODOR)
            tonic_exc = tonic_exc.at[2:4].set(0.0)
            awc_exc = awc_phasic_g_nS * jnp.maximum(-obs.chemical_response[1], 0.0)
            awc_inh = awc_phasic_g_nS * jnp.maximum(obs.chemical_response[1], 0.0)
            mem_g = mem.conductance_nS.at[assets.sensory_maps.chemical_indices].add(tonic_exc)
            mem_g = mem_g.at[assets.sensory_maps.chemical_indices[2:4]].add(awc_exc + awc_inh)
            mem_wr = mem.weighted_reversal_pA.at[assets.sensory_maps.chemical_indices[2:4]].add(
                s_cfg.inhibitory_reversal_mV * awc_inh
            )
        else:
            mem_g = mem.conductance_nS.at[assets.sensory_maps.chemical_indices].add(tonic_exc)
            mem_wr = mem.weighted_reversal_pA

        curv_raw = assets.proprio_curv_sign * st.body.joint_angles / assets.body_params.mechanics.segment_length
        b_curv = st.b_curv + b_alpha * (curv_raw - st.b_curv)
        b_stretch = (assets.sensory_maps.b_receptive_weights @ b_curv) / s_cfg.curvature_reference_per_m
        b_act = jnp.maximum(jnp.tanh(assets.sensory_maps.b_dorsal_sign * b_stretch), 0.0)
        mem_g = mem_g.at[assets.sensory_maps.b_indices].add(b_gains_18 * b_act)

        a_curv = st.a_curv + a_alpha * (curv_raw - st.a_curv)
        a_stretch = (assets.a_receptive_weights @ a_curv) / s_cfg.curvature_reference_per_m
        a_act = jnp.maximum(jnp.tanh(assets.a_dorsal_sign * a_stretch), 0.0)
        mem_g = mem_g.at[assets.a_indices].add(a_gains_21 * a_act)

        head_raw = assets.sensory_maps.head_weights @ curv_raw / s_cfg.curvature_reference_per_m
        head_f = st.head_f + s_alpha * (head_raw - st.head_f)
        mem_g = mem_g.at[assets.sensory_maps.smdd_indices].add(smdd_g_nS * jnp.maximum(jnp.tanh(-head_f), 0.0))
        mem_g = mem_g.at[assets.smdv_indices].add(smdv_g_nS * jnp.maximum(jnp.tanh(head_f), 0.0))

        if enable_ria_compartments:
            # Hendricks 2012 RIA dorsal (nrD) / ventral (nrV) dendritic compartment gating
            ria_v = jnp.mean(st.brain.voltage_mV[assets.ria_indices])
            ria_slow1 = st.ria_slow + ria_alpha * (ria_v - st.ria_slow)
            ria_sig = ria_gain * jnp.tanh((ria_v - ria_slow1) / 2.0)
            nr_d = jax.nn.sigmoid(ria_slope * head_f)
            nr_v = jax.nn.sigmoid(-ria_slope * head_f)
            exc_s = jnp.maximum(ria_sig, 0.0)
            inh_s = jnp.maximum(-ria_sig, 0.0)
            g_d_exc, g_v_exc = exc_s * nr_d, exc_s * nr_v
            g_d_inh, g_v_inh = inh_s * nr_d, inh_s * nr_v
            mem_g = mem_g.at[assets.head_dorsal_indices].add(g_d_exc + g_d_inh)
            mem_g = mem_g.at[assets.head_ventral_indices].add(g_v_exc + g_v_inh)
            mem_wr = mem_wr.at[assets.head_dorsal_indices].add(s_cfg.inhibitory_reversal_mV * g_d_inh)
            mem_wr = mem_wr.at[assets.head_ventral_indices].add(s_cfg.inhibitory_reversal_mV * g_v_inh)
        else:
            ria_slow1 = st.ria_slow

        base_mem = MembraneConductanceInput(mem_g, mem_wr)

        if hold_voltage:
            brain_next, mod_next = st.brain, st.mod
        else:
            brain_next, mod_next = advance_h31_with_modulators(
                st.brain, st.mod, net, mp, mod_assets, dt_s, brain_substeps, config,
                base_membrane_input=base_mem, enable_tyramine=use_ta, enable_peptides=use_pep,
            )

        rel = jax.nn.sigmoid((brain_next.voltage_mV - nmj_thr) / rel_slope)
        drive = (signed_nmj @ rel) / nmj_denom
        muscles = jnp.clip(jax.nn.sigmoid((drive - m_thr_vec) / m_slope), 1e-5, 1.0 - 1e-5)
        dorsal, ventral = project_muscles_to_joints(muscles, assets.muscle_projection)
        body_next = muscle_body_step(st.body, assets.body_params, dorsal, ventral, dt_s)
        cord_v = jnp.mean(jnp.abs(brain_next.voltage_mV[assets.sensory_maps.b_indices]))
        head_v = jnp.mean(jnp.abs(brain_next.voltage_mV[assets.sensory_maps.smdd_indices]))
        dv_cmd = jnp.mean(jnp.abs(dorsal - ventral))
        rim_v = jnp.mean(brain_next.voltage_mV[mod_assets.rim_indices])
        return UnifiedState(brain_next, mod_next, body_next, sens1, b_curv, a_curv, head_f, ria_slow1), (
            cord_v, head_v, dv_cmd, rim_v
        )

    def _chunk(st, _):
        st_out, (cv_s, hv_s, dv_s, rv_s) = jax.lax.scan(_step, st, None, length=stride)
        return st_out, (
            st_out.body.joint_angles,
            st_out.body.position,
            st_out.body.heading,
            cv_s[-1],
            hv_s[-1],
            dv_s[-1],
            rv_s[-1],
            st_out.mod.ta_level,
        )

    st0 = UnifiedState(brain0, mod0, body0, sens0, curv0, curv0, head0, ria_slow0)
    _, (angles, pos, head, cord_v_t, head_v_t, dv_cmd_t, rim_v_t, ta_t) = jax.lax.scan(
        _chunk, st0, None, length=n_steps // stride
    )
    return {
        "angles": angles, "pos": pos, "head": head,
        "cord_v": cord_v_t, "head_v": head_v_t, "dv_cmd": dv_cmd_t,
        "rim_v": rim_v_t, "ta_level": ta_t,
    }


def score_unified_93d_jax(
    z_full: jax.Array,
    assets_agar: WormStaticAssets,
    assets_liq: WormStaticAssets,
    mod_assets: MolecularModulatorAssets,
    bath_worlds: tuple[ChemicalBathSchedule, ChemicalBathSchedule, ChemicalBathSchedule],
    chemo_worlds: tuple[ChemicalWorld, ChemicalWorld, ChemicalWorld, ChemicalWorld],
    *,
    src_x_mm: float = 2.6,
    src_y_mm: float = 1.6,
    chemo_weight: float = 1.0,
    liquid_weight: float = 20.0,
    escape_weight: float = 1.0,
    include_seq_loss: bool = False,
    seq_weight: float = 30.0,
    seq_include_forage1: bool = False,
    ta_min_weight: float = 10.0,
    ta_target: float = 0.50,
    dt_s: float = 0.004,
    n_steps_bath: int = 2500,
    n_steps_chemo: int = 3750,
    brain_substeps: int = 20,
    stride: int = 5,
) -> tuple[jax.Array, dict[str, jax.Array]]:
    w_forage, w_escape, w_stop = bath_worlds
    w_left, w_right, w_flat, _ = chemo_worlds
    sample_dt = dt_s * stride
    i0 = int(round(3.0 / sample_dt))
    i1 = int(round((n_steps_bath * dt_s) / sample_dt))

    rk = dict(dt_s=dt_s, brain_substeps=brain_substeps, stride=stride)
    rf = rollout_h32_unified(z_full, assets_agar, mod_assets, w_forage, n_steps=n_steps_bath, **rk)
    re = rollout_h32_unified(z_full, assets_agar, mod_assets, w_escape, n_steps=n_steps_bath, **rk)
    rs = rollout_h32_unified(z_full, assets_agar, mod_assets, w_stop, n_steps=n_steps_bath, **rk)
    rb = rollout_h32_unified(z_full, assets_agar, mod_assets, w_forage, n_steps=n_steps_bath, zero_chemical=True, **rk)
    r_liq = rollout_h32_unified(z_full, assets_liq, mod_assets, w_forage, n_steps=n_steps_bath, **rk)

    mf = window_bio_agar_metrics(rf["angles"], rf["pos"], rf["head"], rf["cord_v"], rf["head_v"], rf["dv_cmd"], i0, i1, sample_dt)
    me = window_bio_agar_metrics(re["angles"], re["pos"], re["head"], re["cord_v"], re["head_v"], re["dv_cmd"], i0, i1, sample_dt)
    m_liq = window_bio_agar_metrics(r_liq["angles"], r_liq["pos"], r_liq["head"], r_liq["cord_v"], r_liq["head_v"], r_liq["dv_cmd"], i0, i1, sample_dt)

    fwd_f, fwd_e = mf["fwd_bl_s"], me["fwd_bl_s"]
    wq_f, wq_e = mf["adj_wquad"], me["adj_wquad"]
    stop_rng = jnp.max(jnp.abs(rs["angles"][i0:i1]))
    blk_rng = jnp.max(jnp.abs(rb["angles"][i0:i1]))
    ta_e_mean = jnp.mean(re["ta_level"][i0:i1])
    wq_liq, fwd_liq = m_liq["adj_wquad"], m_liq["fwd_bl_s"]

    # Preserve H3.2 7/7 strict PASS barrier + locomotion quality
    err_f = jnp.clip(0.20 - fwd_f, 0.0, 0.5)
    err_e = jnp.clip(fwd_e + 0.20, 0.0, 0.5)
    bath_loss = (
        80.0 * jnp.square(jnp.maximum(err_f, err_e))
        + 20.0 * (jnp.square(err_f) + escape_weight * jnp.square(err_e))
        + 25.0 * jnp.square(jnp.clip(0.55 - wq_f, 0.0, 1.5))
        + 25.0 * escape_weight * jnp.square(jnp.clip(wq_e + 0.55, 0.0, 1.5))
        + 30.0 * jnp.square(jnp.maximum(stop_rng - 0.025, 0.0))
        + 30.0 * jnp.square(jnp.maximum(blk_rng - 0.025, 0.0))
        + ta_min_weight * jnp.square(jnp.maximum(ta_target - ta_e_mean, 0.0))
        + liquid_weight * jnp.square(jnp.clip(0.55 - wq_liq, 0.0, 1.5))
        + 500.0 * escape_weight * jnp.square(jnp.maximum(fwd_e + 0.12, 0.0))
        + 500.0 * jnp.square(jnp.maximum(0.12 - fwd_f, 0.0))
        + 500.0 * jnp.square(jnp.maximum(stop_rng - 0.04, 0.0))
        + 500.0 * jnp.square(jnp.maximum(blk_rng - 0.04, 0.0))
        + 200.0 * jnp.square(jnp.maximum(wq_e + 0.35, 0.0))
        + 200.0 * jnp.square(jnp.maximum(0.35 - wq_f, 0.0))
        - 8.0 * jnp.clip(fwd_f, 0.0, 0.30)
        - 8.0 * escape_weight * jnp.clip(-fwd_e, 0.0, 0.30)
    )

    # 2D spatial benzaldehyde chemotaxis (LEFT, RIGHT, FLAT) on the SAME 93-D worm!
    rl = rollout_h32_unified(z_full, assets_agar, mod_assets, w_left, n_steps=n_steps_chemo, **rk)
    rr = rollout_h32_unified(z_full, assets_agar, mod_assets, w_right, n_steps=n_steps_chemo, **rk)
    rfl = rollout_h32_unified(z_full, assets_agar, mod_assets, w_flat, n_steps=n_steps_chemo, **rk)

    pm_l, pm_r, pm_f = rl["pos"] * 1e3, rr["pos"] * 1e3, rfl["pos"] * 1e3
    tgt_l = jnp.array([src_x_mm, +src_y_mm], dtype=jnp.float64)
    tgt_r = jnp.array([src_x_mm, -src_y_mm], dtype=jnp.float64)
    dist0 = jnp.sqrt(src_x_mm ** 2 + src_y_mm ** 2)
    ci_l = (dist0 - jnp.sqrt(jnp.sum((pm_l[-1] - tgt_l) ** 2) + 1e-12)) / dist0
    ci_r = (dist0 - jnp.sqrt(jnp.sum((pm_r[-1] - tgt_r) ** 2) + 1e-12)) / dist0
    lat_l = pm_l[-1, 1]
    lat_r = -pm_r[-1, 1]
    lat_sep = pm_l[-1, 1] - pm_r[-1, 1]
    lat_min = jnp.minimum(lat_l, lat_r)
    flat_y = pm_f[-1, 1]
    flat_x = pm_f[-1, 0]

    chemo_loss = (
        22.0 * (jnp.square(jnp.maximum(0.0, 0.70 - ci_l)) + jnp.square(jnp.maximum(0.0, 0.70 - ci_r)))
        + 26.0 * (jnp.square(jnp.maximum(0.0, 0.65 - lat_l)) + jnp.square(jnp.maximum(0.0, 0.65 - lat_r)))
        + 36.0 * jnp.square(jnp.maximum(0.0, 0.55 - lat_min))
        - 32.0 * jnp.minimum(lat_sep, 3.0)
        + 30.0 * jnp.square(jnp.maximum(0.0, jnp.abs(flat_y) - 0.12) / 0.30)
        + 10.0 * jnp.square(jnp.maximum(0.0, 1.5 - flat_x) / 0.5)
    )

    # Optional live 24 s H1.2 washout/switching loss to break RIM hysteresis latch (forage1, stop1, stop2, escape, forage2)
    f1_sq = jnp.asarray(0.0, dtype=jnp.float64)
    s1_rng = jnp.asarray(0.0, dtype=jnp.float64)
    s2_rng = jnp.asarray(0.0, dtype=jnp.float64)
    esc_sq = jnp.asarray(0.0, dtype=jnp.float64)
    f2_sq = jnp.asarray(0.0, dtype=jnp.float64)
    seq_pen = jnp.asarray(0.0, dtype=jnp.float64)
    if include_seq_loss:
        w_seq = ChemicalBathSchedule(
            times_s=jnp.asarray([0.0, 2.0, 6.0, 9.0, 14.0, 17.0], dtype=jnp.float64),
            concentration_um=jnp.asarray([
                [0.0, 0.0, 50000.0],
                [5.0, 0.0, 50000.0],
                [0.0, 0.0, 50000.0],
                [0.0, 0.0, 250000.0],
                [0.0, 0.0, 50000.0],
                [5.0, 0.0, 50000.0],
            ], dtype=jnp.float64),
        )
        r_sq = rollout_h32_unified(z_full, assets_agar, mod_assets, w_seq, n_steps=int(round(24.0 / dt_s)), **rk)
        ix = lambda s: min(int(round(s / sample_dt)), r_sq["angles"].shape[0] - 1)
        mf1_sq = window_bio_agar_metrics(r_sq["angles"], r_sq["pos"], r_sq["head"], r_sq["cord_v"], r_sq["head_v"], r_sq["dv_cmd"], ix(3.0), ix(6.0), sample_dt)
        s1_rng = jnp.max(jnp.abs(r_sq["angles"][ix(7.0) : ix(9.0)]))
        s2_rng = jnp.max(jnp.abs(r_sq["angles"][ix(15.0) : ix(17.0)]))
        me_sq = window_bio_agar_metrics(r_sq["angles"], r_sq["pos"], r_sq["head"], r_sq["cord_v"], r_sq["head_v"], r_sq["dv_cmd"], ix(10.0), ix(14.0), sample_dt)
        mf2_sq = window_bio_agar_metrics(r_sq["angles"], r_sq["pos"], r_sq["head"], r_sq["cord_v"], r_sq["head_v"], r_sq["dv_cmd"], ix(19.0), ix(24.0), sample_dt)
        f1_sq = mf1_sq["fwd_bl_s"]
        esc_sq = me_sq["fwd_bl_s"]
        f2_sq = mf2_sq["fwd_bl_s"]
        seq_pen = (
            seq_weight * jnp.square(jnp.maximum(s1_rng - 0.04, 0.0))
            + seq_weight * jnp.square(jnp.maximum(s2_rng - 0.04, 0.0))
            + (0.75 * seq_weight) * jnp.square(jnp.clip(esc_sq + 0.12, 0.0, 0.5))
            + (0.75 * seq_weight) * jnp.square(jnp.clip(0.12 - f2_sq, 0.0, 0.5))
        )
        if seq_include_forage1:
            seq_pen = seq_pen + (0.75 * seq_weight) * jnp.square(jnp.clip(0.12 - f1_sq, 0.0, 0.5))

    prior_pen = 0.05 * jnp.mean(jnp.square(z_full))
    total = bath_loss + chemo_weight * chemo_loss + seq_pen + prior_pen
    finite_ok = jnp.isfinite(total) & jnp.all(jnp.isfinite(pm_l)) & jnp.all(jnp.isfinite(pm_r))
    total = jnp.where(finite_ok, total, 1e5)

    passed_7 = (
        (fwd_f >= 0.12) & (fwd_e <= -0.12)
        & (wq_f >= 0.35) & (wq_e <= -0.35)
        & (stop_rng <= 0.04) & (blk_rng <= 0.04)
    )
    passed_chemo = (
        (lat_l >= 0.45) & (lat_r >= 0.45) & (lat_sep >= 0.90)
        & (ci_l >= 0.45) & (ci_r >= 0.45)
        & (jnp.abs(flat_y) <= 0.40) & (flat_x >= 1.50)
    )
    metrics = {
        "loss": total,
        "p7": passed_7.astype(jnp.float64),
        "p_ch": passed_chemo.astype(jnp.float64),
        "fwd_f": fwd_f,
        "fwd_e": fwd_e,
        "wq_f": wq_f,
        "wq_e": wq_e,
        "stop_rng": stop_rng,
        "blk_rng": blk_rng,
        "ta_e": ta_e_mean,
        "wq_liq": wq_liq,
        "fwd_liq": fwd_liq,
        "ci_L": ci_l,
        "ci_R": ci_r,
        "lat_L_mm": lat_l,
        "lat_R_mm": lat_r,
        "lat_sep_mm": lat_sep,
        "flat_x_mm": flat_x,
        "flat_y_mm": flat_y,
        "f1_sq": f1_sq,
        "s1_rng": s1_rng,
        "s2_rng": s2_rng,
        "esc_sq": esc_sq,
        "f2_sq": f2_sq,
    }
    return total, metrics


def main() -> None:
    import cma

    ap = argparse.ArgumentParser()
    ap.add_argument("--core-fit", required=True)
    ap.add_argument("--init-biounify", default=None, help="88-D H3.2 checkpoint (P1_pep_s1 or Q1b_from_P1)")
    ap.add_argument("--init-chemo", default=None, help="68-D 2D chemotaxis checkpoint (CHV2_p1_tight) for z[63:68]")
    ap.add_argument("--init-unified", default=None, help="Existing 93-D unified checkpoint (UNI_P1_s1 or UNI_Q1b_s2)")
    ap.add_argument("--out-json", required=True)
    ap.add_argument("--chemo-weight", type=float, default=1.0)
    ap.add_argument("--liquid-weight", type=float, default=20.0)
    ap.add_argument("--escape-weight", type=float, default=1.0)
    ap.add_argument("--include-seq-loss", type=int, default=0)
    ap.add_argument("--seq-weight", type=float, default=30.0)
    ap.add_argument("--seq-include-forage1", type=int, default=0)
    ap.add_argument("--ta-min-weight", type=float, default=10.0)
    ap.add_argument("--ta-target", type=float, default=0.50)
    ap.add_argument("--src-x-mm", type=float, default=2.6)
    ap.add_argument("--src-y-mm", type=float, default=1.6)
    ap.add_argument("--width-mm", type=float, default=1.8)
    ap.add_argument("--peak-um", type=float, default=4.0)
    ap.add_argument("--popsize", type=int, default=128)
    ap.add_argument("--gens", type=int, default=5000)
    ap.add_argument("--train-seconds", type=float, default=34200.0)
    ap.add_argument("--sigma0", type=float, default=0.08)
    ap.add_argument("--seed", type=int, default=2201)
    ap.add_argument("--dt-s", type=float, default=0.004)
    ap.add_argument("--n-steps-bath", type=int, default=2500)
    ap.add_argument("--n-steps-chemo", type=int, default=3750)
    ap.add_argument("--brain-substeps", type=int, default=20)
    ap.add_argument("--stride", type=int, default=5)
    a = ap.parse_args()

    os.makedirs(os.path.dirname(os.path.abspath(a.out_json)), exist_ok=True)
    if a.init_unified:
        d_uni = json.load(open(a.init_unified))
        z_uni = np.asarray(d_uni["z"], dtype=np.float64)
        assert z_uni.shape[0] == 93, f"Expected 93-D unified init, got {z_uni.shape[0]}"
        x0 = np.clip(z_uni, -3.45, 3.45)
        init_desc = f"unified={os.path.basename(a.init_unified)}"
    else:
        assert a.init_biounify and a.init_chemo, "Provide either --init-unified or both --init-biounify and --init-chemo"
        d_bio = json.load(open(a.init_biounify))
        d_ch = json.load(open(a.init_chemo))
        z_bio = np.asarray(d_bio["z"], dtype=np.float64)
        assert z_bio.shape[0] == 88, f"Expected 88-D biounify init, got {z_bio.shape[0]}"
        z_ch = np.asarray(d_ch["candidates"][0]["z"], dtype=np.float64)
        assert z_ch.shape[0] == 68, f"Expected 68-D chemotaxis init, got {z_ch.shape[0]}"
        x0 = np.clip(np.concatenate([z_bio, z_ch[63:68]]), -3.45, 3.45)
        init_desc = f"bio={os.path.basename(a.init_biounify)} + steer={os.path.basename(a.init_chemo)}[63:68]"
    names = unified_param_names()
    assert len(names) == 93

    d_core = json.load(open(a.core_fit))
    base_net, _ = build_h31_network_from_core_sample(sample_from_fit(d_core, 0), H31NetworkConfig())
    assets_agar = build_worm_static_assets(base_net, medium="agar", proprio_mode="boyle2012")
    assets_liq = build_worm_static_assets(base_net, medium="liquid", proprio_mode="boyle2012")
    mod_assets = load_molecular_modulator_assets()
    bath_worlds = make_train_worlds()
    chemo_worlds = make_chemotaxis_worlds(
        a.src_x_mm, a.src_y_mm, a.peak_um, a.width_mm, plume_mode="awc_benzaldehyde", awc_pre_adapted=True
    )

    print(
        f"H3.2 Unified 93-D Biological Trainer (0 pA, 0 state machines) | dim=93 | "
        f"{init_desc} | "
        f"w_chemo={a.chemo_weight} w_liq={a.liquid_weight} w_esc={a.escape_weight} seq={bool(a.include_seq_loss)}(w={a.seq_weight}) w_ta={a.ta_min_weight}@{a.ta_target} | "
        f"seed={a.seed} popsize={a.popsize} sigma0={a.sigma0} train_s={a.train_seconds:.0f}",
        flush=True,
    )

    @jax.jit
    def eval_batch(z_batch: jnp.ndarray):
        return jax.vmap(
            lambda z: score_unified_93d_jax(
                z, assets_agar, assets_liq, mod_assets, bath_worlds, chemo_worlds,
                src_x_mm=a.src_x_mm, src_y_mm=a.src_y_mm,
                chemo_weight=a.chemo_weight, liquid_weight=a.liquid_weight,
                escape_weight=a.escape_weight,
                include_seq_loss=bool(a.include_seq_loss), seq_weight=a.seq_weight,
                seq_include_forage1=bool(a.seq_include_forage1),
                ta_min_weight=a.ta_min_weight, ta_target=a.ta_target,
                dt_s=a.dt_s, n_steps_bath=a.n_steps_bath, n_steps_chemo=a.n_steps_chemo,
                brain_substeps=a.brain_substeps, stride=a.stride,
            )
        )(z_batch)

    t0 = time.time()
    probe = np.repeat(x0[None, :], a.popsize, axis=0)
    l0_b, m0_b = eval_batch(jnp.asarray(probe, dtype=jnp.float64))
    jax.block_until_ready(l0_b)
    disp_keys = (
        "loss", "p7", "p_ch", "fwd_f", "fwd_e", "stop_rng", "ta_e", "wq_liq",
        "ci_L", "ci_R", "lat_sep_mm", "flat_y_mm", "f1_sq", "s1_rng", "s2_rng", "esc_sq", "f2_sq",
    )
    m0 = {k: float(np.asarray(m0_b[k])[0]) for k in m0_b}
    print(f"JIT compiled in {time.time() - t0:.1f}s | init baseline: { {k: round(m0[k], 4) for k in disp_keys} }", flush=True)

    best_loss = float(np.asarray(l0_b)[0])
    best_z = [float(v) for v in x0]
    best_m = m0
    rng = np.random.default_rng(a.seed)
    restarts = 0
    es = cma.CMAEvolutionStrategy(
        x0, a.sigma0, {"popsize": a.popsize, "seed": a.seed, "bounds": [-3.5, 3.5], "verb_disp": 0, "verb_log": 0}
    )
    gens_done = 0

    for g in range(a.gens):
        if es.stop():
            restarts += 1
            center = np.clip(np.asarray(best_z) + rng.normal(0.0, 0.15, size=len(x0)), -3.0, 3.0)
            es = cma.CMAEvolutionStrategy(
                center, a.sigma0,
                {"popsize": a.popsize, "seed": a.seed + 10007 * restarts, "bounds": [-3.5, 3.5], "verb_disp": 0, "verb_log": 0},
            )
            print(f"gen {g}: CMA-ES warm restart #{restarts}", flush=True)

        xs = np.asarray(es.ask(), dtype=np.float64)
        losses_j, metrics_j = eval_batch(jnp.asarray(xs, dtype=jnp.float64))
        losses = [float(v) for v in np.asarray(losses_j)]
        metrics_np = {k: np.asarray(v) for k, v in metrics_j.items()}
        es.tell(xs, losses)
        gens_done = g + 1

        bi = int(np.argmin(losses))
        if losses[bi] < best_loss:
            best_loss = losses[bi]
            best_z = [float(v) for v in xs[bi]]
            best_m = {k: float(metrics_np[k][bi]) for k in metrics_np}

        elapsed = time.time() - t0
        disp = {k: round(best_m[k], 4) for k in disp_keys}
        print(f"gen {g} (r{restarts}) best {best_loss:.2f} {disp} t {elapsed:.0f}s", flush=True)

        if g % 2 == 0 or g == a.gens - 1 or (a.train_seconds > 0 and elapsed >= a.train_seconds):
            save_atomic(a.out_json, {
                "stage": "H3.2_unified_93d",
                "core_fit": a.core_fit,
                "init_biounify": a.init_biounify,
                "init_chemo": a.init_chemo,
                "init_unified": a.init_unified,
                "dim": 93,
                "param_names": names,
                "z": best_z,
                "best_loss": best_loss,
                "best_metrics": best_m,
                "chemo_weight": a.chemo_weight,
                "liquid_weight": a.liquid_weight,
                "escape_weight": a.escape_weight,
                "include_seq_loss": bool(a.include_seq_loss),
                "seq_weight": a.seq_weight,
                "seq_include_forage1": bool(a.seq_include_forage1),
                "ta_min_weight": a.ta_min_weight,
                "ta_target": a.ta_target,
                "arena": {"src_x_mm": a.src_x_mm, "src_y_mm": a.src_y_mm, "peak_um": a.peak_um, "width_mm": a.width_mm},
                "dt_s": a.dt_s,
                "n_steps_bath": a.n_steps_bath,
                "n_steps_chemo": a.n_steps_chemo,
                "brain_substeps": a.brain_substeps,
                "stride": a.stride,
                "seed": a.seed,
                "popsize": a.popsize,
                "sigma0": a.sigma0,
                "generations_done": gens_done,
                "restarts_done": restarts,
                "elapsed_s": round(elapsed, 2),
            })

        if a.train_seconds > 0 and elapsed >= a.train_seconds:
            print(f"reached train_seconds={a.train_seconds:.0f}s cleanly after generation {gens_done} (restarts={restarts})", flush=True)
            break


if __name__ == "__main__":
    main()
