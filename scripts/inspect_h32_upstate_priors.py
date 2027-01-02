"""Read-only inspection of UNI_h2_esc fitted priors vs. pre-salt (8.5 s) and post-salt (23.0 s) state.

Checks:
  1. All chem_*, gap_*, rel_off_*, release_slope_mV, and steer_* params: z (SDs from prior) and decoded value.
  2. Baseline (t=8.5 s, pre-salt) vs post-salt (t=23.0 s) voltages, release thresholds, margins (rel_thr - V_rest_iso),
     and release probabilities for the top UP-state sensory/interneuron drivers + CORE_V2 hubs.
  3. Whether RIM/AVA/AVB/ASEL/ASER inherited their own CORE_V2 fits or the depolarized archetype.
"""

from __future__ import annotations

import argparse
import json
import os
import sys

import jax
import jax.numpy as jnp
import numpy as np

jax.config.update("jax_enable_x64", True)

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ablate_core_h31 import sample_from_fit
from r_elegans.body.actuation import initialize_muscle_body, muscle_body_step
from r_elegans.body.embodied_sensory import (
    ChemicalBathSchedule,
    EmbodiedSensoryConfig,
    initial_embodied_sensory_state,
    transduce_sensory_signals,
)
from r_elegans.body.h31_worm import apply_circuit_params, build_worm_static_assets, circuit_priors_bidir, decode_circuit_z
from r_elegans.body.neuromuscular import project_muscles_to_joints
from r_elegans.brain.conductance_network import MembraneConductanceInput
from r_elegans.brain.conductance_network_h31 import (
    H31NetworkConfig,
    build_h31_network_from_core_sample,
    initial_h31_network_state,
)
from r_elegans.brain.molecular_modulators import (
    advance_h31_with_modulators,
    initial_molecular_modulator_params,
    initial_molecular_modulator_state,
    load_molecular_modulator_assets,
)
from r_elegans.model import load_builtin_model
from train_h32_biounify import _pathway_neuron_indices, decode_peptide_subset_z, decode_tyramine_z
from train_h32_unified_93d import STEER_PARAM_NAMES, decode_steer_z


def _seq_world() -> ChemicalBathSchedule:
    return ChemicalBathSchedule(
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


def inspect(path: str) -> dict:
    d = json.load(open(path))
    z_full = jnp.asarray(d["z"], dtype=jnp.float64)
    z_np = np.asarray(z_full)
    dt_s = float(d["dt_s"])
    sub = int(d["brain_substeps"])
    n_steps = int(round(23.05 / dt_s))
    i_pre = int(round(8.5 / dt_s))
    i_post = int(round(23.0 / dt_s))
    cfg = H31NetworkConfig()

    d_core = json.load(open(d["core_fit"]))
    base_net, _ = build_h31_network_from_core_sample(sample_from_fit(d_core, 0), cfg)
    assets = build_worm_static_assets(base_net, medium="agar", proprio_mode="boyle2012")
    mod_assets = load_molecular_modulator_assets()
    world = _seq_world()
    ids = list(load_builtin_model().neuron_ids)

    priors = circuit_priors_bidir()
    vals = decode_circuit_z(z_full[:67], priors)
    vals_np = np.asarray(vals)
    net, sp, nmj_gain, nmj_thr, rel_slope, m_params = apply_circuit_params(vals, assets)
    pidx = _pathway_neuron_indices()

    mp = initial_molecular_modulator_params(mod_assets, g_lgc55_avb_nS=0.0, g_lgc55_head_nS=0.0, peptide_unit_nS=0.0)
    lg_avb, lg_head, l_tau = decode_tyramine_z(z_full[67:70])
    mp = mp._replace(tyramine=mp.tyramine._replace(log_g_avb_nS=lg_avb, log_g_head_nS=lg_head, log_tau_ta_s=l_tau))
    r_exc, r_inh, l_ptau, p_unit = decode_peptide_subset_z(z_full[70:84], mod_assets.n_peptide_pairs)
    mp = mp._replace(peptide=mp.peptide._replace(raw_exc=r_exc, raw_inh=r_inh, log_tau_s=l_ptau), peptide_unit_nS=p_unit)
    pr = 35.0 * jnp.clip(z_full[84:88], -3.5, 3.5) / 3.5
    rt = net.release_threshold_mV
    for k, i in (("AWA", 0), ("AIY", 1), ("ASE", 2), ("AIB", 3)):
        rt = rt.at[pidx[k]].add(pr[i])
    s_dec = [float(x) for x in decode_steer_z(z_full[88:93])]
    rt = jnp.where(assets.awc_mask > 0.5, assets.v_rest_iso + s_dec[4], rt)
    net = net._replace(release_threshold_mV=rt)

    # 1. Fitted parameter table (z vs prior, decoded value, bound proximity)
    param_rows = []
    for i, p in enumerate(priors):
        if p.name.startswith(("chem_", "gap_", "rel_off_", "release_slope")) or p.name in ("chemo_gain_nS", "chemo_tonic_logit"):
            zi = float(z_np[i])
            param_rows.append({
                "name": p.name,
                "z_sd": round(zi, 3),
                "near_bound": abs(zi) >= 3.0,
                "gt_1sd": abs(zi) > 1.0,
                "value": round(float(vals_np[i]), 4),
            })
    for k, nm in enumerate(STEER_PARAM_NAMES):
        zi = float(z_np[88 + k])
        param_rows.append({"name": nm, "z_sd": round(zi, 3), "near_bound": abs(zi) >= 3.0, "gt_1sd": abs(zi) > 1.0, "value": round(s_dec[k], 4)})

    # 2. Simulate pre-salt (8.5 s) vs post-salt (23.0 s)
    chem_g_nS = sp[0]
    chemo_tonic = 0.50 + 0.50 * jax.nn.sigmoid(sp[1])
    b_db_g, b_vb_g, b_tau_s = sp[2], sp[3], jnp.clip(sp[4], 0.005, 0.5)
    dva_g_nS, smdd_g_nS, smdv_g_nS = sp[5], sp[6], sp[7]
    smd_tau_s = jnp.clip(sp[8], 0.01, 0.6)
    a_da_g, a_va_g, a_tau_s = vals[63], vals[64], jnp.clip(vals[65], 0.005, 0.5)
    a_gains_21 = jnp.where(assets.da_local_mask > 0.5, a_da_g, a_va_g)
    b_gains_18 = jnp.where(assets.db_local_mask > 0.5, b_db_g, b_vb_g)

    s_cfg = EmbodiedSensoryConfig(chemical_gain_nS=1.0, b_bend_gain_nS=0.0, dva_gain_nS=1.0, smdd_gain_nS=0.0)
    brain = initial_h31_network_state(net, cfg)
    mod = initial_molecular_modulator_state()
    body = initialize_muscle_body(12)
    body = body._replace(joint_angles=0.05 * jnp.sin(2.0 * np.pi * jnp.arange(11) / 11.0))
    sens = initial_embodied_sensory_state(body, assets.body_params, world, s_cfg)
    curv0 = assets.proprio_curv_sign * body.joint_angles / assets.body_params.mechanics.segment_length
    head0 = assets.sensory_maps.head_weights @ curv0 / s_cfg.curvature_reference_per_m
    occ0 = sens.receptor

    eff_nmj_w = assets.nmj_weights * nmj_gain[None, :]
    nmj_denom = jnp.maximum(eff_nmj_w.sum(axis=1), 1.0)
    signed_nmj = eff_nmj_w * assets.nmj_signs
    m_thr_vec = jnp.where(assets.dorsal_muscle_mask > 0.5, m_params[0], m_params[1])
    m_slope = jnp.maximum(m_params[2], 0.10)
    b_alpha = -jnp.expm1(-dt_s / b_tau_s)
    a_alpha = -jnp.expm1(-dt_s / a_tau_s)
    s_alpha = -jnp.expm1(-dt_s / smd_tau_s)

    def _step(carry, _):
        brain, mod, body, sens, b_curv, a_curv, head_f = carry
        sens1, mem, _ = transduce_sensory_signals(
            sens, body, assets.body_params, world, assets.sensory_maps, dt_s, s_cfg,
            gain_multipliers=jnp.array([chem_g_nS * (1.0 - chemo_tonic), 0.0, dva_g_nS], dtype=jnp.float64),
        )
        tonic_resp = sens1.receptor - occ0
        signed_tonic = jnp.array([tonic_resp[0], tonic_resp[0], -tonic_resp[1], -tonic_resp[1], tonic_resp[2], -tonic_resp[2]])
        mem_g = mem.conductance_nS.at[assets.sensory_maps.chemical_indices].add(chem_g_nS * chemo_tonic * jnp.maximum(signed_tonic, 0.0))
        curv_raw = assets.proprio_curv_sign * body.joint_angles / assets.body_params.mechanics.segment_length
        b_curv = b_curv + b_alpha * (curv_raw - b_curv)
        mem_g = mem_g.at[assets.sensory_maps.b_indices].add(
            b_gains_18 * jnp.maximum(jnp.tanh(assets.sensory_maps.b_dorsal_sign * (assets.sensory_maps.b_receptive_weights @ b_curv) / s_cfg.curvature_reference_per_m), 0.0)
        )
        a_curv = a_curv + a_alpha * (curv_raw - a_curv)
        mem_g = mem_g.at[assets.a_indices].add(
            a_gains_21 * jnp.maximum(jnp.tanh(assets.a_dorsal_sign * (assets.a_receptive_weights @ a_curv) / s_cfg.curvature_reference_per_m), 0.0)
        )
        head_raw = assets.sensory_maps.head_weights @ curv_raw / s_cfg.curvature_reference_per_m
        head_f = head_f + s_alpha * (head_raw - head_f)
        mem_g = mem_g.at[assets.sensory_maps.smdd_indices].add(smdd_g_nS * jnp.maximum(jnp.tanh(-head_f), 0.0))
        mem_g = mem_g.at[assets.smdv_indices].add(smdv_g_nS * jnp.maximum(jnp.tanh(head_f), 0.0))
        brain1, mod1 = advance_h31_with_modulators(
            brain, mod, net, mp, mod_assets, dt_s, sub, cfg,
            base_membrane_input=MembraneConductanceInput(mem_g, mem.weighted_reversal_pA),
            enable_tyramine=True, enable_peptides=True,
        )
        rel = jax.nn.sigmoid((brain1.voltage_mV - nmj_thr) / rel_slope)
        muscles = jnp.clip(jax.nn.sigmoid(((signed_nmj @ rel) / nmj_denom - m_thr_vec) / m_slope), 1e-5, 1.0 - 1e-5)
        dorsal, ventral = project_muscles_to_joints(muscles, assets.muscle_projection)
        body1 = muscle_body_step(body, assets.body_params, dorsal, ventral, dt_s)
        return (brain1, mod1, body1, sens1, b_curv, a_curv, head_f), brain1.voltage_mV

    _, v_all = jax.lax.scan(_step, (brain, mod, body, sens, curv0, curv0, head0), None, length=n_steps)
    v_np = np.asarray(v_all, dtype=np.float64)
    v_pre, v_post = v_np[i_pre], v_np[i_post]
    v_rest = np.asarray(assets.v_rest_iso, dtype=np.float64)
    r_thr = np.asarray(net.release_threshold_mV, dtype=np.float64)
    r_sl = np.asarray(net.release_slope_mV, dtype=np.float64)

    def _rel(v):
        return 1.0 / (1.0 + np.exp(-np.clip((v - r_thr) / np.maximum(r_sl, 1e-6), -60.0, 60.0)))

    rel_pre, rel_post = _rel(v_pre), _rel(v_post)
    targets = [
        "BAGL", "BAGR", "ADLL", "ADLR", "AQR", "ADFL", "ADFR",
        "AWCL", "AWCR", "AWAL", "AWAR", "ASEL", "ASER",
        "AIBL", "AIBR", "AVAL", "AVAR", "AVDL", "AVDR",
        "RIML", "RIMR", "AVBL", "AVBR", "RIH", "OLQVR",
    ]
    rows = []
    for nm in targets:
        j = ids.index(nm)
        rows.append({
            "neuron": nm,
            "V_rest_iso": round(float(v_rest[j]), 2),
            "rel_thr": round(float(r_thr[j]), 2),
            "margin_mV": round(float(r_thr[j] - v_rest[j]), 2),
            "V_pre_8p5": round(float(v_pre[j]), 2),
            "rel_pre_8p5": round(float(rel_pre[j]), 3),
            "V_post_23": round(float(v_post[j]), 2),
            "rel_post_23": round(float(rel_post[j]), 3),
        })

    core_v2_rest = {
        nm: round(float(v_rest[ids.index(nm)]), 2)
        for nm in ("ASEL", "ASER", "AVAL", "AVBL", "RIML", "AVDL", "AIBL", "AWCL", "AWAL")
    }
    return {
        "file": path,
        "core_fit": d["core_fit"],
        "release_slope_mV": round(float(r_sl[0]), 3),
        "n_params_gt_1sd": sum(1 for r in param_rows if r["gt_1sd"]),
        "n_params_near_bound": sum(1 for r in param_rows if r["near_bound"]),
        "fitted_params": sorted(param_rows, key=lambda r: -abs(r["z_sd"])),
        "core_v2_v_rest_iso_mV": core_v2_rest,
        "n_depol_gt_20mV_pre_8p5": int(np.sum((v_pre - v_rest) > 20.0)),
        "n_depol_gt_20mV_post_23": int(np.sum((v_post - v_rest) > 20.0)),
        "neurons": rows,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("ckpt")
    a = ap.parse_args()
    print(json.dumps(inspect(a.ckpt), indent=2))


if __name__ == "__main__":
    main()
