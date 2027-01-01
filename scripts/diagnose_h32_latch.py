"""Direct mechanistic test of the post-salt-washout RIM latch in unified 93-D worms.

Does NOT train anything. Runs ONE static 93-D checkpoint through the 24 s H1.2 switching sequence and
prints V_m of ASEL, ASER, AIB, AVA, RIM, AVB plus sensory occupancy/adapted/response, ta_level, and
angle range at t = 5.5 (forage1), 8.5 (stop1), 13.5 (salt ON), 16.5 (salt OFF 2.5 s), and 23.0 s (forage2).

Also runs 4 causal latch tests (all in-memory, zero weight edits):
  1. intact (baseline)
  2. zero_peptides (enable_peptides=False)
  3. zero_tyramine (zero_tyramine=True)
  4. reset_sensory_at_14s (verify whether any sensory/adaptation tail holds RIM up)
  5. clamp_rim_rest_at_14s (brief 0.5 s hyperpolarizing reset to RIM to test true bistability vs tonic drive!)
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
from train_h32_unified_93d import decode_steer_z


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


def trace_one(path: str, mode: str = "intact") -> dict:
    d = json.load(open(path))
    z_full = jnp.asarray(d["z"], dtype=jnp.float64)
    dt_s = float(d["dt_s"])
    sub = int(d["brain_substeps"])
    n_steps = int(round(24.0 / dt_s))
    cfg = H31NetworkConfig()

    d_core = json.load(open(d["core_fit"]))
    base_net, _ = build_h31_network_from_core_sample(sample_from_fit(d_core, 0), cfg)
    assets = build_worm_static_assets(base_net, medium="agar", proprio_mode="boyle2012")
    mod_assets = load_molecular_modulator_assets()
    world = _seq_world()

    ids = list(load_builtin_model().neuron_ids)
    hub_idx = {
        k: jnp.asarray([ids.index(a), ids.index(b)], dtype=jnp.int32)
        for k, (a, b) in {
            "ASEL": ("ASEL", "ASEL"),
            "ASER": ("ASER", "ASER"),
            "AIB": ("AIBL", "AIBR"),
            "AVA": ("AVAL", "AVAR"),
            "RIM": ("RIML", "RIMR"),
            "AVB": ("AVBL", "AVBR"),
        }.items()
    }

    priors = circuit_priors_bidir()
    vals = decode_circuit_z(z_full[:67], priors)
    net, sp, nmj_gain, nmj_thr, rel_slope, m_params = apply_circuit_params(vals, assets)
    pidx = _pathway_neuron_indices()

    mp = initial_molecular_modulator_params(mod_assets, g_lgc55_avb_nS=0.0, g_lgc55_head_nS=0.0, peptide_unit_nS=0.0)
    lg_avb, lg_head, l_tau = decode_tyramine_z(z_full[67:70])
    mp = mp._replace(tyramine=mp.tyramine._replace(log_g_avb_nS=lg_avb, log_g_head_nS=lg_head, log_tau_ta_s=l_tau))
    r_exc, r_inh, l_ptau, p_unit = decode_peptide_subset_z(z_full[70:84], mod_assets.n_peptide_pairs)
    mp = mp._replace(
        peptide=mp.peptide._replace(raw_exc=r_exc, raw_inh=r_inh, log_tau_s=l_ptau),
        peptide_unit_nS=p_unit,
    )
    pr = 35.0 * jnp.clip(z_full[84:88], -3.5, 3.5) / 3.5
    rt = net.release_threshold_mV
    for k, i in (("AWA", 0), ("AIY", 1), ("ASE", 2), ("AIB", 3)):
        rt = rt.at[pidx[k]].add(pr[i])
    _, _, _, _, rel_off_awc = decode_steer_z(z_full[88:93])
    rt = jnp.where(assets.awc_mask > 0.5, assets.v_rest_iso + rel_off_awc, rt)
    net = net._replace(release_threshold_mV=rt)

    net_cut = net
    sens_idx = jnp.asarray([ids.index(n) for n in ("ASEL", "ASER", "AWAL", "AWAR", "AWCL", "AWCR")], dtype=jnp.int32)
    cmd_idx = jnp.asarray([ids.index(n) for n in ("AVAL", "AVAR", "AVBL", "AVBR", "AVDL", "AVDR", "AVEL", "AVER", "RIML", "RIMR", "AIBL", "AIBR")], dtype=jnp.int32)
    if mode in ("cut_aser_out", "cut_aib_out", "cut_rim_out", "cut_ava_out", "cut_avb_out", "cut_aib_rim", "cut_cmd_internal", "cut_inter_to_sens", "cut_sens_to_inter"):
        g_c = net.chemical_g_nS
        if mode == "cut_aser_out":
            g_c = g_c.at[:, hub_idx["ASER"]].set(0.0)
        elif mode == "cut_aib_out":
            g_c = g_c.at[:, hub_idx["AIB"]].set(0.0)
        elif mode == "cut_rim_out":
            g_c = g_c.at[:, hub_idx["RIM"]].set(0.0)
        elif mode == "cut_ava_out":
            g_c = g_c.at[:, hub_idx["AVA"]].set(0.0)
        elif mode == "cut_avb_out":
            g_c = g_c.at[:, hub_idx["AVB"]].set(0.0)
        elif mode == "cut_aib_rim":
            g_c = g_c.at[jnp.ix_(hub_idx["RIM"], hub_idx["AIB"])].set(0.0)
            g_c = g_c.at[jnp.ix_(hub_idx["AIB"], hub_idx["RIM"])].set(0.0)
        elif mode == "cut_cmd_internal":
            g_c = g_c.at[jnp.ix_(cmd_idx, cmd_idx)].set(0.0)
        elif mode == "cut_inter_to_sens":
            g_c = g_c.at[sens_idx, :].set(0.0)
        elif mode == "cut_sens_to_inter":
            g_c = g_c.at[:, sens_idx].set(0.0)
        net_cut = net._replace(chemical_g_nS=g_c)

    use_ta = mode != "zero_tyramine"
    use_pep = mode != "zero_peptides"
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
    v_rest_rim = float(jnp.mean(brain.voltage_mV[hub_idx["RIM"]]))

    eff_nmj_w = assets.nmj_weights * nmj_gain[None, :]
    nmj_denom = jnp.maximum(eff_nmj_w.sum(axis=1), 1.0)
    signed_nmj = eff_nmj_w * assets.nmj_signs
    m_thr_vec = jnp.where(assets.dorsal_muscle_mask > 0.5, m_params[0], m_params[1])
    m_slope = jnp.maximum(m_params[2], 0.10)
    b_alpha = -jnp.expm1(-dt_s / b_tau_s)
    a_alpha = -jnp.expm1(-dt_s / a_tau_s)
    s_alpha = -jnp.expm1(-dt_s / smd_tau_s)

    def _step(carry, t_idx):
        brain, mod, body, sens, b_curv, a_curv, head_f = carry
        t_s = t_idx * dt_s
        if mode == "reset_sensory_at_14s":
            sens = jax.lax.cond(
                t_idx == int(round(14.0 / dt_s)),
                lambda s: s._replace(receptor=occ0, adapted=occ0),
                lambda s: s,
                sens,
            )
        sens1, mem, obs = transduce_sensory_signals(
            sens, body, assets.body_params, world, assets.sensory_maps, dt_s, s_cfg,
            gain_multipliers=jnp.array([chem_g_nS * (1.0 - chemo_tonic), 0.0, dva_g_nS], dtype=jnp.float64),
        )
        tonic_resp = sens1.receptor - occ0
        signed_tonic = jnp.array([tonic_resp[0], tonic_resp[0], -tonic_resp[1], -tonic_resp[1], tonic_resp[2], -tonic_resp[2]])
        mem_g = mem.conductance_nS.at[assets.sensory_maps.chemical_indices].add(chem_g_nS * chemo_tonic * jnp.maximum(signed_tonic, 0.0))
        mem_wr = mem.weighted_reversal_pA

        curv_raw = assets.proprio_curv_sign * body.joint_angles / assets.body_params.mechanics.segment_length
        b_curv = b_curv + b_alpha * (curv_raw - b_curv)
        b_act = jnp.maximum(jnp.tanh(assets.sensory_maps.b_dorsal_sign * (assets.sensory_maps.b_receptive_weights @ b_curv) / s_cfg.curvature_reference_per_m), 0.0)
        mem_g = mem_g.at[assets.sensory_maps.b_indices].add(b_gains_18 * b_act)

        a_curv = a_curv + a_alpha * (curv_raw - a_curv)
        a_act = jnp.maximum(jnp.tanh(assets.a_dorsal_sign * (assets.a_receptive_weights @ a_curv) / s_cfg.curvature_reference_per_m), 0.0)
        mem_g = mem_g.at[assets.a_indices].add(a_gains_21 * a_act)

        head_raw = assets.sensory_maps.head_weights @ curv_raw / s_cfg.curvature_reference_per_m
        head_f = head_f + s_alpha * (head_raw - head_f)
        mem_g = mem_g.at[assets.sensory_maps.smdd_indices].add(smdd_g_nS * jnp.maximum(jnp.tanh(-head_f), 0.0))
        mem_g = mem_g.at[assets.smdv_indices].add(smdv_g_nS * jnp.maximum(jnp.tanh(head_f), 0.0))

        # Test true bistability: briefly pull RIM back to rest during t=[14.0, 14.5] s ONLY
        if mode == "pulse_rim_rest_at_14s":
            in_pulse = (t_s >= 14.0) & (t_s <= 14.5)
            g_pulse = jnp.where(in_pulse, 50.0, 0.0)
            mem_g = mem_g.at[hub_idx["RIM"]].add(g_pulse)
            mem_wr = mem_wr.at[hub_idx["RIM"]].add(g_pulse * v_rest_rim)

        # Cut chemical synapses, targeted chemical pathway, gap junctions, or all connectivity+input at t >= 14.0 s
        net_step = net
        if mode in ("cut_aser_out", "cut_aib_out", "cut_rim_out", "cut_ava_out", "cut_avb_out", "cut_aib_rim", "cut_cmd_internal", "cut_inter_to_sens", "cut_sens_to_inter"):
            net_step = jax.lax.cond(t_s >= 14.0, lambda _: net_cut, lambda _: net, None)
        if mode in ("zero_chem_syn_at_14s", "zero_all_conn_at_14s", "isolate_cells_at_14s"):
            net_step = jax.lax.cond(
                t_s >= 14.0,
                lambda n: n._replace(chemical_g_nS=jnp.zeros_like(n.chemical_g_nS)),
                lambda n: n,
                net_step,
            )
        if mode in ("zero_gap_at_14s", "zero_all_conn_at_14s", "isolate_cells_at_14s"):
            net_step = jax.lax.cond(
                t_s >= 14.0,
                lambda n: n._replace(gap_g_nS=jnp.zeros_like(n.gap_g_nS)),
                lambda n: n,
                net_step,
            )
        if mode == "isolate_cells_at_14s":
            mem_g = jnp.where(t_s >= 14.0, jnp.zeros_like(mem_g), mem_g)
            mem_wr = jnp.where(t_s >= 14.0, jnp.zeros_like(mem_wr), mem_wr)

        brain1, mod1 = advance_h31_with_modulators(
            brain, mod, net_step, mp, mod_assets, dt_s, sub, cfg,
            base_membrane_input=MembraneConductanceInput(mem_g, mem_wr),
            enable_tyramine=use_ta, enable_peptides=use_pep,
        )
        rel = jax.nn.sigmoid((brain1.voltage_mV - nmj_thr) / rel_slope)
        drive = (signed_nmj @ rel) / nmj_denom
        muscles = jnp.clip(jax.nn.sigmoid((drive - m_thr_vec) / m_slope), 1e-5, 1.0 - 1e-5)
        dorsal, ventral = project_muscles_to_joints(muscles, assets.muscle_projection)
        body1 = muscle_body_step(body, assets.body_params, dorsal, ventral, dt_s)

        v_hubs = jnp.array([jnp.mean(brain1.voltage_mV[hub_idx[k]]) for k in ("ASEL", "ASER", "AIB", "AVA", "RIM", "AVB")])
        rec_salt = sens1.receptor[2]
        adp_salt = sens1.adapted[2]
        ang_max = jnp.max(jnp.abs(body1.joint_angles))
        return (brain1, mod1, body1, sens1, b_curv, a_curv, head_f), (v_hubs, rec_salt, adp_salt, mod1.ta_level, ang_max)

    _, (v_t, rec_t, adp_t, ta_t, ang_t) = jax.lax.scan(
        _step, (brain, mod, body, sens, curv0, curv0, head0), jnp.arange(n_steps)
    )
    v_np, rec_np, adp_np, ta_np, ang_np = map(np.asarray, (v_t, rec_t, adp_t, ta_t, ang_t))
    snaps = {}
    for label, ts in (("forage1_5p5s", 5.5), ("stop1_8p5s", 8.5), ("saltON_13p5s", 13.5), ("saltOFF_16p5s", 16.5), ("forage2_23p0s", 23.0)):
        i = min(int(round(ts / dt_s)), n_steps - 1)
        snaps[label] = {
            "V_mV": {k: round(float(v_np[i, j]), 2) for j, k in enumerate(("ASEL", "ASER", "AIB", "AVA", "RIM", "AVB"))},
            "salt_rec": round(float(rec_np[i]), 4),
            "salt_adp": round(float(adp_np[i]), 4),
            "ta": round(float(ta_np[i]), 4),
            "max_ang": round(float(ang_np[i]), 4),
        }
    return {"file": path, "mode": mode, "v_rest_rim": round(v_rest_rim, 2), "snapshots": snaps}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("ckpt")
    ap.add_argument(
        "--modes",
        nargs="+",
        default=["zero_chem_syn_at_14s", "zero_gap_at_14s", "zero_all_conn_at_14s", "isolate_cells_at_14s"],
    )
    a = ap.parse_args()
    print(json.dumps([trace_one(a.ckpt, m) for m in a.modes], indent=2))


if __name__ == "__main__":
    main()
