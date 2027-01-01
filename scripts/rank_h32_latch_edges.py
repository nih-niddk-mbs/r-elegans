"""Fast analytical chemical-edge current ranking & polarity audit at t=23.0 s (read-only, no training).

Runs ONE 24 s intact rollout of a unified 93-D checkpoint, snapshots all 302 neuron voltages at
t=23.0 s (9 s after salt washout), computes exact chemical synaptic current
    I_ij = g_ij * sigmoid((V_j - V_thr_j) / slope_j) * (E_ij - V_i)   [pA]
for all chemical edges, and cross-references r_elegans/assets/edge_polarity_v1.npz.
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


def analyze(path: str, snap_s: float = 23.0) -> dict:
    d = json.load(open(path))
    z_full = jnp.asarray(d["z"], dtype=jnp.float64)
    dt_s = float(d["dt_s"])
    sub = int(d["brain_substeps"])
    n_steps = int(round((snap_s + 0.05) / dt_s))
    cfg = H31NetworkConfig()

    d_core = json.load(open(d["core_fit"]))
    base_net, _ = build_h31_network_from_core_sample(sample_from_fit(d_core, 0), cfg)
    assets = build_worm_static_assets(base_net, medium="agar", proprio_mode="boyle2012")
    mod_assets = load_molecular_modulator_assets()
    world = _seq_world()
    ids = list(load_builtin_model().neuron_ids)

    priors = circuit_priors_bidir()
    vals = decode_circuit_z(z_full[:67], priors)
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
    _, _, _, _, rel_off_awc = decode_steer_z(z_full[88:93])
    rt = jnp.where(assets.awc_mask > 0.5, assets.v_rest_iso + rel_off_awc, rt)
    net = net._replace(release_threshold_mV=rt)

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
        return (brain1, mod1, body1, sens1, b_curv, a_curv, head_f), None

    (brain_end, _, _, _, _, _, _), _ = jax.lax.scan(
        _step, (brain, mod, body, sens, curv0, curv0, head0), None, length=n_steps
    )
    V = np.asarray(brain_end.voltage_mV, dtype=np.float64)
    g_c = np.asarray(net.chemical_g_nS, dtype=np.float64)
    E_c = np.asarray(net.synapse_reversal_mV, dtype=np.float64)
    r_thr = np.asarray(net.release_threshold_mV, dtype=np.float64)
    r_sl = np.asarray(net.release_slope_mV, dtype=np.float64)
    v_rest = np.asarray(assets.v_rest_iso, dtype=np.float64)
    rel_j = 1.0 / (1.0 + np.exp(-np.clip((V - r_thr) / np.maximum(r_sl, 1e-6), -60.0, 60.0)))
    # Current I[dst, src] in pA (nS * mV = pA): positive = depolarizing
    I = g_c * rel_j[None, :] * (E_c - V[:, None])

    pol_path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "r_elegans", "assets", "edge_polarity_v1.npz")
    pol = np.load(pol_path)
    p_sign = pol["sign"]
    p_src = pol["source"]

    hubs = ["ASEL", "ASER", "AIBL", "AIBR", "AVAL", "AVAR", "RIML", "RIMR", "AVBL", "AVBR"]
    hub_ids = [ids.index(h) for h in hubs]

    # Per-hub current breakdown by polarity sign
    hub_summary = {}
    for h, hi in zip(hubs, hub_ids):
        row = I[hi]
        sg = p_sign[hi]
        hub_summary[h] = {
            "V_23_mV": round(float(V[hi]), 2),
            "V_rest_iso_mV": round(float(v_rest[hi]), 2),
            "rel_thr_mV": round(float(r_thr[hi]), 2),
            "I_exc_signed_pos_pA": round(float(row[(sg == 1) & (row > 0)].sum()), 2),
            "I_inh_signed_neg_pA": round(float(row[(sg == -1) & (row < 0)].sum()), 2),
            "I_unsigned_net_pA": round(float(row[sg == 0].sum()), 2),
            "I_total_net_pA": round(float(row.sum()), 2),
        }

    # Top 25 individual depolarizing edges into the 10 hub neurons
    hub_edges = []
    for hi in hub_ids:
        for j in np.where((g_c[hi] > 0) & (I[hi] > 0.1))[0]:
            hub_edges.append({
                "edge": f"{ids[j]}->{ids[hi]}",
                "I_pA": round(float(I[hi, j]), 2),
                "g_nS": round(float(g_c[hi, j]), 3),
                "rel_src": round(float(rel_j[j]), 3),
                "E_mV": round(float(E_c[hi, j]), 1),
                "pol_sign": int(p_sign[hi, j]),
                "pol_src": int(p_src[hi, j]),
            })
    hub_edges.sort(key=lambda r: -r["I_pA"])

    # Top 20 unsigned (pol_sign==0) depolarizing edges across the ENTIRE 302-neuron graph
    u_dst, u_src = np.where((g_c > 0) & (p_sign == 0))
    u_list = []
    for di, si in zip(u_dst, u_src):
        cur = float(I[di, si])
        if abs(cur) > 0.5:
            u_list.append({
                "edge": f"{ids[si]}->{ids[di]}",
                "I_pA": round(cur, 2),
                "g_nS": round(float(g_c[di, si]), 3),
                "E_mV": round(float(E_c[di, si]), 1),
                "rel_src": round(float(rel_j[si]), 3),
            })
    u_list.sort(key=lambda r: -abs(r["I_pA"]))

    # Top 20 global presynaptic neurons ranked by total depolarizing current sent across all 302 targets
    out_dep = np.maximum(I, 0.0).sum(axis=0)
    top_src = np.argsort(-out_dep)[:20]
    top_drivers = [
        {
            "neuron": ids[int(j)],
            "out_exc_pA": round(float(out_dep[j]), 1),
            "V_23_mV": round(float(V[j]), 2),
            "V_rest_iso_mV": round(float(v_rest[j]), 2),
            "rel_src": round(float(rel_j[j]), 3),
        }
        for j in top_src
    ]

    return {
        "file": path,
        "snap_s": snap_s,
        "n_neurons_depol_gt_20mV": int(np.sum((V - v_rest) > 20.0)),
        "hub_summary": hub_summary,
        "top_25_hub_depol_edges": hub_edges[:25],
        "top_20_unsigned_edges_global": u_list[:20],
        "top_20_global_exc_drivers": top_drivers,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("ckpt")
    ap.add_argument("--snap-s", type=float, default=23.0)
    a = ap.parse_args()
    print(json.dumps(analyze(a.ckpt, a.snap_s), indent=2))


if __name__ == "__main__":
    main()
