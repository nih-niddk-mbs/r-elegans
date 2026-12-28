"""Read-only 1-minute voltage & release-margin diagnostic for H3.2 single-vector checkpoints.

Prints mean voltage (mV), release threshold (mV), release fraction sigmoid((V-thr)/slope), and
peak-to-peak swing for every key switching hub under Forage (5 uM diacetyl), Escape (250 mM NaCl),
and Stop (50 mM NaCl).
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys

import jax
import jax.numpy as jnp
import numpy as np

jax.config.update("jax_enable_x64", True)

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ablate_core_h31 import sample_from_fit
from train_h32_biounify import decode_peptide_subset_z
from r_elegans.body.actuation import initialize_muscle_body, muscle_body_step
from r_elegans.body.embodied_sensory import (
    EmbodiedSensoryConfig,
    initial_embodied_sensory_state,
    transduce_sensory_signals,
)
from r_elegans.body.h31_worm import (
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
    advance_h31_with_modulators,
    initial_molecular_modulator_params,
    initial_molecular_modulator_state,
    load_molecular_modulator_assets,
)
from r_elegans.model import load_builtin_model
from train_h32_biounify import (
    _pathway_neuron_indices,
    decode_tyramine_z,
    make_train_worlds,
)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--n-steps", type=int, default=None)
    ap.add_argument("--substeps", type=int, default=None)
    a = ap.parse_args()

    d = json.load(open(a.ckpt))
    z = jnp.asarray(d["z"], dtype=jnp.float64)
    enable_ta = bool(d.get("enable_tyramine", True))
    enable_pep = bool(d.get("enable_peptides", False))
    enable_pr = bool(d.get("enable_pathway_rel", False))
    dt_s = float(d.get("dt_s", 0.004))
    substeps = int(a.substeps if a.substeps is not None else d.get("brain_substeps", 20))
    n_steps = int(a.n_steps if a.n_steps is not None else d.get("n_steps", 2500))
    stride = int(d.get("stride", 5))

    d_core = json.load(open(d["core_fit"]))
    hub_samples = json.load(open(d["hub_fits_json"])) if d.get("hub_fits_json") else None
    base_net, _ = build_h31_network_from_core_sample(
        sample_from_fit(d_core, 0), H31NetworkConfig(), hub_samples=hub_samples
    )
    assets = build_worm_static_assets(base_net, medium="agar", proprio_mode="boyle2012")
    mod_assets = load_molecular_modulator_assets()

    priors = circuit_priors_bidir()
    vals = decode_circuit_z(z[:67], priors)
    net, sp, nmj_gain, nmj_thr, rel_slope, m_params = apply_circuit_params(vals, assets)
    pidx = _pathway_neuron_indices()
    cursor = 67
    mp = initial_molecular_modulator_params(mod_assets, g_lgc55_avb_nS=0.0, g_lgc55_head_nS=0.0, peptide_unit_nS=0.0)
    if enable_ta:
        lg_avb, lg_head, l_tau = decode_tyramine_z(z[cursor : cursor + 3])
        mp = mp._replace(tyramine=mp.tyramine._replace(log_g_avb_nS=lg_avb, log_g_head_nS=lg_head, log_tau_ta_s=l_tau))
        cursor += 3
    if enable_pep:
        raw_exc, raw_inh, l_tau_p, l_unit = decode_peptide_subset_z(z[cursor : cursor + 14], len(mod_assets.peptide_source_index))
        mp = mp._replace(
            peptides=mp.peptides._replace(
                raw_exc_weight=raw_exc, raw_inh_weight=raw_inh, log_tau_pep_s=l_tau_p, log_unit_nS=l_unit
            )
        )
        cursor += 14
    if enable_pr:
        pr_rng = float(d.get("pathway_rel_range_mV", 12.0))
        pr = pr_rng * jnp.clip(z[cursor : cursor + 4], -3.5, 3.5) / 3.5
        rt = net.release_threshold_mV
        rt = rt.at[pidx["AWA"]].add(pr[0]).at[pidx["AIY"]].add(pr[1]).at[pidx["ASE"]].add(pr[2]).at[pidx["AIB"]].add(pr[3])
        net = net._replace(release_threshold_mV=rt)

    chem_g_nS = sp[0]
    chemo_tonic = 0.50 + 0.50 * jax.nn.sigmoid(sp[1])
    b_db_g, b_vb_g, b_tau_s = sp[2], sp[3], jnp.clip(sp[4], 0.005, 0.5)
    dva_g_nS, smdd_g_nS, smdv_g_nS, smd_tau_s = sp[5], sp[6], sp[7], jnp.clip(sp[8], 0.01, 0.6)
    a_da_g, a_va_g, a_tau_s = vals[63], vals[64], jnp.clip(vals[65], 0.005, 0.5)
    a_gains_21 = jnp.where(assets.da_local_mask > 0.5, a_da_g, a_va_g)
    b_gains_18 = jnp.where(assets.db_local_mask > 0.5, b_db_g, b_vb_g)
    b_alpha = -jnp.expm1(-dt_s / b_tau_s)
    a_alpha = -jnp.expm1(-dt_s / a_tau_s)
    s_alpha = -jnp.expm1(-dt_s / smd_tau_s)

    eff_nmj_w = assets.nmj_weights * nmj_gain[None, :]
    nmj_denom = jnp.maximum(eff_nmj_w.sum(axis=1), 1.0)
    signed_nmj = eff_nmj_w * assets.nmj_signs
    m_thr_vec = jnp.where(assets.dorsal_muscle_mask > 0.5, m_params[0], m_params[1])
    m_slope = jnp.maximum(m_params[2], 0.10)
    s_cfg = EmbodiedSensoryConfig(chemical_gain_nS=1.0, b_bend_gain_nS=0.0, dva_gain_nS=1.0, smdd_gain_nS=0.0)
    cfg = H31NetworkConfig()

    def _run_world(world):
        brain0 = initial_h31_network_state(net, cfg)
        mod0 = initial_molecular_modulator_state()
        body0 = initialize_muscle_body(12)
        body0 = body0._replace(joint_angles=0.05 * jnp.sin(2.0 * math.pi * jnp.arange(11, dtype=jnp.float64) / 11.0))
        sens0 = initial_embodied_sensory_state(body0, assets.body_params, world, s_cfg)
        curv0 = assets.proprio_curv_sign * body0.joint_angles / assets.body_params.mechanics.segment_length
        head0 = assets.sensory_maps.head_weights @ curv0 / s_cfg.curvature_reference_per_m
        occ0 = sens0.receptor

        def _step(st, _):
            b, m, body, sens, bc, ac, hf = st
            sens1, mem, _ = transduce_sensory_signals(
                sens, body, assets.body_params, world, assets.sensory_maps, dt_s, s_cfg,
                gain_multipliers=jnp.array([chem_g_nS * (1.0 - chemo_tonic), 0.0, dva_g_nS], dtype=jnp.float64),
            )
            tr = sens1.receptor - occ0
            signed_t = jnp.array([tr[0], tr[0], -tr[1], -tr[1], tr[2], -tr[2]])
            mem_g = mem.conductance_nS.at[assets.sensory_maps.chemical_indices].add(chem_g_nS * chemo_tonic * jnp.maximum(signed_t, 0.0))
            cr = assets.proprio_curv_sign * body.joint_angles / assets.body_params.mechanics.segment_length
            bc1 = bc + b_alpha * (cr - bc)
            ba = jnp.maximum(jnp.tanh(assets.sensory_maps.b_dorsal_sign * (assets.sensory_maps.b_receptive_weights @ bc1) / s_cfg.curvature_reference_per_m), 0.0)
            mem_g = mem_g.at[assets.sensory_maps.b_indices].add(b_gains_18 * ba)
            ac1 = ac + a_alpha * (cr - ac)
            aa = jnp.maximum(jnp.tanh(assets.a_dorsal_sign * (assets.a_receptive_weights @ ac1) / s_cfg.curvature_reference_per_m), 0.0)
            mem_g = mem_g.at[assets.a_indices].add(a_gains_21 * aa)
            hf1 = hf + s_alpha * ((assets.sensory_maps.head_weights @ cr / s_cfg.curvature_reference_per_m) - hf)
            mem_g = mem_g.at[assets.sensory_maps.smdd_indices].add(smdd_g_nS * jnp.maximum(jnp.tanh(-hf1), 0.0))
            mem_g = mem_g.at[assets.smdv_indices].add(smdv_g_nS * jnp.maximum(jnp.tanh(hf1), 0.0))
            b1, m1 = advance_h31_with_modulators(
                b, m, net, mp, mod_assets, dt_s, substeps, cfg,
                base_membrane_input=MembraneConductanceInput(mem_g, mem.weighted_reversal_pA),
                enable_tyramine=enable_ta, enable_peptides=False,
            )
            rel = jax.nn.sigmoid((b1.voltage_mV - nmj_thr) / rel_slope)
            muscles = jnp.clip(jax.nn.sigmoid(((signed_nmj @ rel) / nmj_denom - m_thr_vec) / m_slope), 1e-5, 1.0 - 1e-5)
            d_act, v_act = project_muscles_to_joints(muscles, assets.muscle_projection)
            body1 = muscle_body_step(body, assets.body_params, d_act, v_act, dt_s)
            return (b1, m1, body1, sens1, bc1, ac1, hf1), None

        def _chunk(st, _):
            st1, _ = jax.lax.scan(_step, st, None, length=stride)
            return st1, st1[0].voltage_mV

        _, v_t = jax.lax.scan(_chunk, (brain0, mod0, body0, sens0, curv0, curv0, head0), None, length=n_steps // stride)
        return v_t

    ids = list(load_builtin_model().neuron_ids)
    groups = {
        "AWA": [ids.index(n) for n in ("AWAL", "AWAR")],
        "AWC": [ids.index(n) for n in ("AWCL", "AWCR")],
        "ASEL": [ids.index("ASEL")],
        "ASER": [ids.index("ASER")],
        "AIY": [ids.index(n) for n in ("AIYL", "AIYR")],
        "AIB": [ids.index(n) for n in ("AIBL", "AIBR")],
        "RIM": [ids.index(n) for n in ("RIML", "RIMR")],
        "AVB": [ids.index(n) for n in ("AVBL", "AVBR")],
        "AVA": [ids.index(n) for n in ("AVAL", "AVAR")],
        "AVD": [ids.index(n) for n in ("AVDL", "AVDR")],
        "DB": [i for i, n in enumerate(ids) if n.startswith("DB")],
        "VB": [i for i, n in enumerate(ids) if n.startswith("VB")],
        "DA": [i for i, n in enumerate(ids) if n.startswith("DA")],
        "VA": [i for i, n in enumerate(ids) if n.startswith("VA")],
    }
    w_f, w_e, w_s = make_train_worlds()
    i0 = min(int(round(3.0 / (dt_s * stride))), max(0, (n_steps // stride) - 2))
    rt_np = np.asarray(net.release_threshold_mV)
    rs_val = float(np.mean(np.asarray(net.release_slope_mV)))
    print(f"Checkpoint: {a.ckpt} | release_slope_mV={rs_val:.3f}")
    print(f"a_da_g={float(a_da_g):.3f} nS | a_va_g={float(a_va_g):.3f} nS | b_db_g={float(b_db_g):.3f} nS | b_vb_g={float(b_vb_g):.3f} nS")
    print(
        f"chem_g={float(chem_g_nS):.3f} nS | nmj_thr_mean={float(np.mean(np.asarray(nmj_thr))):.2f} mV | "
        f"rel_slope_mean={float(np.mean(np.asarray(rel_slope))):.2f} mV"
    )
    print(f"{'Hub':6s} | {'V_thr':>6s} | {'Forage (mV,p2p,rel)':>22s} | {'Escape (mV,p2p,rel)':>22s} | {'Stop (mV,p2p,rel)':>22s}")
    vf = np.asarray(jax.jit(_run_world)(w_f))[i0:]
    ve = np.asarray(jax.jit(_run_world)(w_e))[i0:]
    vs = np.asarray(jax.jit(_run_world)(w_s))[i0:]
    for name, idx in groups.items():
        thr = float(np.mean(rt_np[idx]))
        cols = []
        for arr in (vf, ve, vs):
            sub = np.mean(arr[:, idx], axis=1)
            mv = float(np.mean(sub))
            p2p = float(np.max(sub) - np.min(sub))
            rel = 1.0 / (1.0 + math.exp(-np.clip((mv - thr) / max(rs_val, 1e-4), -30, 30)))
            cols.append(f"{mv:6.1f} ({p2p:4.1f}, r={rel:.2f})")
        print(f"{name:6s} | {thr:6.1f} | {cols[0]:>22s} | {cols[1]:>22s} | {cols[2]:>22s}")


if __name__ == "__main__":
    main()
