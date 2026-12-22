"""H3.2 Single-Vector Biological Forage + Stop + Escape Trainer (NO state machines, 0 pA!).

One single static biological parameter vector controls the entire 302-neuron H3.1 conductance
network across ALL conditions simultaneously:
  - 67 circuit params from ``circuit_priors_bidir()`` (all floating under priors).
  - +3 molecular RIM tyramine -> LGC-55 Cl- channel params (Pirri et al. 2009, Neuron 62(4):526-538,
    doi:10.1016/j.neuron.2009.04.013): log_g_avb_nS, log_g_head_nS, log_tau_ta_s (when --enable-tyramine=1).
    When --enable-tyramine=0, LGC-55 conductances are held at 0.0 nS as the matched negative control.

Neuropeptide pairs (269 x 2 = 538 params in extrasynaptic_v1.npz) are held at 0.0 nS in this first
4-hour Stage-1 screen to isolate the minimal documented RIM -> LGC-55 switching pathway without
swamping the CMA-ES budget (stated explicitly per H3.1).

Zero engineered state machines (no m_esc, no m_omega, no m_swim, no vector blending, no timers).
Zero external current injection (0 pA on all 302 neurons).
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
from r_elegans.body.embodied_sensory import (
    ChemicalBathSchedule,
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
from r_elegans.body.actuation import initialize_muscle_body, muscle_body_step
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
from train_h31_realistic_agar import window_bio_agar_metrics
from train_h31_swim_stage1b import save_atomic

# 3 molecular RIM tyramine -> LGC-55 priors (log_g_avb_nS, log_g_head_nS, log_tau_ta_s)
TYR_PRIOR_CENTERS = np.array([np.log(1.0), np.log(0.5), np.log(0.5)], dtype=np.float64)
TYR_PRIOR_SCALES = np.array([1.5, 1.5, 1.0], dtype=np.float64)
TYR_PARAM_NAMES = ("lgc55_g_avb_nS", "lgc55_g_head_nS", "lgc55_tau_ta_s")


def decode_tyramine_z(z_tyr: jax.Array) -> tuple[jax.Array, jax.Array, jax.Array]:
    zc = jnp.clip(z_tyr, -3.5, 3.5)
    log_g_avb = jnp.clip(TYR_PRIOR_CENTERS[0] + TYR_PRIOR_SCALES[0] * zc[0], math.log(1e-4), math.log(40.0))
    log_g_head = jnp.clip(TYR_PRIOR_CENTERS[1] + TYR_PRIOR_SCALES[1] * zc[1], math.log(1e-4), math.log(40.0))
    log_tau = jnp.clip(TYR_PRIOR_CENTERS[2] + TYR_PRIOR_SCALES[2] * zc[2], math.log(0.05), math.log(10.0))
    return log_g_avb, log_g_head, log_tau


class BioUnifyState(NamedTuple):
    brain: object
    mod: object
    body: object
    sens: object
    b_curv: jax.Array
    a_curv: jax.Array
    head_f: jax.Array


def rollout_h32_biounify(
    z_full: jax.Array,
    assets: WormStaticAssets,
    mod_assets: MolecularModulatorAssets,
    world: ChemicalBathSchedule,
    *,
    enable_tyramine: bool = True,
    dt_s: float = 0.004,
    n_steps: int = 2500,
    brain_substeps: int = 20,
    stride: int = 5,
    chemo_tonic_min: float = 0.50,
    zero_chemical: bool = False,
    zero_tyramine: bool = False,
    hold_voltage: bool = False,
    config: H31NetworkConfig = H31NetworkConfig(),
) -> dict[str, jax.Array]:
    """Single static biological parameter vector rollout (0 state machines, 0 pA injected)."""

    priors = circuit_priors_bidir()
    vals = decode_circuit_z(z_full[:67], priors)
    net, sp, nmj_gain, nmj_thr, rel_slope, m_params = apply_circuit_params(vals, assets)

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

    mp = initial_molecular_modulator_params(mod_assets, g_lgc55_avb_nS=0.0, g_lgc55_head_nS=0.0, peptide_unit_nS=0.0)
    if enable_tyramine and z_full.shape[0] >= 70:
        lg_avb, lg_head, l_tau = decode_tyramine_z(z_full[67:70])
        mp = mp._replace(tyramine=mp.tyramine._replace(log_g_avb_nS=lg_avb, log_g_head_nS=lg_head, log_tau_ta_s=l_tau))
    use_ta = bool(enable_tyramine) and (not zero_tyramine)

    s_cfg = EmbodiedSensoryConfig(chemical_gain_nS=1.0, b_bend_gain_nS=0.0, dva_gain_nS=1.0, smdd_gain_nS=0.0)
    brain0 = initial_h31_network_state(net, config)
    mod0 = initial_molecular_modulator_state()
    body0 = initialize_muscle_body(12)
    j_idx = jnp.arange(11, dtype=jnp.float64)
    body0 = body0._replace(joint_angles=0.05 * jnp.sin(2.0 * math.pi * j_idx / 11.0))
    sens0 = initial_embodied_sensory_state(body0, assets.body_params, world, s_cfg)
    curv0 = assets.proprio_curv_sign * body0.joint_angles / assets.body_params.mechanics.segment_length
    head0 = assets.sensory_maps.head_weights @ curv0 / s_cfg.curvature_reference_per_m
    occ0 = sens0.receptor

    eff_nmj_w = assets.nmj_weights * nmj_gain[None, :]
    nmj_denom = jnp.maximum(eff_nmj_w.sum(axis=1), 1.0)
    signed_nmj = eff_nmj_w * assets.nmj_signs
    m_thr_vec = jnp.where(assets.dorsal_muscle_mask > 0.5, m_params[0], m_params[1])
    m_slope = jnp.maximum(m_params[2], 0.10)

    b_alpha = -jnp.expm1(-dt_s / b_tau_s)
    a_alpha = -jnp.expm1(-dt_s / a_tau_s)
    s_alpha = -jnp.expm1(-dt_s / smd_tau_s)

    def _step(st: BioUnifyState, _):
        sens1, mem, _ = transduce_sensory_signals(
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
        base_mem = MembraneConductanceInput(mem_g, mem_wr)

        if hold_voltage:
            brain_next, mod_next = st.brain, st.mod
        else:
            brain_next, mod_next = advance_h31_with_modulators(
                st.brain, st.mod, net, mp, mod_assets, dt_s, brain_substeps, config,
                base_membrane_input=base_mem, enable_tyramine=use_ta, enable_peptides=False,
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
        return BioUnifyState(brain_next, mod_next, body_next, sens1, b_curv, a_curv, head_f), (cord_v, head_v, dv_cmd, rim_v)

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

    st0 = BioUnifyState(brain0, mod0, body0, sens0, curv0, curv0, head0)
    _, (angles, pos, head, cord_v_t, head_v_t, dv_cmd_t, rim_v_t, ta_t) = jax.lax.scan(_chunk, st0, None, length=n_steps // stride)
    return {
        "angles": angles, "pos": pos, "head": head,
        "cord_v": cord_v_t, "head_v": head_v_t, "dv_cmd": dv_cmd_t,
        "rim_v": rim_v_t, "ta_level": ta_t,
    }


def make_train_worlds() -> tuple[ChemicalBathSchedule, ChemicalBathSchedule, ChemicalBathSchedule]:
    # 1. Forage (5 uM diacetyl, neutral 50 mM NaCl)
    w_forage = ChemicalBathSchedule(
        times_s=jnp.asarray([0.0, 0.2], dtype=jnp.float64),
        concentration_um=jnp.asarray([[0.0, 0.0, 50000.0], [5.0, 0.0, 50000.0]], dtype=jnp.float64),
    )
    # 2. Aversive escape (0 uM diacetyl, 250 mM NaCl)
    w_escape = ChemicalBathSchedule(
        times_s=jnp.asarray([0.0, 0.2], dtype=jnp.float64),
        concentration_um=jnp.asarray([[0.0, 0.0, 50000.0], [0.0, 0.0, 250000.0]], dtype=jnp.float64),
    )
    # 3. Neutral stop (0 uM diacetyl, 50 mM NaCl)
    w_stop = ChemicalBathSchedule(
        times_s=jnp.asarray([0.0], dtype=jnp.float64),
        concentration_um=jnp.asarray([[0.0, 0.0, 50000.0]], dtype=jnp.float64),
    )
    return w_forage, w_escape, w_stop


def score_biounify_jax(
    z_full: jax.Array,
    assets: WormStaticAssets,
    mod_assets: MolecularModulatorAssets,
    worlds: tuple[ChemicalBathSchedule, ChemicalBathSchedule, ChemicalBathSchedule],
    *,
    enable_tyramine: bool = True,
    dt_s: float = 0.004,
    n_steps: int = 2500,
    brain_substeps: int = 20,
    stride: int = 5,
    stop_weight: float = 120.0,
    amp_weight: float = 15.0,
    ta_min_weight: float = 0.0,
) -> tuple[jax.Array, dict[str, jax.Array]]:
    """Evaluate ONE static biological vector across Forage + Escape + Stop + Sensory-Blocked."""

    w_forage, w_escape, w_stop = worlds
    sample_dt = dt_s * stride
    i0 = int(round(3.0 / sample_dt))
    i1 = int(round((n_steps * dt_s) / sample_dt))

    rf = rollout_h32_biounify(z_full, assets, mod_assets, w_forage, enable_tyramine=enable_tyramine, dt_s=dt_s, n_steps=n_steps, brain_substeps=brain_substeps, stride=stride)
    re = rollout_h32_biounify(z_full, assets, mod_assets, w_escape, enable_tyramine=enable_tyramine, dt_s=dt_s, n_steps=n_steps, brain_substeps=brain_substeps, stride=stride)
    rs = rollout_h32_biounify(z_full, assets, mod_assets, w_stop, enable_tyramine=enable_tyramine, dt_s=dt_s, n_steps=n_steps, brain_substeps=brain_substeps, stride=stride)
    rb = rollout_h32_biounify(z_full, assets, mod_assets, w_forage, enable_tyramine=enable_tyramine, zero_chemical=True, dt_s=dt_s, n_steps=n_steps, brain_substeps=brain_substeps, stride=stride)

    mf = window_bio_agar_metrics(rf["angles"], rf["pos"], rf["head"], rf["cord_v"], rf["head_v"], rf["dv_cmd"], i0, i1, sample_dt)
    me = window_bio_agar_metrics(re["angles"], re["pos"], re["head"], re["cord_v"], re["head_v"], re["dv_cmd"], i0, i1, sample_dt)
    stop_rng = jnp.max(jnp.abs(rs["angles"][i0:i1]))
    blk_rng = jnp.max(jnp.abs(rb["angles"][i0:i1]))

    fwd_f = mf["fwd_bl_s"]
    fwd_e = me["fwd_bl_s"]
    wq_f = mf["adj_wquad"]
    wq_e = me["adj_wquad"]
    freq_f = mf["dom_freq"]
    freq_e = me["dom_freq"]

    ta_e_mean = jnp.mean(re["ta_level"][i0:i1])
    # Joint loss: tunable curriculum weights (Stage 1: ignite both directions + RIM release; Stage 2: tighten stop/blk)
    loss = (
        60.0 * jnp.square(jnp.clip(0.22 - fwd_f, 0.0, 0.5))
        + 60.0 * jnp.square(jnp.clip(fwd_e + 0.22, 0.0, 0.5))
        + 25.0 * jnp.square(jnp.clip(0.55 - wq_f, 0.0, 1.5))
        + 25.0 * jnp.square(jnp.clip(wq_e + 0.55, 0.0, 1.5))
        + amp_weight * jnp.square(jnp.clip(0.22 - mf["mid_brms"], 0.0, 0.5))
        + amp_weight * jnp.square(jnp.clip(0.22 - me["mid_brms"], 0.0, 0.5))
        + 4.0 * jnp.square(freq_f - 0.85)
        + 4.0 * jnp.square(freq_e - 1.05)
        + stop_weight * jnp.square(jnp.maximum(stop_rng - 0.025, 0.0))
        + stop_weight * jnp.square(jnp.maximum(blk_rng - 0.025, 0.0))
        + ta_min_weight * jnp.square(jnp.maximum(0.10 - ta_e_mean, 0.0))
        + 0.05 * jnp.mean(jnp.square(z_full))
    )
    # Soft bonus once both directions genuinely emerge
    loss = loss - 10.0 * jnp.clip(fwd_f, 0.0, 0.30) - 10.0 * jnp.clip(-fwd_e, 0.0, 0.30)

    passed = (
        (fwd_f >= 0.12) & (fwd_e <= -0.12)
        & (wq_f >= 0.35) & (wq_e <= -0.35)
        & (stop_rng <= 0.04) & (blk_rng <= 0.04)
    ).astype(jnp.float64)

    metrics = {
        "loss": loss,
        "passed": passed,
        "fwd_f": fwd_f,
        "fwd_e": fwd_e,
        "wq_f": wq_f,
        "wq_e": wq_e,
        "freq_f": freq_f,
        "freq_e": freq_e,
        "brms_f": mf["mid_brms"],
        "brms_e": me["mid_brms"],
        "stop_rng": stop_rng,
        "blk_rng": blk_rng,
        "ta_f": jnp.mean(rf["ta_level"][i0:i1]),
        "ta_e": ta_e_mean,
        "rim_v_f": jnp.mean(rf["rim_v"][i0:i1]),
        "rim_v_e": jnp.mean(re["rim_v"][i0:i1]),
    }
    return loss, metrics


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--core-fit", required=True)
    ap.add_argument("--out-json", required=True)
    ap.add_argument("--init-json", default=None)
    ap.add_argument("--enable-tyramine", type=int, default=1)
    ap.add_argument("--seed", type=int, default=401)
    ap.add_argument("--popsize", type=int, default=128)
    ap.add_argument("--train-seconds", type=float, default=14400.0)
    ap.add_argument("--sigma0", type=float, default=0.65)
    ap.add_argument("--stop-weight", type=float, default=120.0)
    ap.add_argument("--amp-weight", type=float, default=15.0)
    ap.add_argument("--ta-min-weight", type=float, default=0.0)
    ap.add_argument("--dt-s", type=float, default=0.004)
    ap.add_argument("--n-steps", type=int, default=2500)
    ap.add_argument("--brain-substeps", type=int, default=20)
    ap.add_argument("--stride", type=int, default=5)
    a = ap.parse_args()

    enable_ta = bool(a.enable_tyramine)
    dim = 70 if enable_ta else 67
    d_core = json.load(open(a.core_fit))
    base_net, _ = build_h31_network_from_core_sample(sample_from_fit(d_core, 0), H31NetworkConfig())
    assets = build_worm_static_assets(base_net, medium="agar", proprio_mode="boyle2012")
    mod_assets = load_molecular_modulator_assets()
    worlds = make_train_worlds()

    print(
        f"H3.2 Single-Vector Biological Trainer | enable_tyramine={enable_ta} | dim={dim} | "
        f"init={a.init_json or 'zero'} | w_stop={a.stop_weight} w_amp={a.amp_weight} w_ta={a.ta_min_weight} | "
        f"seed={a.seed} popsize={a.popsize} steps={a.n_steps} train_s={a.train_seconds:.0f}"
    )
    t0 = time.time()

    @jax.jit
    def eval_pop(z_batch: jax.Array):
        return jax.vmap(
            lambda z: score_biounify_jax(
                z, assets, mod_assets, worlds, enable_tyramine=enable_ta,
                dt_s=a.dt_s, n_steps=a.n_steps, brain_substeps=a.brain_substeps, stride=a.stride,
                stop_weight=a.stop_weight, amp_weight=a.amp_weight, ta_min_weight=a.ta_min_weight,
            )
        )(z_batch)

    init_z_np = np.zeros((dim,), dtype=np.float64)
    if a.init_json:
        dj = json.load(open(a.init_json))
        raw_z = dj.get("z")
        if raw_z is None:
            raw_z = dj.get("best_z")
        if raw_z is None and dj.get("candidates"):
            raw_z = dj["candidates"][0]["z"]
        if raw_z is None:
            raise KeyError(f"Could not find z vector in {a.init_json} (keys={list(dj.keys())})")
        zr = np.asarray(raw_z, dtype=np.float64).reshape(-1)
        n_copy = min(zr.shape[0], dim)
        init_z_np[:n_copy] = zr[:n_copy]
        print(f"Loaded warm-start z ({zr.shape[0]} -> {n_copy}/{dim}) from {a.init_json}")
    init_z_np = np.clip(init_z_np, -3.5, 3.5)

    z0 = jnp.asarray(init_z_np, dtype=jnp.float64)
    l_pop, m_pop = eval_pop(jnp.repeat(z0[None, :], 2, axis=0))
    base_m = {k: round(float(v[0]), 4) for k, v in m_pop.items()}
    print(f"JIT compiled in {time.time() - t0:.1f}s | init baseline: {base_m}")

    import cma
    rng = np.random.default_rng(a.seed)
    best_loss = float(l_pop[0])
    best_z = init_z_np.copy()
    best_m = base_m
    gen = 0
    restarts = 0
    priors = circuit_priors_bidir()
    names = [p.name for p in priors] + (list(TYR_PARAM_NAMES) if enable_ta else [])

    def _save():
        shifted = [names[i] for i in range(dim) if abs(best_z[i]) > 1.0]
        payload = {
            "schema": "h32_biounify_v1",
            "core_fit": a.core_fit,
            "enable_tyramine": enable_ta,
            "dim": dim,
            "param_names": names,
            "z": best_z.tolist(),
            "shifted_gt_1sd": shifted,
            "n_shifted_gt_1sd": len(shifted),
            "best_loss": best_loss,
            "best_metrics": best_m,
            "generations_done": gen,
            "restarts_done": restarts,
            "elapsed_s": round(time.time() - t0, 2),
            "seed": a.seed,
            "popsize": a.popsize,
            "n_steps": a.n_steps,
            "dt_s": a.dt_s,
            "brain_substeps": a.brain_substeps,
            "stride": a.stride,
            "stop_weight": a.stop_weight,
            "amp_weight": a.amp_weight,
            "ta_min_weight": a.ta_min_weight,
            "peptides_held_zero_reason": "538 extra free params deferred from Stage-1 4h budget to isolate RIM->LGC-55",
        }
        save_atomic(a.out_json, payload)

    _save()
    es = cma.CMAEvolutionStrategy(
        best_z.tolist(), a.sigma0,
        {"popsize": a.popsize, "seed": a.seed, "bounds": [-3.5, 3.5], "verbose": -9},
    )
    while (time.time() - t0) < a.train_seconds:
        if es.stop():
            restarts += 1
            x_init = rng.normal(0.0, 0.3, size=dim) if (restarts % 2 == 1) else best_z.copy()
            es = cma.CMAEvolutionStrategy(
                np.clip(x_init, -3.5, 3.5).tolist(), a.sigma0,
                {"popsize": a.popsize, "seed": a.seed + 1000 * restarts, "bounds": [-3.5, 3.5], "verbose": -9},
            )
        xs = np.asarray(es.ask(), dtype=np.float64)
        losses_j, metrics_j = eval_pop(jnp.asarray(xs, dtype=jnp.float64))
        losses = np.asarray(losses_j, dtype=np.float64)
        losses = np.where(np.isfinite(losses), losses, 1e6)
        es.tell(xs.tolist(), losses.tolist())
        idx = int(np.argmin(losses))
        if losses[idx] < best_loss:
            best_loss = float(losses[idx])
            best_z = xs[idx].copy()
            best_m = {k: round(float(v[idx]), 4) for k, v in metrics_j.items()}
            _save()
        if gen % 1 == 0:
            print(f"gen {gen} (r{restarts}) best {best_loss:.2f} {best_m} t {time.time() - t0:.0f}s")
        gen += 1
    _save()
    print(f"reached train_seconds={a.train_seconds:.0f}s cleanly after generation {gen} (restarts={restarts})")


if __name__ == "__main__":
    main()
