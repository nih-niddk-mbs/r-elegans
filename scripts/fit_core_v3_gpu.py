"""GPU-vectorized (jax.vmap) H3.0/H3.1 10-class shared-kinetics CORE_V3 fitter.

Extends CORE_V2 (9 classes, 50 train + 8 held-out) to CORE_V3 (10 classes, 298 free params, 0 fixed,
85 train + 16 held-out = 101 targets, chi2_limit=107.52):
  - Replaces RIM single-point rest (-20+/-5 mV) with full 11-sweep BAAIWorm RIML CC I-V (rest -38.6 mV)
  - Adds AIY as a 10th directly data-constrained class via full 11-sweep BAAIWorm AIYL CC I-V (rest -53.2 mV)
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import fit_core_h31 as fc


def _warm_start_by_name(pri, init_path: str) -> tuple[np.ndarray, int]:
    """Map fitted z vector from CORE_V2 (or CORE_V3) JSON into CORE_V3's 298-D prior vector by name."""
    d_in = json.load(open(init_path))
    z_in = d_in["candidates"][0]["z"]
    in_map = {n: float(zi) for n, zi in zip(d_in["names"], z_in)}
    z0 = np.zeros(len(pri), dtype=np.float64)
    copied = 0
    for i, p in enumerate(pri):
        if p.name in in_map:
            z0[i] = float(np.clip(in_map[p.name], -2.9, 2.9))
            copied += 1
    return z0, copied


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--init-v2", default=None, help="CORE_V2 fit JSON to warm-start 272/298 params by name.")
    ap.add_argument("--init-v3", default=None, help="CORE_V3 fit JSON to warm-start all 298 params.")
    ap.add_argument("--popsize", type=int, default=48)
    ap.add_argument("--gens", type=int, default=2000)
    ap.add_argument("--train-seconds", type=float, default=14400.0)
    ap.add_argument("--sigma0", type=float, default=0.30)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--out", required=True)
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()

    import cma
    import jax
    import jax.numpy as jnp

    jax.config.update("jax_enable_x64", True)
    from r_elegans.brain import single_compartment as base_mod
    from r_elegans.brain import single_compartment_slo2_ghk as mod

    pri, targets = fc.build("CORE_V3")
    names = [p.name for p in pri]
    kinds = [p.kind for p in pri]
    centers = [p.center for p in pri]
    sds = [p.sd for p in pri]
    dim = len(pri)

    # Precompute genotype masks and protocol stimulus vectors
    idx_slo2 = (base_mod.CHANNEL_INDEX["SLO2_EGL19"], base_mod.CHANNEL_INDEX["SLO2_UNC2"])
    idx_shk1 = base_mod.CHANNEL_INDEX["SHK1"]
    g_masks = np.ones((4, len(base_mod.CHANNEL_NAMES)), dtype=np.float64)
    g_masks[1, idx_slo2[0]] = 0.0
    g_masks[1, idx_slo2[1]] = 0.0
    g_masks[2, idx_shk1] = 0.0
    g_masks[3, idx_slo2[0]] = 0.0
    g_masks[3, idx_slo2[1]] = 0.0
    g_masks[3, idx_shk1] = 0.0
    s_masks = np.array([1.0, 0.0, 1.0, 0.0], dtype=np.float64)
    g_masks_j = jnp.asarray(g_masks)
    s_masks_j = jnp.asarray(s_masks)

    vd_steps_j = jnp.asarray([-10.0, 0.0, 10.0, 20.0, 30.0, 40.0], dtype=jnp.float64)
    ava_curs_j = jnp.asarray([float(s["current_pA"]) for s in targets["aval_baaiworm_cc"]["sweeps"]], dtype=jnp.float64)
    rim_curs_j = jnp.asarray([float(s["current_pA"]) for s in targets["riml_baaiworm_cc"]["sweeps"]], dtype=jnp.float64)
    aiy_curs_j = jnp.asarray([float(s["current_pA"]) for s in targets["aiyl_baaiworm_cc"]["sweeps"]], dtype=jnp.float64)

    # Motor targets
    motor_rest_m, motor_rest_sd, motor_i70_m, motor_i70_sd, motor_i70_mask = {}, {}, {}, {}, {}
    for c in fc.MOTOR_CLASSES:
        ct = targets["motor"]["classes"][c]
        motor_rest_m[c] = jnp.asarray([ct["rest_mV"][g][0] for g in fc.GENOS], dtype=jnp.float64)
        motor_rest_sd[c] = jnp.asarray([ct["rest_mV"][g][1] * math.sqrt(ct["rest_mV"][g][2]) for g in fc.GENOS], dtype=jnp.float64)
        i_m, i_sd = [], []
        for g in fc.GENOS:
            n = ct["rest_mV"][g][2]
            if g in ct["current_pApF_at_plus70"]:
                cm, cse = ct["current_pApF_at_plus70"][g]
                i_m.append(float(cm))
                i_sd.append(float(cse * math.sqrt(n)))
            else:
                i_m.append(0.0)
                i_sd.append(1e9)
        motor_i70_m[c] = jnp.asarray(i_m, dtype=jnp.float64)
        motor_i70_sd[c] = jnp.asarray(i_sd, dtype=jnp.float64)
        motor_i70_mask[c] = jnp.asarray([1.0 if g in ct["current_pApF_at_plus70"] else 0.0 for g in fc.GENOS], dtype=jnp.float64)

    vd_sw = targets["vd05_baaiworm_vc"]["sweeps"]
    vd_ep_t = jnp.asarray([float(s["early_peak_pA"]) for s in vd_sw], dtype=jnp.float64)
    vd_ep_sd = jnp.asarray([float(s["early_sd_pA"]) for s in vd_sw], dtype=jnp.float64)
    vd_lm_t = jnp.asarray([float(s["late_mean_pA"]) for s in vd_sw], dtype=jnp.float64)
    vd_lm_sd = jnp.asarray([float(s["late_sd_pA"]) for s in vd_sw], dtype=jnp.float64)
    vd_tr_mask = jnp.asarray([1.0 if s["split"] == "train" else 0.0 for s in vd_sw], dtype=jnp.float64)
    vd_ho_mask = 1.0 - vd_tr_mask
    ceil_up = float(targets["vd5_slo2_shk1_i70_ceiling"]["upper_pApF"])
    ceil_sd = float(targets["vd5_slo2_shk1_i70_ceiling"]["sd_pApF"])

    def _cc_arrays(key: str):
        sw = targets[key]["sweeps"]
        em = jnp.asarray([float(s["early_mean_mV"]) for s in sw], dtype=jnp.float64)
        lm = jnp.asarray([float(s["late_mean_mV"]) for s in sw], dtype=jnp.float64)
        sd = jnp.asarray([float(s["sd_mV"]) for s in sw], dtype=jnp.float64)
        tr = jnp.asarray([1.0 if s["split"] == "train" else 0.0 for s in sw], dtype=jnp.float64)
        return em, lm, sd, tr, 1.0 - tr

    av_em_t, av_lm_t, av_sd, av_tr_mask, av_ho_mask = _cc_arrays("aval_baaiworm_cc")
    rm_em_t, rm_lm_t, rm_sd, rm_tr_mask, rm_ho_mask = _cc_arrays("riml_baaiworm_cc")
    ay_em_t, ay_lm_t, ay_sd, ay_tr_mask, ay_ho_mask = _cc_arrays("aiyl_baaiworm_cc")

    rt = targets["RMD"]
    at = targets["ASER"]
    ch_names = base_mod.CHANNEL_NAMES
    fams = base_mod.KINETIC_FAMILIES

    def _decode_vals(z):
        vals = {}
        for i, p in enumerate(pri):
            zc = jnp.clip(z[i], -3.0, 3.0)
            if p.kind == "normal":
                vals[p.name] = p.center + zc * p.sd
            elif p.kind == "halfnormal":
                vals[p.name] = p.sd * jnp.abs(zc)
            else:
                vals[p.name] = p.center * jnp.exp(zc * p.sd)
        return vals

    def _params_for(vals, cls_name: str, rev_prefix: str = ""):
        def _g(k: str):
            pk = f"{cls_name}__{k}"
            if pk in vals:
                return vals[pk]
            if rev_prefix and f"{rev_prefix}{k}" in vals:
                return vals[f"{rev_prefix}{k}"]
            return vals[k]

        g_vec = jnp.stack([_g(f"g_{cn}") for cn in ch_names])
        p = base_mod.SingleCompartmentParams(
            capacitance_pF=_g("capacitance_pF"),
            conductances_nS=g_vec,
            potassium_reversal_mV=_g("potassium_reversal_mV"),
            calcium_reversal_mV=jnp.asarray(40.0, dtype=jnp.float64),
            sodium_reversal_mV=_g("sodium_reversal_mV"),
            leak_reversal_mV=_g("leak_reversal_mV"),
            cell_volume_um3=_g("cell_volume_um3"),
            calcium_equilibrium_uM=_g("calcium_equilibrium_uM"),
            calcium_removal_ms=_g("calcium_removal_ms"),
            free_calcium_fraction=_g("free_calcium_fraction"),
        )
        slo2 = mod.Slo2FreeParams(
            g_nS=_g("g_SLO2_FREE"),
            v_half_mV=vals["v_half_SLO2_FREE_mV"],
            slope_mV=vals["slope_SLO2_FREE_mV"],
            tau_ms=vals["tau_SLO2_FREE_ms"],
        )
        return p, slo2

    def _eval_one(z):
        vals = _decode_vals(z)
        kinetics = base_mod.KineticTweaks(
            shift_mV=jnp.stack([vals[f"shift_{f}_mV"] for f in fams]),
            slope_scale=jnp.stack([vals[f"slope_scale_{f}"] for f in fams]),
            tau_scale=jnp.stack([vals[f"tau_scale_{f}"] for f in fams]),
        )
        chi_map = {}

        # 1-3. Motor classes (VA5, VB6, VD5 + VD05 VC I-V)
        vd_ho_rmse = jnp.asarray(0.0, dtype=jnp.float64)
        for c in fc.MOTOR_CLASSES:
            p, s = _params_for(vals, c, rev_prefix="motor__")

            def _run_g(gm, sm):
                pg = p._replace(conductances_nS=p.conductances_nS * gm)
                sg = s._replace(g_nS=s.g_nS * sm)
                rest = mod.settle_rest_slo2_ghk(pg, sg, kinetics, v0_mV=-60.0, duration_ms=3000.0, ca_out_mM=5.0)
                i70 = mod.clamp_step_current_density_slo2_ghk(
                    pg, sg, kinetics, -60.0, 70.0, hold_ms=300.0, step_ms=1200.0, window_ms=100.0, n_samples=10, ca_out_mM=5.0
                )
                return rest, i70

            rests, i70s = jax.vmap(_run_g)(g_masks_j, s_masks_j)
            chi_c = jnp.sum(jnp.square((rests - motor_rest_m[c]) / motor_rest_sd[c]))
            chi_c = chi_c + jnp.sum(motor_i70_mask[c] * jnp.square((i70s - motor_i70_m[c]) / motor_i70_sd[c]))
            if c == "VD5":
                excess = jnp.maximum(0.0, i70s[3] - ceil_up)
                chi_c = chi_c + jnp.square(excess / ceil_sd)
                ep, lm = mod.voltage_clamp_iv_summary_slo2_ghk(p, s, kinetics, -60.0, vd_steps_j, hold_ms=300.0, step_ms=1200.0, ca_out_mM=5.0)
                de, dl = ep - vd_ep_t, lm - vd_lm_t
                chi_c = chi_c + jnp.sum(vd_tr_mask * (jnp.square(de / vd_ep_sd) + jnp.square(dl / vd_lm_sd)))
                vd_ho_rmse = jnp.sqrt(jnp.sum(vd_ho_mask * (de * de + dl * dl)) / (2.0 * jnp.sum(vd_ho_mask)))
            chi_map[c] = chi_c

        # 4. AVA (+ AVAL CC I-V)
        p_ava, s_ava = _params_for(vals, "AVA")
        em, lm = mod.current_clamp_iv_summary_slo2_ghk(p_ava, s_ava, kinetics, ava_curs_j, v0_mV=-30.0, settle_ms=2000.0, step_ms=5000.0, ca_out_mM=2.0)
        de, dl = em - av_em_t, lm - av_lm_t
        chi_map["AVA"] = jnp.sum(av_tr_mask * (jnp.square(de / av_sd) + jnp.square(dl / av_sd)))
        ava_ho_rmse = jnp.sqrt(jnp.sum(av_ho_mask * (de * de + dl * dl)) / (2.0 * jnp.sum(av_ho_mask)))

        # 5. RMD bistability
        p_rmd, s_rmd = _params_for(vals, "RMD")
        st = mod.initial_slo2_ghk_state(-73.0, p_rmd, s_rmd, kinetics, ca_out_mM=2.0)
        st = mod.integrate_slo2_ghk(st, p_rmd, s_rmd, 0.0, 2000.0, kinetics, ca_out_mM=2.0)
        rmd_rest = st.base.voltage_mV
        st = mod.integrate_slo2_ghk(st, p_rmd, s_rmd, 10.0, 200.0, kinetics, ca_out_mM=2.0)
        st = mod.integrate_slo2_ghk(st, p_rmd, s_rmd, 0.0, 1000.0, kinetics, ca_out_mM=2.0)
        rmd_up = st.base.voltage_mV
        st = mod.integrate_slo2_ghk(st, p_rmd, s_rmd, -10.0, 200.0, kinetics, ca_out_mM=2.0)
        st = mod.integrate_slo2_ghk(st, p_rmd, s_rmd, 0.0, 1000.0, kinetics, ca_out_mM=2.0)
        rmd_down = st.base.voltage_mV
        chi_map["RMD"] = (
            jnp.square((rmd_rest - float(rt["rest_mV"][0])) / float(rt["rest_mV"][1]))
            + jnp.square((rmd_up - float(rt["up_mV"][0])) / float(rt["up_mV"][1]))
            + jnp.square((rmd_down - float(rt["down_mV"][0])) / float(rt["down_mV"][1]))
        )
        rmd_bok = (jnp.abs(rmd_rest + 73.0) < 5.0) & (rmd_up > -25.0) & (rmd_up < 0.0) & (jnp.abs(rmd_down + 73.0) < 8.0)

        # 6. ASER (R_in + Shindou 2019 rest)
        p_as, s_as = _params_for(vals, "ASER")
        st = mod.initial_slo2_ghk_state(-60.0, p_as, s_as, kinetics, ca_out_mM=2.0)
        st = mod.integrate_slo2_ghk(st, p_as, s_as, 0.0, 2000.0, kinetics, ca_out_mM=2.0)
        as_rest = st.base.voltage_mV
        st2 = mod.integrate_slo2_ghk(st, p_as, s_as, -2.0, 500.0, kinetics, ca_out_mM=2.0)
        as_rin = (st2.base.voltage_mV - as_rest) / -2.0
        chi_map["ASER"] = (
            jnp.square(jnp.log(jnp.maximum(as_rin, 1e-9) / float(at["input_resistance_GOhm"])) / float(at["input_resistance_ln_sd"]))
            + jnp.square((as_rest - float(at["rest_mV"][0])) / float(at["rest_mV"][1]))
        )

        # 7-8. Rest-only hubs (ASEL, AVB)
        hub_rests = {}
        for hc in ("ASEL", "AVB"):
            ph, sh = _params_for(vals, hc)
            st = mod.initial_slo2_ghk_state(-60.0, ph, sh, kinetics, ca_out_mM=2.0)
            st = mod.integrate_slo2_ghk(st, ph, sh, 0.0, 2000.0, kinetics, ca_out_mM=2.0)
            hr = st.base.voltage_mV
            hub_rests[hc] = hr
            hm, hsd = float(targets[hc]["rest_mV"][0]), float(targets[hc]["rest_mV"][1])
            chi_map[hc] = jnp.square((hr - hm) / hsd)

        # 9. RIM (full 11-sweep BAAIWorm RIML CC I-V, rest ~ -38.6 mV at index 3 = 0 pA)
        p_rim, s_rim = _params_for(vals, "RIM")
        em_r, lm_r = mod.current_clamp_iv_summary_slo2_ghk(p_rim, s_rim, kinetics, rim_curs_j, v0_mV=-38.6, settle_ms=2000.0, step_ms=5000.0, ca_out_mM=2.0)
        de_r, dl_r = em_r - rm_em_t, lm_r - rm_lm_t
        chi_map["RIM"] = jnp.sum(rm_tr_mask * (jnp.square(de_r / rm_sd) + jnp.square(dl_r / rm_sd)))
        rim_ho_rmse = jnp.sqrt(jnp.sum(rm_ho_mask * (de_r * de_r + dl_r * dl_r)) / (2.0 * jnp.sum(rm_ho_mask)))
        rim_rest = lm_r[3]

        # 10. AIY (full 11-sweep BAAIWorm AIYL CC I-V, rest ~ -53.2 mV at index 3 = 0 pA)
        p_aiy, s_aiy = _params_for(vals, "AIY")
        em_y, lm_y = mod.current_clamp_iv_summary_slo2_ghk(p_aiy, s_aiy, kinetics, aiy_curs_j, v0_mV=-53.2, settle_ms=2000.0, step_ms=5000.0, ca_out_mM=2.0)
        de_y, dl_y = em_y - ay_em_t, lm_y - ay_lm_t
        chi_map["AIY"] = jnp.sum(ay_tr_mask * (jnp.square(de_y / ay_sd) + jnp.square(dl_y / ay_sd)))
        aiy_ho_rmse = jnp.sqrt(jnp.sum(ay_ho_mask * (de_y * de_y + dl_y * dl_y)) / (2.0 * jnp.sum(ay_ho_mask)))
        aiy_rest = lm_y[3]

        total_chi = sum(chi_map.values())
        prior = 0.5 * jnp.sum(jnp.square(jnp.clip(z, -3.0, 3.0)))
        loss = total_chi + prior
        all_ok = (
            (chi_map["VA5"] <= fc.CHI2_LIMIT[6])
            & (chi_map["VB6"] <= fc.CHI2_LIMIT[6])
            & (chi_map["VD5"] <= fc.CHI2_LIMIT[16])
            & (chi_map["AVA"] <= fc.CHI2_LIMIT[14])
            & (chi_map["RMD"] <= fc.CHI2_LIMIT[3])
            & rmd_bok
            & (chi_map["ASER"] <= fc.CHI2_LIMIT[2])
            & (chi_map["ASEL"] <= fc.CHI2_LIMIT[1])
            & (chi_map["AVB"] <= fc.CHI2_LIMIT[1])
            & (chi_map["RIM"] <= fc.CHI2_LIMIT[18])
            & (chi_map["AIY"] <= fc.CHI2_LIMIT[18])
            & (total_chi <= fc.CHI2_LIMIT[85])
        )
        return (
            loss, total_chi, all_ok,
            chi_map["VA5"], chi_map["VB6"], chi_map["VD5"],
            chi_map["AVA"], chi_map["RMD"], chi_map["ASER"],
            chi_map["ASEL"], chi_map["AVB"], chi_map["RIM"], chi_map["AIY"],
            vd_ho_rmse, ava_ho_rmse, rim_ho_rmse, aiy_ho_rmse, rmd_up,
            as_rest, as_rin, hub_rests["ASEL"], hub_rests["AVB"], rim_rest, aiy_rest,
        )

    eval_pop = jax.jit(jax.vmap(_eval_one))

    if a.init_v3:
        z0, n_copied = _warm_start_by_name(pri, a.init_v3)
        print(f"Warm-started {n_copied}/{dim} params from CORE_V3 ({a.init_v3})", flush=True)
    elif a.init_v2:
        z0, n_copied = _warm_start_by_name(pri, a.init_v2)
        print(f"Warm-started {n_copied}/{dim} params from CORE_V2 ({a.init_v2}); {dim - n_copied} new AIY params at prior center", flush=True)
    else:
        z0 = np.zeros(dim, dtype=np.float64)
        print(f"Starting CORE_V3 from prior center (dim={dim})", flush=True)

    if a.smoke:
        t0 = time.time()
        batch = jnp.tile(jnp.asarray(z0)[None, :], (a.popsize, 1))
        out = eval_pop(batch)
        jax.block_until_ready(out[0])
        t1 = time.time()
        out2 = eval_pop(batch)
        jax.block_until_ready(out2[0])
        t2 = time.time()
        print(
            f"SMOKE OK | pop={a.popsize} | compile+gen0={t1-t0:.2f}s | warm_gen={t2-t1:.2f}s | "
            f"chi2={float(out2[1][0]):.2f} loss={float(out2[0][0]):.2f} ok={int(out2[2][0])} "
            f"RIM_chi2={float(out2[11][0]):.1f}(r={float(out2[22][0]):.1f}) "
            f"AIY_chi2={float(out2[12][0]):.1f}(r={float(out2[23][0]):.1f})",
            flush=True,
        )
        return

    os.makedirs(a.out, exist_ok=True)
    path = f"{a.out}/fit_CORE_V3_h31_seed{a.seed}.json"
    es = cma.CMAEvolutionStrategy(z0.tolist(), a.sigma0, {"popsize": a.popsize, "bounds": [-3, 3], "seed": a.seed, "verbose": -9})
    allc, t0, restarts = [], time.time(), 0
    for g in range(a.gens):
        if es.stop():
            restarts += 1
            print(f"gen {g} CMA-ES stop ({es.stop()}); restarting from best", flush=True)
            z_r = allc[0]["z"] if allc else z0.tolist()
            es = cma.CMAEvolutionStrategy(z_r, a.sigma0 * 0.8, {"popsize": a.popsize, "bounds": [-3, 3], "seed": a.seed + 100 * restarts, "verbose": -9})
        zs = np.asarray(es.ask(), dtype=np.float64)
        res = [np.asarray(x) for x in eval_pop(jnp.asarray(zs))]
        losses = np.where(np.isfinite(res[0]), res[0], 1e6)
        es.tell(zs.tolist(), losses.tolist())
        for i in range(zs.shape[0]):
            if not np.isfinite(res[0][i]):
                continue
            r = {
                "chi2": float(res[1][i]), "chi2_limit": fc.CHI2_LIMIT[85],
                "all_classes_ok": int(res[2][i]),
                "VA5__chi2": float(res[3][i]), "VB6__chi2": float(res[4][i]), "VD5__chi2": float(res[5][i]),
                "AVA__chi2": float(res[6][i]), "RMD__chi2": float(res[7][i]), "ASER__chi2": float(res[8][i]),
                "ASEL__chi2": float(res[9][i]), "AVB__chi2": float(res[10][i]),
                "RIM__chi2": float(res[11][i]), "AIY__chi2": float(res[12][i]),
                "VD5__vd05_heldout_rmse_pA": float(res[13][i]), "AVA__heldout_rmse_mV": float(res[14][i]),
                "RIM__heldout_rmse_mV": float(res[15][i]), "AIY__heldout_rmse_mV": float(res[16][i]),
                "RMD__up": float(res[17][i]),
                "ASER__rest": float(res[18][i]), "ASER__rin_GOhm": float(res[19][i]),
                "ASEL__rest": float(res[20][i]), "AVB__rest": float(res[21][i]),
                "RIM__rest": float(res[22][i]), "AIY__rest": float(res[23][i]),
            }
            allc.append({"loss": float(res[0][i]), "z": zs[i].tolist(), "response": r})
        allc.sort(key=lambda c: c["loss"])
        allc = allc[:200]
        elapsed = time.time() - t0
        if allc:
            b = allc[0]["response"]
            print(
                f"gen {g} (r{restarts}) best {allc[0]['loss']:.2f} chi2={b['chi2']:.2f} ok={b['all_classes_ok']} "
                f"VA={b['VA5__chi2']:.1f} VB={b['VB6__chi2']:.1f} VD={b['VD5__chi2']:.1f} "
                f"AVA={b['AVA__chi2']:.1f} RMD={b['RMD__chi2']:.1f}(up={b['RMD__up']:.1f}) "
                f"ASER={b['ASER__chi2']:.1f} ASEL={b['ASEL__chi2']:.1f} AVB={b['AVB__chi2']:.1f} "
                f"RIM={b['RIM__chi2']:.1f}(r={b['RIM__rest']:.1f},ho={b['RIM__heldout_rmse_mV']:.1f}) "
                f"AIY={b['AIY__chi2']:.1f}(r={b['AIY__rest']:.1f},ho={b['AIY__heldout_rmse_mV']:.1f}) "
                f"t {elapsed:.0f}s",
                flush=True,
            )
        tmp = f"{path}.tmp"
        with open(tmp, "w", encoding="utf-8") as fh:
            json.dump(
                {
                    "names": names, "kinds": kinds, "centers": centers, "sds": sds,
                    "cls": "CORE_V3", "init_v2": a.init_v2, "init_v3": a.init_v3,
                    "candidates": allc, "generations_done": g + 1, "restarts_done": restarts,
                    "elapsed_s": round(elapsed, 2), "train_seconds": a.train_seconds,
                },
                fh,
            )
        os.replace(tmp, path)
        if a.train_seconds > 0 and elapsed >= a.train_seconds:
            print(f"reached train_seconds={a.train_seconds:.0f}s cleanly after generation {g + 1} (restarts={restarts})", flush=True)
            break


if __name__ == "__main__":
    main()
