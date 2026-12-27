"""GPU-vectorized (jax.vmap) H3.0/H3.1 AWA delayed-spiking fitter under SLO2_FREE + GHK Ca2+.

Implements the exact audited protocol v5 (scripts/awa_protocol.py) and Liu 2018 Cell targets
(experiments/h31_class_targets_v1.json) using single_compartment_slo2_ghk.py (2 mM Ca2+ bath,
0 pA pre-pulse, 300 ms onset-violation penalty, <= 8 spikes/2 s, 1/6/20 pA window, 7-term chi2 <= 14.07).
Directly compares against the earlier linear-E_Ca protocol v5 no-spike floor (chi2 100.1-101.2, 0/200 pass).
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
from ablate_core_h31 import sample_from_fit

HERE = os.path.dirname(os.path.abspath(__file__))
TARGETS_PATH = os.path.join(HERE, "..", "experiments", "h31_class_targets_v1.json")
PRIORS_PATH = os.path.join(HERE, "..", "experiments", "ephys_priors_v1.json")

SPIKE_MV = -25.0
STEP_MS = 5000.0
DT_SAVE_MS = 10.0
N_SAVE = int(STEP_MS / DT_SAVE_MS)  # 500
ONSET_IGNORE = 30  # first 300 ms
BURST_N = 200  # first 2000 ms
MAX_BURST = 8
EARLY_PENALTY = 30.0
WINDOW_PENALTY = 9.0
CHI2_LIMIT = 14.07  # 7 scored terms


def build_awa_priors(core_fit_path: str | None = None):
    from r_elegans.brain import ephys_priors as pm
    from r_elegans.brain import single_compartment as base_mod

    targets = json.load(open(TARGETS_PATH))
    rules = json.load(open(PRIORS_PATH))
    tg = targets["AWA"]
    c, ev = pm.center_from_preset("AWCON")
    c = dict(c)
    c["conductances_nS"] = dict(c["conductances_nS"])
    c["capacitance_pF"] = float(tg["capacitance_center_pF"])
    c["potassium_reversal_mV"] = float(tg["k_reversal_center_mV"])
    for ch, g in tg["conductance_centers_nS"].items():
        c["conductances_nS"][ch] = float(g)
    pri = [p for p in pm.build_priors(c, ev, rules=rules, float_absent=True) if p.name != "calcium_reversal_mV"]
    sr = rules["slo2_free_rules"]
    pri.extend([
        pm.Prior("g_SLO2_FREE", "halfnormal", 0.0, float(sr["conductance_center_nS"]), 4),
        pm.Prior("v_half_SLO2_FREE_mV", "normal", float(sr["v_half_center_mV"]), float(sr["v_half_sd_mV"]), 3),
        pm.Prior("slope_SLO2_FREE_mV", "lognormal", float(sr["slope_center_mV"]), float(sr["slope_sd_ln"]), 1),
        pm.Prior("tau_SLO2_FREE_ms", "lognormal", float(sr["tau_center_ms"]), float(sr["tau_sd_ln"]), 2),
    ])

    fixed_vals: dict[str, float] = {}
    if core_fit_path:
        core_sample = sample_from_fit(json.load(open(core_fit_path)), 0)
        kin_names = (
            {f"shift_{f}_mV" for f in base_mod.KINETIC_FAMILIES}
            | {f"slope_scale_{f}" for f in base_mod.KINETIC_FAMILIES}
            | {f"tau_scale_{f}" for f in base_mod.KINETIC_FAMILIES}
            | {"v_half_SLO2_FREE_mV", "slope_SLO2_FREE_mV", "tau_SLO2_FREE_ms"}
        )
        for p in pri:
            if p.name in kin_names and p.name in core_sample:
                fixed_vals[p.name] = float(core_sample[p.name])
    free = [p for p in pri if p.name not in fixed_vals]
    return free, fixed_vals, targets


def _spike_shape_jax(v, dt_ms: float):
    """Differentiable/JIT-safe approximation of threshold, amplitude, half-width, AHP, latency on 10 ms trace."""
    import jax.numpy as jnp

    n = v.shape[0]
    t = (jnp.arange(n, dtype=jnp.float64) + 1.0) * dt_ms
    # First crossing after ONSET_IGNORE (300 ms)
    post = jnp.arange(n) >= ONSET_IGNORE
    crossed = post & (v > SPIKE_MV)
    has_cross = jnp.any(crossed)
    i_det = jnp.argmax(crossed.astype(jnp.int32))
    # Window [i_det, i_det + 20] (200 ms)
    idx = jnp.arange(n)
    win = (idx >= i_det) & (idx <= i_det + 20)
    peak = jnp.max(jnp.where(win, v, -1e9))
    end_idx = jnp.minimum(i_det + 20, n - 1)
    v_end = v[end_idx]
    repol = has_cross & (v_end < SPIKE_MV) & (v_end < peak - 15.0)
    # Count spikes in first 2 s
    def _cnt_step(carry, vi):
        cnt, armed = carry
        fire = armed & (vi > SPIKE_MV)
        rearm = (~armed) & (vi < -40.0)
        return (cnt + fire.astype(jnp.int32), jnp.where(fire, False, jnp.where(rearm, True, armed))), None

    import jax
    (n6, _), _ = jax.lax.scan(_cnt_step, (jnp.int32(0), jnp.bool_(True)), v[:BURST_N])
    # Single-spike features around i_det
    loc = (idx >= jnp.maximum(0, i_det - 6)) & (idx <= jnp.minimum(n - 1, i_det + 20))
    v_loc_max = jnp.max(jnp.where(loc, v, -1e9))
    ip = jnp.argmax(jnp.where(loc, v, -1e9))
    dv = jnp.gradient(v, dt_ms)
    before = (idx >= jnp.maximum(0, i_det - 6)) & (idx <= ip)
    smax = jnp.max(jnp.where(before, dv, -1e9))
    # Foot threshold: last point before ip with dv < 0.05 * smax
    foot_cand = before & (dv < 0.05 * smax)
    k = jnp.max(jnp.where(foot_cand, idx, jnp.maximum(0, i_det - 6)))
    thr = v[k]
    amp = v_loc_max - thr
    half = thr + 0.5 * amp
    above_half = loc & (v >= half)
    hw_ms = jnp.sum(above_half.astype(jnp.float64)) * dt_ms
    after = (idx >= ip) & (idx <= jnp.minimum(n - 1, ip + 10))
    ahp = thr - jnp.min(jnp.where(after, v, 1e9))
    lat_s = t[i_det] / 1000.0
    return has_cross, repol, n6, lat_s, thr, amp, hw_ms, ahp, peak, v_end


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--core-fit", default=None, help="Optional CORE/CORE_V2 fit JSON to fix the 42 shared global kinetics.")
    ap.add_argument("--popsize", type=int, default=64)
    ap.add_argument("--gens", type=int, default=2000)
    ap.add_argument("--train-seconds", type=float, default=10800.0)
    ap.add_argument("--sigma0", type=float, default=0.55)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--out", required=True)
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()

    import cma
    import diffrax
    import jax
    import jax.numpy as jnp

    jax.config.update("jax_enable_x64", True)
    from r_elegans.brain import single_compartment as base_mod
    from r_elegans.brain import single_compartment_slo2_ghk as mod

    pri, fixed_vals, targets = build_awa_priors(a.core_fit)
    tg = targets["AWA"]
    names = [p.name for p in pri]
    kinds = [p.kind for p in pri]
    centers = [p.center for p in pri]
    sds = [p.sd for p in pri]
    dim = len(pri)
    ch_names = base_mod.CHANNEL_NAMES
    fams = base_mod.KINETIC_FAMILIES
    ts_save = jnp.linspace(DT_SAVE_MS, STEP_MS, N_SAVE, dtype=jnp.float64)

    ss = tg["single_spike_Fig1D"]
    ns = math.sqrt(float(ss["n_spikes"]))
    t_rest, sd_rest = float(tg["rest_mV"]["value"]), float(tg["rest_mV"]["assumed_sd"])
    t_plat, sd_plat = float(tg["plateau_mV"]["value"]), float(tg["plateau_mV"]["assumed_sd"])
    t_thr, sd_thr = float(ss["threshold_mV"][0]), float(ss["threshold_mV"][1]) * ns
    t_amp, sd_amp = float(ss["amplitude_mV"][0]), float(ss["amplitude_mV"][1]) * ns
    t_hw, sd_hw = float(ss["half_width_ms"][0]), float(ss["half_width_ms"][1]) * ns
    t_ahp, sd_ahp = float(ss["ahp_mV"][0]), float(ss["ahp_mV"][1]) * ns
    t_lat, sd_lat = float(tg["first_spike_latency_s"]["value"]), float(tg["first_spike_latency_s"]["assumed_sd"])

    def _run_step(st0, params, slo2, kinetics, current_pA: float):
        sol = diffrax.diffeqsolve(
            diffrax.ODETerm(mod.slo2_ghk_rhs),
            diffrax.Kvaerno5(),
            t0=0.0,
            t1=STEP_MS,
            dt0=0.1,
            y0=st0,
            args=(params, slo2, jnp.asarray(current_pA, dtype=jnp.float64), kinetics, jnp.asarray(2.0, dtype=jnp.float64)),
            saveat=diffrax.SaveAt(ts=ts_save),
            stepsize_controller=diffrax.PIDController(rtol=1e-5, atol=1e-6),
            max_steps=40_000,
        )
        return sol.ys.base.voltage_mV

    def _eval_one(z):
        vals = {k: jnp.asarray(v, dtype=jnp.float64) for k, v in fixed_vals.items()}
        for i, p in enumerate(pri):
            zc = jnp.clip(z[i], -3.0, 3.0)
            if p.kind == "normal":
                vals[p.name] = p.center + zc * p.sd
            elif p.kind == "halfnormal":
                vals[p.name] = p.sd * jnp.abs(zc)
            else:
                vals[p.name] = p.center * jnp.exp(zc * p.sd)
        g_vec = jnp.stack([vals[f"g_{cn}"] for cn in ch_names])
        params = base_mod.SingleCompartmentParams(
            capacitance_pF=vals["capacitance_pF"],
            conductances_nS=g_vec,
            potassium_reversal_mV=vals["potassium_reversal_mV"],
            calcium_reversal_mV=jnp.asarray(40.0, dtype=jnp.float64),
            sodium_reversal_mV=vals["sodium_reversal_mV"],
            leak_reversal_mV=vals["leak_reversal_mV"],
            cell_volume_um3=vals["cell_volume_um3"],
            calcium_equilibrium_uM=vals["calcium_equilibrium_uM"],
            calcium_removal_ms=vals["calcium_removal_ms"],
            free_calcium_fraction=vals["free_calcium_fraction"],
        )
        slo2 = mod.Slo2FreeParams(
            g_nS=vals["g_SLO2_FREE"],
            v_half_mV=vals["v_half_SLO2_FREE_mV"],
            slope_mV=vals["slope_SLO2_FREE_mV"],
            tau_ms=vals["tau_SLO2_FREE_ms"],
        )
        kinetics = base_mod.KineticTweaks(
            shift_mV=jnp.stack([vals[f"shift_{f}_mV"] for f in fams]),
            slope_scale=jnp.stack([vals[f"slope_scale_{f}"] for f in fams]),
            tau_scale=jnp.stack([vals[f"tau_scale_{f}"] for f in fams]),
        )
        st = mod.initial_slo2_ghk_state(-75.0, params, slo2, kinetics, ca_out_mM=2.0)
        st = mod.integrate_slo2_ghk(st, params, slo2, 0.0, 3000.0, kinetics, ca_out_mM=2.0)
        rest = st.base.voltage_mV
        v1 = _run_step(st, params, slo2, kinetics, 1.0)
        v6 = _run_step(st, params, slo2, kinetics, 6.0)
        v20 = _run_step(st, params, slo2, kinetics, 20.0)
        plateau = jnp.mean(v20[-50:])
        early6 = jnp.max(v6[:ONSET_IGNORE])
        has1, sp1, _, _, _, _, _, _, _, _ = _spike_shape_jax(v1, DT_SAVE_MS)
        spike1 = (sp1 | (jnp.max(v1[:ONSET_IGNORE]) > SPIKE_MV)).astype(jnp.float64)
        _, sp20, _, _, _, _, _, _, _, _ = _spike_shape_jax(v20, DT_SAVE_MS)
        spike20 = sp20.astype(jnp.float64)
        has6, sp6, n6, lat_s, thr, amp, hw_ms, ahp, peak6, v_end6 = _spike_shape_jax(v6, DT_SAVE_MS)
        base = (
            jnp.square((rest - t_rest) / sd_rest)
            + jnp.square((plateau - t_plat) / sd_plat)
            + WINDOW_PENALTY * (spike1 + spike20)
            + jnp.where(early6 > SPIKE_MV, EARLY_PENALTY + jnp.square((early6 - SPIKE_MV) / 5.0), 0.0)
            + jnp.where(n6 > MAX_BURST, WINDOW_PENALTY + 2.0 * (n6 - MAX_BURST), 0.0)
        )
        # No-spike guide matching awa_protocol.py v5 exactly
        guide_quiet = jnp.square((SPIKE_MV - jnp.max(v6)) / 5.0)
        guide_plat = jnp.square((v_end6 - SPIKE_MV) / 5.0)
        chi_nospike = 100.0 + base + jnp.where(has6, guide_plat, guide_quiet)
        chi_spike = (
            base
            + jnp.square((thr - t_thr) / sd_thr)
            + jnp.square((amp - t_amp) / sd_amp)
            + jnp.square((hw_ms - t_hw) / sd_hw)
            + jnp.square((ahp - t_ahp) / sd_ahp)
            + jnp.square((lat_s - t_lat) / sd_lat)
        )
        chi2 = jnp.where(sp6, chi_spike, chi_nospike)
        win_ok = sp6 & (spike1 < 0.5) & (spike20 < 0.5) & (early6 <= SPIKE_MV) & (n6 <= MAX_BURST)
        passed = win_ok & (chi2 <= CHI2_LIMIT)
        prior = 0.5 * jnp.sum(jnp.square(jnp.clip(z, -3.0, 3.0)))
        loss = chi2 + prior
        return (
            loss, chi2, sp6.astype(jnp.int32), win_ok.astype(jnp.int32), passed.astype(jnp.int32),
            rest, plateau, early6, n6.astype(jnp.int32), lat_s, thr, amp, hw_ms, ahp, jnp.max(v6),
        )

    eval_pop = jax.jit(jax.vmap(_eval_one))
    mode_str = f"CORE-fixed kinetics ({len(fixed_vals)} fixed)" if fixed_vals else "float-all (0 fixed)"
    print(f"H3.0 AWA SLO2_FREE+GHK (protocol v5) | {mode_str} | dim={dim} free | pop={a.popsize} seed={a.seed}", flush=True)

    if a.smoke:
        t0 = time.time()
        batch = jnp.zeros((a.popsize, dim), dtype=jnp.float64)
        out = eval_pop(batch)
        jax.block_until_ready(out[0])
        t1 = time.time()
        out2 = eval_pop(batch)
        jax.block_until_ready(out2[0])
        t2 = time.time()
        print(
            f"SMOKE OK | compile+gen0={t1-t0:.2f}s | warm_gen={t2-t1:.2f}s | "
            f"chi2={float(out2[1][0]):.2f} rest={float(out2[5][0]):.2f} plat={float(out2[6][0]):.2f} "
            f"sp6={int(out2[2][0])} max_v6={float(out2[14][0]):.2f}",
            flush=True,
        )
        return

    os.makedirs(a.out, exist_ok=True)
    path = f"{a.out}/fit_AWA_GHK_seed{a.seed}.json"
    es = cma.CMAEvolutionStrategy([0.0] * dim, a.sigma0, {"popsize": a.popsize, "bounds": [-3, 3], "seed": a.seed, "verbose": -9})
    allc, t0, restarts = [], time.time(), 0
    for g in range(a.gens):
        if es.stop():
            restarts += 1
            print(f"gen {g} CMA-ES stop ({es.stop()}); restarting", flush=True)
            es = cma.CMAEvolutionStrategy([0.0] * dim, a.sigma0, {"popsize": a.popsize, "bounds": [-3, 3], "seed": a.seed + 100 * restarts, "verbose": -9})
        zs = np.asarray(es.ask(), dtype=np.float64)
        res = [np.asarray(x) for x in eval_pop(jnp.asarray(zs))]
        losses = np.where(np.isfinite(res[0]), res[0], 1e6)
        es.tell(zs.tolist(), losses.tolist())
        for i in range(zs.shape[0]):
            if not np.isfinite(res[0][i]):
                continue
            r = {
                "chi2": float(res[1][i]), "spike6": int(res[2][i]), "window_ok": int(res[3][i]), "passed": int(res[4][i]),
                "rest": float(res[5][i]), "plateau": float(res[6][i]), "early6": float(res[7][i]), "n6": int(res[8][i]),
                "latency_s": float(res[9][i]), "threshold": float(res[10][i]), "amplitude": float(res[11][i]),
                "half_width_ms": float(res[12][i]), "ahp": float(res[13][i]), "max_v6": float(res[14][i]),
            }
            allc.append({"loss": float(res[0][i]), "z": zs[i].tolist(), "response": r})
        allc.sort(key=lambda c: c["loss"])
        allc = allc[:200]
        elapsed = time.time() - t0
        if allc and (g % 5 == 0 or g < 3 or allc[0]["response"]["spike6"] == 1):
            b = allc[0]["response"]
            print(
                f"gen {g:3d} (r{restarts}) best {allc[0]['loss']:.2f} chi2={b['chi2']:.2f} "
                f"sp6={b['spike6']} win={b['window_ok']} pass={b['passed']} "
                f"rest={b['rest']:.1f} plat={b['plateau']:.1f} max6={b['max_v6']:.1f} "
                f"e6={b['early6']:.1f} n6={b['n6']} lat={b['latency_s']:.2f}s t {elapsed:.0f}s",
                flush=True,
            )
        tmp = f"{path}.tmp"
        with open(tmp, "w", encoding="utf-8") as fh:
            json.dump(
                {
                    "schema": "h31_awa_ghk_v1", "core_fit": a.core_fit, "n_fixed": len(fixed_vals),
                    "names": names, "kinds": kinds, "centers": centers, "sds": sds,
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
