"""Untruncated MOV-04 Omega Turn validator: nominal RIV pulse, no-RIV straight, zero-odor, varied timing, controls, dt/2+h/2."""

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
from r_elegans.body.h31_worm import build_worm_static_assets, circuit_priors, decode_circuit_z, rollout_h31_worm
from r_elegans.brain.conductance_network_h31 import H31NetworkConfig, build_h31_network_from_core_sample
from train_h31_omega_turn import _turn_metrics, make_omega_worlds, make_riv_schedule, score_omega_turn_jax
from train_h31_realistic_agar import window_bio_agar_metrics


def _top_params(z_list, vals_np, priors, k=14):
    z_np = np.asarray(z_list, dtype=np.float64)
    top_idx = np.argsort(-np.abs(z_np))[:k]
    return {priors[i].name: {"z": round(float(z_np[i]), 2), "val": round(float(vals_np[i]), 4)} for i in top_idx}


def _summarize_omega(a, p, h, c, hv, dv, sample_dt: float, t_on_s: float, t_off_s: float) -> dict[str, float]:
    ix = lambda s: int(round(s / sample_dt))
    tm = _turn_metrics(a, p, h, sample_dt, t_on_s=t_on_s, t_off_s=t_off_s)
    m_pre = window_bio_agar_metrics(a, p, h, c, hv, dv, ix(1.0), ix(t_on_s - 0.1), sample_dt, f_lo=0.35, f_hi=1.40)
    m_post = window_bio_agar_metrics(a, p, h, c, hv, dv, ix(t_off_s + 2.5), int(a.shape[0]), sample_dt, f_lo=0.35, f_hi=1.40)
    pm = np.asarray(p) * 1e3
    return {
        "peak_head_rad": round(float(tm["peak_head_rad"]), 4),
        "peak_body_rad": round(float(tm["peak_body_rad"]), 4),
        "d_head_abs_rad": round(float(tm["d_head_abs"]), 4),
        "d_head_deg": round(float(np.degrees(float(tm["d_head_signed"]))), 2),
        "dir_cos": round(float(tm["dir_cos"]), 4),
        "pre_fwd_bl_s": round(float(m_pre["fwd_bl_s"]), 4),
        "post_fwd_bl_s": round(float(m_post["fwd_bl_s"]), 4),
        "post_wquad": round(float(m_post["adj_wquad"]), 4),
        "end_x_mm": round(float(pm[-1, 0]), 4),
        "end_y_mm": round(float(pm[-1, 1]), 4),
    }


def validate_omega_turn(path: str, index: int = 0) -> dict:
    d = json.load(open(path))
    cand = d["candidates"][index]
    z = jnp.asarray(cand["z"], dtype=jnp.float64)
    cfg = d["config"]
    dt_s = float(cfg["dt_s"])
    substeps = int(cfg["brain_substeps"])
    stride = int(cfg["stride"])
    n_tr = int(cfg["train_n_steps"])
    n_tr_z = int(cfg["train_n_steps_zero"])
    riv_pA = float(d["riv_pA"])
    t_on = float(d["t_on_s"])
    t_off = float(d["t_off_s"])
    peak_um = float(d["peak_um"])
    tonic_min = float(d.get("chemo_tonic_min", 0.50))
    strict_polish = bool(d.get("strict_polish", False))
    sample_dt = dt_s * stride

    d_core = json.load(open(d["core_fit"]))
    sample = sample_from_fit(d_core, int(d.get("core_index", 0)))
    base_net, _ = build_h31_network_from_core_sample(sample, H31NetworkConfig())
    assets = build_worm_static_assets(base_net, medium="agar", proprio_mode="boyle2012")
    priors = circuit_priors()
    vals = decode_circuit_z(z, priors)
    vals_np = np.asarray(vals)

    w_bath, w_zero = make_omega_worlds(peak_um)
    sched_riv = make_riv_schedule(n_tr // stride, sample_dt, t_on_s=t_on, t_off_s=t_off, riv_pA=riv_pA)

    repro_loss, _ = jax.jit(
        lambda zv: score_omega_turn_jax(
            zv, assets, priors, w_bath, w_zero, sched_riv,
            t_on_s=t_on, t_off_s=t_off, chemo_tonic_min=tonic_min,
            dt_s=dt_s, n_steps=n_tr, n_steps_zero=n_tr_z, brain_substeps=substeps, stride=stride,
            strict_polish=strict_polish,
        )
    )(z)
    repro_diff = abs(float(repro_loss) - float(cand["loss"]))

    def _run(w, n_st, sched=None, dt=dt_s, st=stride, **kw):
        return jax.jit(
            lambda vv, ww: rollout_h31_worm(
                vv, assets, ww, dt_s=dt, n_steps=n_st, brain_substeps=substeps,
                injected_schedule_pA=sched, stride=st, return_diagnostics=True,
                chemo_tonic_min=tonic_min, **kw,
            )
        )(vals, w)

    # 1. Nominal omega, straight (no RIV), zero-odor
    ao, po, ho, co, hvo, dvo = _run(w_bath, n_tr, sched_riv)
    as_, ps, hs, cs, hvs, dvs = _run(w_bath, n_tr, None)
    az, pz, hz, cz, hvz, dvz = _run(w_zero, n_tr_z, None)
    ix = lambda s: int(round(s / sample_dt))
    ms = window_bio_agar_metrics(as_, ps, hs, cs, hvs, dvs, ix(1.5), int(as_.shape[0]), sample_dt, f_lo=0.35, f_hi=1.40)
    mz = window_bio_agar_metrics(az, pz, hz, cz, hvz, dvz, ix(1.0), int(az.shape[0]), sample_dt, f_lo=0.35, f_hi=1.40)
    nom_omega = _summarize_omega(ao, po, ho, co, hvo, dvo, sample_dt, t_on, t_off)
    nom_straight = {
        "d_head_abs_rad": round(float(abs(float(hs[-1] - hs[ix(1.5)]))), 4),
        "fwd_bl_s": round(float(ms["fwd_bl_s"]), 4),
        "adj_wquad": round(float(ms["adj_wquad"]), 4),
        "dom_freq": round(float(ms["dom_freq"]), 4),
        "band_frac": round(float(ms["band_frac"]), 4),
        "min_reg_brms": round(float(ms["min_reg_brms"]), 4),
    }
    nom_zero = {"max_rng": round(float(mz["max_rng"]), 4)}

    # 2. Unseen varied pulse timing (5.0-7.0 s over 16 s)
    n_var = int(round(16.0 / dt_s))
    sched_var = make_riv_schedule(n_var // stride, sample_dt, t_on_s=5.0, t_off_s=7.0, riv_pA=riv_pA)
    av, pv, hv_, cv, hvv, dvv = _run(w_bath, n_var, sched_var)
    var_omega = _summarize_omega(av, pv, hv_, cv, hvv, dvv, sample_dt, 5.0, 7.0)

    # 3. dt/2 + h/2 convergence on nominal omega
    aof, pof, hof, cof, hvof, dvof = _run(w_bath, n_tr * 2, sched_riv, dt=dt_s * 0.5, st=stride * 2)
    dt_head_diff = float(np.max(np.abs(np.asarray(ho) - np.asarray(hof))))
    fine_omega = _summarize_omega(aof, pof, hof, cof, hvof, dvof, sample_dt, t_on, t_off)

    # 4. Mechanistic controls on nominal omega
    ctrls = {}
    for name, kw in (
        ("held_voltage", {"hold_voltage": True}),
        ("zero_chemical", {"zero_chemical": True}),
        ("zero_smd_proprio", {"zero_smd_proprio": True}),
    ):
        ac, pc, hc, cc, hvc, dvc = _run(w_bath, n_tr, sched_riv, **kw)
        ctrls[name] = _summarize_omega(ac, pc, hc, cc, hvc, dvc, sample_dt, t_on, t_off)

    checks = {
        "repro_ok": repro_diff < 1e-4,
        "zero_odor_silent": nom_zero["max_rng"] < 0.02,
        "no_riv_straight_fwd": nom_straight["d_head_abs_rad"] <= 0.40 and nom_straight["fwd_bl_s"] >= 0.12,
        "omega_head_bend_ge1rad": nom_omega["peak_head_rad"] >= 1.00,
        "omega_turn_ge120deg": nom_omega["d_head_abs_rad"] >= 2.09,
        "omega_reverses_heading": nom_omega["dir_cos"] <= -0.25,
        "omega_post_escape_fwd": nom_omega["post_fwd_bl_s"] >= 0.10,
        "varied_timing_turns": var_omega["d_head_abs_rad"] >= 1.75 and var_omega["dir_cos"] <= 0.0,
        "held_voltage_silent": ctrls["held_voltage"]["peak_body_rad"] < 0.02,
        "fine_dt_turns": fine_omega["d_head_abs_rad"] >= 1.75 and dt_head_diff < 0.50,
    }

    return {
        "file": path,
        "init_from": d.get("init_from"),
        "core_fit": d["core_fit"],
        "generations_done": d["generations_done"],
        "restarts_done": d.get("restarts_done", 0),
        "elapsed_s": d["elapsed_s"],
        "stored_loss": round(float(cand["loss"]), 5),
        "reproduced_loss": round(float(repro_loss), 5),
        "repro_diff": round(repro_diff, 8),
        "omega_gate": {"passed_all": all(checks.values()), "checks": checks},
        "nominal_omega_14s": nom_omega,
        "nominal_straight_no_riv_14s": nom_straight,
        "nominal_zero_odor_6s": nom_zero,
        "varied_timing_16s": var_omega,
        "half_step_convergence": {"dt_head_max_diff_rad": round(dt_head_diff, 4), "fine_omega_14s": fine_omega},
        "controls_14s": ctrls,
        "top_circuit_params": _top_params(cand["z"], vals_np, priors),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("files", nargs="+")
    ap.add_argument("--index", type=int, default=0)
    a = ap.parse_args()
    out = [validate_omega_turn(f, a.index) for f in a.files]
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
