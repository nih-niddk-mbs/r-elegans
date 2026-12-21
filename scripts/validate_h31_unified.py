"""Untruncated validator for Unified Multi-Skill H3.1 Worm checkpoints (forage_escape & forage_omega)."""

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
from r_elegans.body.h31_worm import (
    build_worm_static_assets,
    circuit_priors_chemotaxis_awc,
    circuit_priors_unified,
    decode_circuit_z,
    rollout_h31_worm,
)
from r_elegans.brain.conductance_network_h31 import H31NetworkConfig, build_h31_network_from_core_sample
from train_h31_chemotaxis_2d import make_2d_plume, make_chemotaxis_worlds
from train_h31_omega_turn import _turn_metrics, make_omega_worlds, make_riv_schedule
from train_h31_realistic_agar import window_bio_agar_metrics
from train_h31_unified import make_nacl_escape_single_world, score_unified_jax
from validate_h31_chemotaxis_2d import _arena_summary


def validate_unified(path: str, index: int = 0) -> dict:
    d = json.load(open(path))
    cand = d["candidates"][index]
    mode = str(d["mode"])
    z = jnp.asarray(cand["z"], dtype=jnp.float64)
    cfg = d["config"]
    arena = d["arena"]
    dt_s = float(cfg["dt_s"])
    substeps = int(cfg["brain_substeps"])
    stride = int(cfg["stride"])
    n_c = int(cfg["train_n_steps_chemo"])
    n_z = int(cfg["train_n_steps_zero"])
    n_e = int(cfg["train_n_steps_extra"])
    src_x, src_y = float(arena["src_x_mm"]), float(arena["src_y_mm"])
    peak_um, width_mm = float(arena["peak_um"]), float(arena["width_mm"])
    tonic_min = float(d.get("chemo_tonic_min", 0.50))
    sample_dt = dt_s * stride

    d_core = json.load(open(d["core_fit"]))
    sample = sample_from_fit(d_core, int(d.get("core_index", 0)))
    base_net, _ = build_h31_network_from_core_sample(sample, H31NetworkConfig())
    assets = build_worm_static_assets(base_net, medium="agar", proprio_mode="boyle2012")
    priors = circuit_priors_unified() if mode == "forage_escape" else circuit_priors_chemotaxis_awc()
    vals = decode_circuit_z(z, priors)

    wl, wr, wf, wz = make_chemotaxis_worlds(src_x, src_y, peak_um, width_mm, plume_mode="awc_benzaldehyde", awc_pre_adapted=True)
    if mode == "forage_escape":
        w_extra = make_nacl_escape_single_world()
        sched_riv = None
    else:
        w_extra, _ = make_omega_worlds(5.0)
        sched_riv = make_riv_schedule(n_e // stride, sample_dt, t_on_s=3.0, t_off_s=5.0, riv_pA=20.0)

    repro_loss, _ = jax.jit(
        lambda zv: score_unified_jax(
            zv, assets, priors, wl, wr, wf, wz,
            mode=mode, w_extra=w_extra, sched_riv=sched_riv,
            src_x_mm=src_x, src_y_mm=src_y, chemo_tonic_min=tonic_min,
            dt_s=dt_s, n_steps_chemo=n_c, n_steps_zero=n_z, n_steps_extra=n_e,
            brain_substeps=substeps, stride=stride,
        )
    )(z)
    repro_diff = abs(float(repro_loss) - float(cand["loss"]))

    def _run(w, n_st, sched=None, enable_a=False, **kw):
        return jax.jit(
            lambda vv, ww: rollout_h31_worm(
                vv, assets, ww, dt_s=dt_s, n_steps=n_st, brain_substeps=substeps,
                injected_schedule_pA=sched, enable_a_proprio=enable_a,
                decouple_avb_gap=(mode == "forage_escape"),
                enable_ria_compartments=True, enable_awc_steering=True,
                stride=stride, return_diagnostics=True, chemo_tonic_min=tonic_min, **kw,
            )
        )(vals, w)

    # 1. Chemotaxis nominal 15 s + unseen FAR 24 s + zero_chemical
    al, pl, hl, cl, hvl, dvl = _run(wl, n_c)
    ar, pr, hr, cr, hvr, dvr = _run(wr, n_c)
    af, pf, hf, cf, hvf, dvf = _run(wf, n_c)
    az, pz, hz, cz, hvz, dvz = _run(wz, n_z)
    nom_chemo = {
        "LEFT": _arena_summary(al, pl, hl, cl, hvl, dvl, src_x, +src_y, sample_dt),
        "RIGHT": _arena_summary(ar, pr, hr, cr, hvr, dvr, src_x, -src_y, sample_dt),
        "FLAT": _arena_summary(af, pf, hf, cf, hvf, dvf, None, None, sample_dt),
        "ZERO": _arena_summary(az, pz, hz, cz, hvz, dvz, None, None, sample_dt),
    }
    wfl = make_2d_plume(2.6, +2.0, peak_um=peak_um, width_mm=2.0, plume_mode="awc_benzaldehyde", awc_pre_adapted=True)
    wfr = make_2d_plume(2.6, -2.0, peak_um=peak_um, width_mm=2.0, plume_mode="awc_benzaldehyde", awc_pre_adapted=True)
    n_24 = int(round(24.0 / dt_s))
    unseen_far = {
        "FAR_LEFT": _arena_summary(*_run(wfl, n_24), 2.6, +2.0, sample_dt),
        "FAR_RIGHT": _arena_summary(*_run(wfr, n_24), 2.6, -2.0, sample_dt),
    }

    # 2. Second skill validation
    ix = lambda s: int(round(s / sample_dt))
    if mode == "forage_escape":
        a_r, p_r, h_r, c_r, hv_r, dv_r = _run(w_extra, n_e, enable_a=True)
        a_rb, p_rb, h_rb, c_rb, hv_rb, dv_rb = _run(w_extra, n_e, enable_a=True, zero_chemical=True)
        wm = lambda a, p, h, c, hv, dv, s0, s1: {
            k: round(float(v), 4)
            for k, v in window_bio_agar_metrics(a, p, h, c, hv, dv, ix(s0), ix(s1), sample_dt, f_lo=0.40, f_hi=1.80).items()
            if k in ("max_rng", "min_reg_brms", "adj_wquad", "fwd_bl_s", "dom_freq", "band_frac")
        }
        extra_res = {
            "rest_0p5_to_1p4s": wm(a_r, p_r, h_r, c_r, hv_r, dv_r, 0.5, 1.4),
            "rev_4_to_8p5s": wm(a_r, p_r, h_r, c_r, hv_r, dv_r, 4.0, 8.5),
            "stop_9p5_to_12s": wm(a_r, p_r, h_r, c_r, hv_r, dv_r, 9.5, 12.0),
            "sensory_blocked_rev": wm(a_rb, p_rb, h_rb, c_rb, hv_rb, dv_rb, 4.0, 8.5),
        }
        extra_checks = {
            "escape_speed_neg": extra_res["rev_4_to_8p5s"]["fwd_bl_s"] <= -0.15,
            "escape_wave_neg": extra_res["rev_4_to_8p5s"]["adj_wquad"] <= -0.40,
            "escape_stop_quiet": extra_res["stop_9p5_to_12s"]["max_rng"] < 0.03,
            "escape_sensory_blocked": extra_res["sensory_blocked_rev"]["max_rng"] < 0.02,
        }
    else:
        a_o, p_o, h_o, c_o, hv_o, dv_o = _run(w_extra, n_e, sched=sched_riv)
        a_s, p_s, h_s, c_s, hv_s, dv_s = _run(w_extra, n_e, sched=None)
        tm = _turn_metrics(a_o, p_o, h_o, sample_dt, t_on_s=3.0, t_off_s=5.0)
        mp = window_bio_agar_metrics(a_o, p_o, h_o, c_o, hv_o, dv_o, ix(7.5), int(a_o.shape[0]), sample_dt, f_lo=0.35, f_hi=1.40)
        ms = window_bio_agar_metrics(a_s, p_s, h_s, c_s, hv_s, dv_s, ix(1.5), int(a_s.shape[0]), sample_dt, f_lo=0.35, f_hi=1.40)
        extra_res = {
            "omega_d_head_deg": round(float(np.degrees(float(tm["d_head_abs"]))), 2),
            "omega_peak_head_rad": round(float(tm["peak_head_rad"]), 4),
            "omega_dir_cos": round(float(tm["dir_cos"]), 4),
            "omega_post_fwd": round(float(mp["fwd_bl_s"]), 4),
            "no_riv_straight_deg": round(float(np.degrees(abs(float(h_s[-1] - h_s[ix(1.5)])))), 2),
            "no_riv_fwd": round(float(ms["fwd_bl_s"]), 4),
        }
        extra_checks = {
            "omega_turns_ge120deg": float(tm["d_head_abs"]) >= 2.09,
            "omega_reverses_dir": float(tm["dir_cos"]) <= -0.25,
            "omega_post_fwd": float(mp["fwd_bl_s"]) >= 0.10,
            "no_riv_straight": abs(float(h_s[-1] - h_s[ix(1.5)])) <= 0.45,
        }

    nl, nr, nf = nom_chemo["LEFT"], nom_chemo["RIGHT"], nom_chemo["FLAT"]
    checks = {
        "repro_ok": repro_diff < 1e-4,
        "chemo_left_ok": nl["ci_end"] >= 0.45 and nl["end_y_mm"] >= 0.45,
        "chemo_right_ok": nr["ci_end"] >= 0.45 and nr["end_y_mm"] <= -0.45,
        "chemo_bilat_sep": (nl["end_y_mm"] - nr["end_y_mm"]) >= 0.90,
        "chemo_flat_straight": abs(nf["end_y_mm"]) <= 0.40 and nf["end_x_mm"] >= 1.50,
        "zero_chemical_silent": nom_chemo["ZERO"]["max_rng"] < 0.03,
        **extra_checks,
    }
    return {
        "file": path,
        "mode": mode,
        "init_from": d.get("init_from"),
        "generations_done": d["generations_done"],
        "restarts_done": d.get("restarts_done", 0),
        "elapsed_s": d["elapsed_s"],
        "stored_loss": round(float(cand["loss"]), 5),
        "reproduced_loss": round(float(repro_loss), 5),
        "repro_diff": round(repro_diff, 8),
        "unified_gate": {"passed_all": all(checks.values()), "checks": checks},
        "nominal_chemo_15s": nom_chemo,
        "unseen_far_24s": unseen_far,
        "extra_skill": extra_res,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("files", nargs="+")
    ap.add_argument("--index", type=int, default=0)
    a = ap.parse_args()
    out = [validate_unified(f, a.index) for f in a.files]
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
