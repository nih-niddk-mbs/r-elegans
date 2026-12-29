"""Untruncated 2D Spatial Chemotaxis validator (CHE-02 + MOV-03): nominal, unseen plumes, controls, dt/2+h/2, and H1.2 retention."""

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
    circuit_priors,
    circuit_priors_chemotaxis,
    circuit_priors_chemotaxis_awc,
    decode_circuit_z,
    rollout_h31_worm,
)
from r_elegans.brain.conductance_network_h31 import H31NetworkConfig, build_h31_network_from_core_sample
from train_h31_chemotaxis_2d import make_2d_plume, make_chemotaxis_worlds, score_chemotaxis_2d_jax
from train_h31_realistic_agar import window_bio_agar_metrics
from train_h31_stage2_control import make_sensory_h12_worlds


def _top_params(z_list, vals_np, priors, k=16):
    z_np = np.asarray(z_list, dtype=np.float64)
    top_idx = np.argsort(-np.abs(z_np))[:k]
    return {priors[i].name: {"z": round(float(z_np[i]), 2), "val": round(float(vals_np[i]), 4)} for i in top_idx}


def _arena_summary(a, p, h, c, hv, dv, src_x_mm: float | None, src_y_mm: float | None, sample_dt: float) -> dict[str, float]:
    pm = np.asarray(p) * 1e3
    hh = np.asarray(h)
    i0 = int(round(3.0 / sample_dt))
    m = window_bio_agar_metrics(a, p, h, c, hv, dv, i0, int(a.shape[0]), sample_dt, f_lo=0.35, f_hi=1.40)
    out = {
        "end_x_mm": round(float(pm[-1, 0]), 4),
        "end_y_mm": round(float(pm[-1, 1]), 4),
        "d_heading_rad": round(float(hh[-1] - hh[0]), 4),
        "max_rng": round(float(m["max_rng"]), 4),
        "min_reg_brms": round(float(m["min_reg_brms"]), 4),
        "adj_wquad": round(float(m["adj_wquad"]), 4),
        "dom_freq": round(float(m["dom_freq"]), 4),
        "band_frac": round(float(m["band_frac"]), 4),
    }
    if src_x_mm is not None and src_y_mm is not None:
        tgt = np.array([src_x_mm, src_y_mm], dtype=np.float64)
        dist0 = float(np.linalg.norm(tgt))
        dists = np.linalg.norm(pm - tgt[None, :], axis=1)
        out["dist0_mm"] = round(dist0, 4)
        out["dist_end_mm"] = round(float(dists[-1]), 4)
        out["dist_min_mm"] = round(float(np.min(dists)), 4)
        out["ci_end"] = round((dist0 - float(dists[-1])) / dist0, 4)
        out["ci_best"] = round((dist0 - float(np.min(dists))) / dist0, 4)
    return out


def validate_chemotaxis_2d(path: str, index: int = 0) -> dict:
    d = json.load(open(path))
    cand = d["candidates"][index]
    z = jnp.asarray(cand["z"], dtype=jnp.float64)
    cfg_r = d["config"]
    arena = d["arena"]
    dt_s = float(cfg_r["dt_s"])
    substeps = int(cfg_r["brain_substeps"])
    stride = int(cfg_r["stride"])
    n_tr = int(cfg_r["train_n_steps"])
    n_tr_z = int(cfg_r.get("train_n_steps_zero", 1500))
    enable_ria = bool(d.get("enable_ria_compartments", False))
    enable_awc = bool(d.get("enable_awc_steering", False))
    plume_mode = str(d.get("plume_mode", "diacetyl"))
    smooth_pen = bool(d.get("smooth_penalty", False))
    steer_pri = bool(d.get("steer_priority", False))
    sym_bal = bool(d.get("sym_balance", False))
    inc_far = bool(d.get("include_far_plumes", False))
    has_zero = "train_n_steps_zero" in cfg_r
    tonic_min = float(d.get("chemo_tonic_min", 0.15))
    src_x, src_y = float(arena["src_x_mm"]), float(arena["src_y_mm"])
    peak_um, width_mm = float(arena["peak_um"]), float(arena["width_mm"])
    sample_dt = dt_s * stride

    d_core = json.load(open(d["core_fit"]))
    sample = sample_from_fit(d_core, int(d.get("core_index", 0)))
    base_net, _ = build_h31_network_from_core_sample(sample, H31NetworkConfig())
    assets = build_worm_static_assets(base_net, medium="agar", proprio_mode="boyle2012")
    priors = (
        circuit_priors_chemotaxis_awc()
        if enable_awc
        else (circuit_priors_chemotaxis() if enable_ria else circuit_priors())
    )
    vals = decode_circuit_z(z, priors)
    vals_np = np.asarray(vals)

    # 1. Exact reproduction
    wl, wr, wf, wz = make_chemotaxis_worlds(
        src_x, src_y, peak_um, width_mm, plume_mode=plume_mode, awc_pre_adapted=enable_awc
    )
    repro_loss, _ = jax.jit(
        lambda zv: score_chemotaxis_2d_jax(
            zv, assets, priors, wl, wr, wf, wz if has_zero else None,
            src_x_mm=src_x, src_y_mm=src_y, chemo_tonic_min=tonic_min,
            enable_ria_compartments=enable_ria,
            enable_awc_steering=enable_awc,
            smooth_penalty=smooth_pen,
            steer_priority=steer_pri,
            sym_balance=sym_bal,
            include_far_plumes=inc_far,
            plume_mode=plume_mode,
            peak_um=peak_um,
            dt_s=dt_s, n_steps=n_tr, n_steps_zero=n_tr_z, brain_substeps=substeps, stride=stride,
        )
    )(z)
    repro_diff = abs(float(repro_loss) - float(cand["loss"]))

    def _run(v, w, n_st: int, dt: float = dt_s, st: int = stride, **kw):
        return jax.jit(
            lambda vv, ww: rollout_h31_worm(
                vv, assets, ww, dt_s=dt, n_steps=n_st, brain_substeps=substeps,
                enable_ria_compartments=enable_ria,
                enable_awc_steering=enable_awc,
                stride=st, return_diagnostics=True, chemo_tonic_min=tonic_min, **kw,
            )
        )(v, w)

    # 2. Full 24 s nominal + unseen 2D plumes
    n_24 = int(round(24.0 / dt_s))
    n_15 = n_tr
    al, pl, hl, cl, hvl, dvl = _run(vals, wl, n_15)
    ar, pr, hr, cr, hvr, dvr = _run(vals, wr, n_15)
    af, pf, hf, cf, hvf, dvf = _run(vals, wf, n_15)
    nominal_15s = {
        "LEFT": _arena_summary(al, pl, hl, cl, hvl, dvl, src_x, +src_y, sample_dt),
        "RIGHT": _arena_summary(ar, pr, hr, cr, hvr, dvr, src_x, -src_y, sample_dt),
        "FLAT": _arena_summary(af, pf, hf, cf, hvf, dvf, None, None, sample_dt),
    }

    unseen_24s = {}
    for name, (ux, uy, uw) in (
        ("FAR_LEFT", (2.6, +2.0, 2.0)),
        ("FAR_RIGHT", (2.6, -2.0, 2.0)),
        ("SHARP_LEFT", (1.0, +1.5, 1.4)),
        ("SHARP_RIGHT", (1.0, -1.5, 1.4)),
    ):
        wu = make_2d_plume(ux, uy, peak_um=peak_um, width_mm=uw, plume_mode=plume_mode, awc_pre_adapted=enable_awc)
        au, pu, hu, cu, hvu, dvu = _run(vals, wu, n_24)
        unseen_24s[name] = _arena_summary(au, pu, hu, cu, hvu, dvu, ux, uy, sample_dt)

    # 3. dt/2 + h/2 convergence on nominal LEFT & RIGHT
    alf, plf, hlf, clf, hvlf, dvlf = _run(vals, wl, n_15 * 2, dt=dt_s * 0.5, st=stride * 2)
    arf, prf, hrf, crf, hvrf, dvrf = _run(vals, wr, n_15 * 2, dt=dt_s * 0.5, st=stride * 2)
    dt_pos_diff_mm = float(
        max(
            np.max(np.abs(np.asarray(pl) - np.asarray(plf))) * 1e3,
            np.max(np.abs(np.asarray(pr) - np.asarray(prf))) * 1e3,
        )
    )
    fine_15s = {
        "LEFT": _arena_summary(alf, plf, hlf, clf, hvlf, dvlf, src_x, +src_y, sample_dt),
        "RIGHT": _arena_summary(arf, prf, hrf, crf, hvrf, dvrf, src_x, -src_y, sample_dt),
    }

    # 4. Mechanistic controls on LEFT & RIGHT
    ctrls = {}
    ctrl_specs = [
        ("zero_chemical", {"zero_chemical": True}),
        ("held_voltage", {"hold_voltage": True}),
        ("zero_smd_proprio", {"zero_smd_proprio": True}),
    ]
    if enable_ria:
        ctrl_specs.append(("zero_ria_compartments", {"zero_ria_compartments": True}))
    for name, kw in ctrl_specs:
        axl, pxl, hxl, cxl, hvxl, dvxl = _run(vals, wl, n_15, **kw)
        axr, pxr, hxr, cxr, hvxr, dvxr = _run(vals, wr, n_15, **kw)
        ctrls[name] = {
            "LEFT": _arena_summary(axl, pxl, hxl, cxl, hvxl, dvxl, src_x, +src_y, sample_dt),
            "RIGHT": _arena_summary(axr, pxr, hxr, cxr, hvxr, dvxr, src_x, -src_y, sample_dt),
        }

    # 5. Bonus: standard 24 s H1.2 Start/Stop/Restart retention check
    wa_h12, wb_h12 = make_sensory_h12_worlds()
    ah, ph, hh, ch, hvh, dvh = _run(vals, wa_h12, n_24)
    an, pn, hn, cn, hvn, dvn = _run(vals, wb_h12, n_24)
    ix = lambda s: int(round(s / sample_dt))
    wm = lambda a, p, h, c, hv, dv, s0, s1: {
        k: round(float(v), 4)
        for k, v in window_bio_agar_metrics(a, p, h, c, hv, dv, ix(s0), ix(s1), sample_dt, f_lo=0.35, f_hi=1.40).items()
        if k in ("max_rng", "min_reg_brms", "adj_wquad", "fwd_bl_s", "dom_freq", "band_frac")
    }
    h12_retention = {
        "rest0_1_to_3s": wm(ah, ph, hh, ch, hvh, dvh, 1.0, 3.0),
        "swim1_late_6_to_11s": wm(ah, ph, hh, ch, hvh, dvh, 6.0, 11.0),
        "stop_13p5_to_16s": wm(ah, ph, hh, ch, hvh, dvh, 13.5, 16.0),
        "swim2_late_19_to_24s": wm(ah, ph, hh, ch, hvh, dvh, 19.0, 24.0),
        "nocue_3_to_24s": wm(an, pn, hn, cn, hvn, dvn, 3.0, 24.0),
    }

    nl, nr, nf = nominal_15s["LEFT"], nominal_15s["RIGHT"], nominal_15s["FLAT"]
    fl, fr = unseen_24s["FAR_LEFT"], unseen_24s["FAR_RIGHT"]
    checks = {
        "repro_ok": repro_diff < 1e-4,
        "left_approaches_peak": nl["ci_end"] >= 0.45 and nl["end_y_mm"] >= 0.45,
        "right_approaches_peak": nr["ci_end"] >= 0.45 and nr["end_y_mm"] <= -0.45,
        "bilateral_sep_ge0p9mm": (nl["end_y_mm"] - nr["end_y_mm"]) >= 0.90,
        "flat_straight_fwd": abs(nf["end_y_mm"]) <= 0.40 and nf["end_x_mm"] >= 1.50,
        "unseen_far_bilateral": fl["ci_best"] >= 0.40 and fr["ci_best"] >= 0.40 and (fl["end_y_mm"] - fr["end_y_mm"]) >= 0.80,
        "zero_chemical_silent": ctrls["zero_chemical"]["LEFT"]["max_rng"] < 0.05 and abs(ctrls["zero_chemical"]["LEFT"]["end_y_mm"]) < 0.05,
        "held_voltage_silent": ctrls["held_voltage"]["LEFT"]["max_rng"] < 0.02,
        "fine_dt_bilateral_ok": fine_15s["LEFT"]["end_y_mm"] >= 0.40 and fine_15s["RIGHT"]["end_y_mm"] <= -0.40,
    }

    return {
        "file": path,
        "plume_mode": plume_mode,
        "enable_ria_compartments": enable_ria,
        "enable_awc_steering": enable_awc,
        "init_from": d.get("init_from"),
        "core_fit": d["core_fit"],
        "generations_done": d["generations_done"],
        "restarts_done": d.get("restarts_done", 0),
        "elapsed_s": d["elapsed_s"],
        "stored_loss": round(float(cand["loss"]), 5),
        "reproduced_loss": round(float(repro_loss), 5),
        "repro_diff": round(repro_diff, 8),
        "chemotaxis_gate": {"passed_all": all(checks.values()), "checks": checks},
        "nominal_15s": nominal_15s,
        "unseen_24s": unseen_24s,
        "half_step_convergence": {"dt_pos_max_diff_mm": round(dt_pos_diff_mm, 4), "fine_15s": fine_15s},
        "controls_15s": ctrls,
        "h12_retention_24s": h12_retention,
        "top_circuit_params": _top_params(cand["z"], vals_np, priors),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("files", nargs="+")
    ap.add_argument("--index", type=int, default=0)
    a = ap.parse_args()
    out = [validate_chemotaxis_2d(f, a.index) for f in a.files]
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
