"""Untruncated post-run validator for Boyle-2012 H1.2 checkpoints (command & pure chemosensory)."""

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
    decode_circuit_z,
    rollout_h31_worm,
)
from r_elegans.brain.conductance_network_h31 import H31NetworkConfig, build_h31_network_from_core_sample
from train_h31_boyle_h12 import (
    make_avb_pvc_h12_schedules,
    score_boyle_h12_jax,
    window_boyle_metrics,
)
from train_h31_stage2_control import make_sensory_h12_worlds
from train_h31_swim_stage1b import make_neutral_world
from train_h31_tonic_rms_h12 import MEDIUM_SPECS, make_tonic_h12_worlds


def _fmt(m: dict) -> dict[str, float]:
    keys = (
        "tail_brms", "mid_brms", "head_brms", "min_reg_brms",
        "tail_rms", "mid_rms", "head_rms", "min_reg_rms",
        "tail_rng", "mid_rng", "head_rng", "min_reg_rng", "max_rng",
        "tail_cyc", "mid_cyc", "head_cyc", "min_cyc",
        "adj_wquad", "wave_fwd", "fwd_bl_s", "dom_freq", "band_frac",
        "cord_ac_mV", "head_ac_mV", "dv_ac",
    )
    return {k: round(float(m[k]), 4) for k in keys if k in m}


def _top_params(z_list, vals_np, priors, k=16):
    z_np = np.asarray(z_list, dtype=np.float64)
    top_idx = np.argsort(-np.abs(z_np))[:k]
    return {priors[i].name: {"z": round(float(z_np[i]), 2), "val": round(float(vals_np[i]), 4)} for i in top_idx}


def validate_boyle_h12(path: str, index: int = 0) -> dict:
    d = json.load(open(path))
    cand = d["candidates"][index]
    z = jnp.asarray(cand["z"], dtype=jnp.float64)
    cfg_r = d["config"]
    cmode = str(d["control_mode"])
    medium = str(d["medium"])
    other_medium = "liquid" if medium == "agar" else "agar"
    proprio_mode = str(d.get("proprio_mode", "boyle2012"))
    chemo_tonic_min = float(d.get("chemo_tonic_min", 0.50))
    head_boost = bool(d.get("head_boost", False))
    avb_pA = float(d.get("avb_pA", 20.0))
    pvc_pA = float(d.get("pvc_pA", 20.0))
    dt_s = float(cfg_r["dt_s"])
    substeps = int(cfg_r["brain_substeps"])
    stride = int(cfg_r["stride"])
    n_steps_24 = int(round(24.0 / dt_s))
    n_chunks_24 = n_steps_24 // stride
    sample_dt = dt_s * stride
    ix = lambda s: int(round(s / sample_dt))

    d_core = json.load(open(d["core_fit"]))
    sample = sample_from_fit(d_core, int(d.get("core_index", 0)))
    base_net, _ = build_h31_network_from_core_sample(sample, H31NetworkConfig())
    assets = build_worm_static_assets(base_net, medium=medium, proprio_mode=proprio_mode)
    assets_other = build_worm_static_assets(base_net, medium=other_medium, proprio_mode=proprio_mode)
    priors = circuit_priors()
    vals = decode_circuit_z(z, priors)
    vals_np = np.asarray(vals)

    # 1. Exact reproduction of training loss
    n_tr_a, n_tr_b = int(cfg_r["train_n_steps_a"]), int(cfg_r["train_n_steps_b"])
    if cmode == "command":
        wa_tr = wb_tr = make_neutral_world()
        sa_tr, sb_tr = make_avb_pvc_h12_schedules(
            assets, avb_pA=avb_pA, pvc_pA=pvc_pA,
            n_chunks_a=n_tr_a // stride, n_chunks_b=n_tr_b // stride, sample_dt=sample_dt,
        )
        world_a = world_b = world_v = make_neutral_world()
        sched_a, sched_b = make_avb_pvc_h12_schedules(
            assets, avb_pA=avb_pA, pvc_pA=pvc_pA,
            n_chunks_a=n_chunks_24, n_chunks_b=n_chunks_24, sample_dt=sample_dt, varied=False,
        )
        sched_v, _ = make_avb_pvc_h12_schedules(
            assets, avb_pA=avb_pA, pvc_pA=pvc_pA,
            n_chunks_a=n_chunks_24, n_chunks_b=n_chunks_24, sample_dt=sample_dt, varied=True,
        )
    else:
        wa_tr, wb_tr = make_tonic_h12_worlds()
        sa_tr = sb_tr = None
        world_a, world_b = make_sensory_h12_worlds(varied=False)
        world_v, _ = make_sensory_h12_worlds(varied=True)
        sched_a = sched_b = sched_v = None

    repro_loss, repro_m = jax.jit(
        lambda zv: score_boyle_h12_jax(
            zv, assets, priors, wa_tr, wb_tr, sa_tr, sb_tr,
            medium=medium, chemo_tonic_min=chemo_tonic_min, head_boost=head_boost,
            dt_s=dt_s, n_steps_a=n_tr_a, n_steps_b=n_tr_b, brain_substeps=substeps, stride=stride,
        )
    )(z)
    repro_diff = abs(float(repro_loss) - float(cand["loss"]))

    # 2. Full 24 s H1.2 Trial A + 24 s No-Cue Trial B
    @jax.jit
    def _run_24(v, ast, w, sc):
        return rollout_h31_worm(
            v, ast, w, dt_s=dt_s, n_steps=n_steps_24, brain_substeps=substeps,
            injected_schedule_pA=sc, stride=stride, return_diagnostics=True, chemo_tonic_min=chemo_tonic_min,
        )

    ang_a, pos_a, head_a, cv_a, hv_a, dv_a = _run_24(vals, assets, world_a, sched_a)
    ang_b, pos_b, head_b, cv_b, hv_b, dv_b = _run_24(vals, assets, world_b, sched_b)

    def _summarize_24(ang, pos, head, cv, hv, dv):
        return {
            "rest0_1_to_3s": _fmt(window_boyle_metrics(ang, pos, head, cv, hv, dv, ix(1.0), ix(3.0), sample_dt)),
            "swim1_full_4p5_to_11s": _fmt(window_boyle_metrics(ang, pos, head, cv, hv, dv, ix(4.5), ix(11.0), sample_dt)),
            "swim1_late_6_to_11s": _fmt(window_boyle_metrics(ang, pos, head, cv, hv, dv, ix(6.0), ix(11.0), sample_dt)),
            "stop_13p5_to_16s": _fmt(window_boyle_metrics(ang, pos, head, cv, hv, dv, ix(13.5), ix(16.0), sample_dt)),
            "swim2_full_17p5_to_24s": _fmt(window_boyle_metrics(ang, pos, head, cv, hv, dv, ix(17.5), ix(24.0), sample_dt)),
            "swim2_late_19_to_24s": _fmt(window_boyle_metrics(ang, pos, head, cv, hv, dv, ix(19.0), ix(24.0), sample_dt)),
        }

    full_24s = _summarize_24(ang_a, pos_a, head_a, cv_a, hv_a, dv_a)
    full_24s["nocue_3_to_24s"] = _fmt(window_boyle_metrics(ang_b, pos_b, head_b, cv_b, hv_b, dv_b, ix(3.0), ix(24.0), sample_dt))

    # 3. dt/2 + h/2 convergence on full 24 s Trial A
    ang_f, pos_f, head_f, cv_f, hv_f, dv_f = jax.jit(
        lambda v: rollout_h31_worm(
            v, assets, world_a, dt_s=dt_s * 0.5, n_steps=n_steps_24 * 2, brain_substeps=substeps,
            injected_schedule_pA=sched_a, stride=stride * 2, return_diagnostics=True, chemo_tonic_min=chemo_tonic_min,
        )
    )(vals)
    dt_diff = float(np.max(np.abs(np.asarray(ang_a) - np.asarray(ang_f))))
    fine_24s = {
        "swim1_late_6_to_11s": _fmt(window_boyle_metrics(ang_f, pos_f, head_f, cv_f, hv_f, dv_f, ix(6.0), ix(11.0), sample_dt)),
        "stop_13p5_to_16s": _fmt(window_boyle_metrics(ang_f, pos_f, head_f, cv_f, hv_f, dv_f, ix(13.5), ix(16.0), sample_dt)),
        "swim2_late_19_to_24s": _fmt(window_boyle_metrics(ang_f, pos_f, head_f, cv_f, hv_f, dv_f, ix(19.0), ix(24.0), sample_dt)),
    }

    # 4. Controls & ablations (scored on late sustained 6-11 s)
    ctrls = {}
    ctrl_specs = [
        ("held_voltage", {"hold_voltage": True}),
        ("zero_all_proprio", {"zero_proprio": True}),
        ("zero_smd_proprio", {"zero_smd_proprio": True}),
        ("zero_b_proprio", {"zero_b_proprio": True}),
    ]
    if cmode == "sensory":
        ctrl_specs.insert(1, ("sensory_blocked", {"zero_chemical": True}))
    for name, kw in ctrl_specs:
        a_x, p_x, h_x, cv_x, hv_x, dv_x = jax.jit(
            lambda v, k=kw: rollout_h31_worm(
                v, assets, world_a, dt_s=dt_s, n_steps=n_steps_24, brain_substeps=substeps,
                injected_schedule_pA=sched_a, stride=stride, return_diagnostics=True,
                chemo_tonic_min=chemo_tonic_min, **k,
            )
        )(vals)
        ctrls[name] = _fmt(window_boyle_metrics(a_x, p_x, h_x, cv_x, hv_x, dv_x, ix(6.0), ix(11.0), sample_dt))

    # 5. Unseen varied cue timing generalization
    a_v, p_v, h_v, cv_v, hv_v, dv_v = _run_24(vals, assets, world_v, sched_v)
    varied_24s = {
        "rest0_0p5_to_2s": _fmt(window_boyle_metrics(a_v, p_v, h_v, cv_v, hv_v, dv_v, ix(0.5), ix(2.0), sample_dt)),
        "swim1_late_5_to_8p5s": _fmt(window_boyle_metrics(a_v, p_v, h_v, cv_v, hv_v, dv_v, ix(5.0), ix(8.5), sample_dt)),
        "stop_11p5_to_14s": _fmt(window_boyle_metrics(a_v, p_v, h_v, cv_v, hv_v, dv_v, ix(11.5), ix(14.0), sample_dt)),
        "swim2_late_17_to_24s": _fmt(window_boyle_metrics(a_v, p_v, h_v, cv_v, hv_v, dv_v, ix(17.0), ix(24.0), sample_dt)),
    }

    # 6. Zero-shot cross-medium transfer (agar <-> liquid)
    a_o, p_o, h_o, cv_o, hv_o, dv_o = _run_24(vals, assets_other, world_a, sched_a)
    cross_24s = _summarize_24(a_o, p_o, h_o, cv_o, hv_o, dv_o)

    spec = MEDIUM_SPECS[medium]
    s1 = full_24s["swim1_late_6_to_11s"]
    s2 = full_24s["swim2_late_19_to_24s"]
    v1 = varied_24s["swim1_late_5_to_8p5s"]
    v2 = varied_24s["swim2_late_17_to_24s"]
    checks = {
        "repro_ok": repro_diff < 1e-4,
        "quiet_rest0_lt0p02": full_24s["rest0_1_to_3s"]["max_rng"] < 0.02,
        "quiet_stop_lt0p02": full_24s["stop_13p5_to_16s"]["max_rng"] < 0.02,
        "quiet_nocue_lt0p02": full_24s["nocue_3_to_24s"]["max_rng"] < 0.02,
        "late_swim1_brms_ok": s1["min_reg_brms"] >= spec["pass_min_rms"],
        "late_swim1_wquad_ok": s1["adj_wquad"] >= 0.40,
        "late_swim1_fwd_ok": s1["fwd_bl_s"] >= spec["pass_fwd"],
        "late_swim2_brms_ok": s2["min_reg_brms"] >= spec["pass_min_rms"],
        "late_swim2_fwd_ok": s2["fwd_bl_s"] >= spec["pass_fwd"],
        "freq_band_ok": (0.8 <= s1["dom_freq"] <= 2.5) and (s1["band_frac"] >= 0.35),
        "varied_timing_ok": (
            varied_24s["rest0_0p5_to_2s"]["max_rng"] < 0.02
            and varied_24s["stop_11p5_to_14s"]["max_rng"] < 0.02
            and v1["min_reg_brms"] >= spec["pass_min_rms"]
            and v1["fwd_bl_s"] >= spec["pass_fwd"]
            and v2["min_reg_brms"] >= spec["pass_min_rms"]
            and v2["fwd_bl_s"] >= spec["pass_fwd"]
        ),
    }
    if cmode == "sensory":
        checks["sensory_blocked_lt0p02"] = ctrls["sensory_blocked"]["max_rng"] < 0.02

    return {
        "file": path,
        "control_mode": cmode,
        "medium": medium,
        "other_medium": other_medium,
        "proprio_mode": proprio_mode,
        "chemo_tonic_min": chemo_tonic_min,
        "init_from": d.get("init_from"),
        "init_mode": d.get("init_mode", "default"),
        "freeze_motor": bool(d.get("freeze_motor", False)),
        "frozen_params_count": len(d.get("frozen_params", [])),
        "core_fit": d["core_fit"],
        "generations_done": d["generations_done"],
        "restarts_done": d.get("restarts_done", 0),
        "elapsed_s": d["elapsed_s"],
        "stored_loss": round(float(cand["loss"]), 5),
        "reproduced_loss": round(float(repro_loss), 5),
        "repro_diff": round(repro_diff, 8),
        "train_metrics": {k: round(float(repro_m[k]), 5) for k in sorted(repro_m)},
        "boyle_h12_gate": {"passed_all": all(checks.values()), "checks": checks},
        "full_24s_h12": full_24s,
        "half_step_convergence": {"dt_angle_max_diff_rad": round(dt_diff, 6), "fine_late_windows": fine_24s},
        "controls_late_6_to_11s": ctrls,
        "varied_timing_24s": varied_24s,
        f"zero_shot_{other_medium}_24s": cross_24s,
        "top_circuit_params": _top_params(cand["z"], vals_np, priors),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("files", nargs="+")
    ap.add_argument("--index", type=int, default=0)
    a = ap.parse_args()
    out = [validate_boyle_h12(f, a.index) for f in a.files]
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
