"""Untruncated post-run validator for the 8-hour H3.1 multi-experiment campaign (Phase A & Phase B)."""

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
from train_h31_paired_onoff import (
    make_paired_command_schedules,
    make_paired_sensory_worlds,
    score_paired_onoff_jax,
)
from train_h31_stage2_control import make_command_schedule, make_sensory_h12_worlds, score_stage2_jax
from train_h31_swim_stage1b import make_drive_current, make_neutral_world, score_stage1b_jax, window_wave_metrics


def _fmt(m: dict) -> dict[str, float]:
    keys = (
        "tail_rng", "mid_rng", "head_rng", "min_reg_rng", "max_rng",
        "tail_cyc", "mid_cyc", "head_cyc", "min_cyc", "wave_fwd",
        "fwd_bl_s", "dom_freq", "band_frac", "cord_ac_mV", "head_ac_mV", "dv_ac",
    )
    return {k: round(float(m[k]), 4) for k in keys if k in m}


def _top_params(z_list, vals_np, priors, k=14):
    z_np = np.asarray(z_list, dtype=np.float64)
    top_idx = np.argsort(-np.abs(z_np))[:k]
    return {priors[i].name: {"z": round(float(z_np[i]), 2), "val": round(float(vals_np[i]), 4)} for i in top_idx}


def validate_phase_a(path: str, index: int = 0) -> dict:
    d = json.load(open(path))
    cand = d["candidates"][index]
    z = jnp.asarray(cand["z"], dtype=jnp.float64)
    cfg_r = d["config"]
    dt_s, n_steps, substeps, stride = float(cfg_r["dt_s"]), int(cfg_r["n_steps"]), int(cfg_r["brain_substeps"]), int(cfg_r["stride"])
    mode, avb_pA, rib_pA = d["drive_mode"], float(d["avb_pA"]), float(d["rib_pA"])

    d_core = json.load(open(d["core_fit"]))
    sample = sample_from_fit(d_core, int(d.get("core_index", 0)))
    base_net, _ = build_h31_network_from_core_sample(sample, H31NetworkConfig())
    assets = build_worm_static_assets(base_net)
    priors = circuit_priors()
    vals = decode_circuit_z(z, priors)
    world = make_neutral_world()
    drive_cur = make_drive_current(assets, mode, avb_pA, rib_pA)
    sample_dt = dt_s * stride

    repro_loss, repro_m = jax.jit(
        lambda zv: score_stage1b_jax(zv, assets, priors, world, drive_cur, dt_s=dt_s, n_steps=n_steps, brain_substeps=substeps, stride=stride)
    )(z)
    repro_diff = abs(float(repro_loss) - float(cand["loss"]))

    ang_nom, pos_nom, head_nom, cv_nom, hv_nom, dv_nom = jax.jit(
        lambda v: rollout_h31_worm(v, assets, world, dt_s=dt_s, n_steps=n_steps, brain_substeps=substeps, injected_current_pA=drive_cur, stride=stride, return_diagnostics=True)
    )(vals)

    # 24 s sustained persistence (score 12-24 s)
    n24 = int(round(24.0 / dt_s))
    ang_24, pos_24, head_24, cv_24, hv_24, dv_24 = jax.jit(
        lambda v: rollout_h31_worm(v, assets, world, dt_s=dt_s, n_steps=n24, brain_substeps=substeps, injected_current_pA=drive_cur, stride=stride, return_diagnostics=True)
    )(vals)
    i12 = int(round(12.0 / sample_dt))
    m_12_24 = window_wave_metrics(ang_24, pos_24, head_24, cv_24, hv_24, dv_24, i12, ang_24.shape[0], sample_dt)

    # Dose response (0x, 0.5x, 1.5x drive)
    i8 = int(round(8.0 / sample_dt))
    dose = {}
    for mult, label in ((0.0, "drive_0x"), (0.5, "drive_0p5x"), (1.5, "drive_1p5x")):
        c = drive_cur * mult
        a_d, p_d, h_d, cv_d, hv_d, dv_d = jax.jit(
            lambda v, cur: rollout_h31_worm(v, assets, world, dt_s=dt_s, n_steps=n_steps, brain_substeps=substeps, injected_current_pA=cur, stride=stride, return_diagnostics=True)
        )(vals, c)
        dose[label] = _fmt(window_wave_metrics(a_d, p_d, h_d, cv_d, hv_d, dv_d, i8, a_d.shape[0], sample_dt))

    # dt/2 + h/2 convergence
    ang_f, pos_f, head_f, cv_f, hv_f, dv_f = jax.jit(
        lambda v: rollout_h31_worm(v, assets, world, dt_s=dt_s * 0.5, n_steps=n_steps * 2, brain_substeps=substeps, injected_current_pA=drive_cur, stride=stride * 2, return_diagnostics=True)
    )(vals)
    dt_diff = float(np.max(np.abs(np.asarray(ang_nom) - np.asarray(ang_f))))
    m_fine = window_wave_metrics(ang_f, pos_f, head_f, cv_f, hv_f, dv_f, i8, ang_f.shape[0], sample_dt)

    # Controls & component proprioception ablations
    abl = {}
    for name, kw in (
        ("held_voltage", {"hold_voltage": True}),
        ("zero_all_proprio", {"zero_proprio": True}),
        ("zero_smd_proprio", {"zero_smd_proprio": True}),
        ("zero_b_proprio", {"zero_b_proprio": True}),
    ):
        a_x, p_x, h_x, cv_x, hv_x, dv_x = jax.jit(
            lambda v, k=kw: rollout_h31_worm(v, assets, world, dt_s=dt_s, n_steps=n_steps, brain_substeps=substeps, injected_current_pA=drive_cur, stride=stride, return_diagnostics=True, **k)
        )(vals)
        abl[name] = _fmt(window_wave_metrics(a_x, p_x, h_x, cv_x, hv_x, dv_x, i8, a_x.shape[0], sample_dt))

    return {
        "phase": "A",
        "file": path,
        "drive_mode": mode,
        "core_fit": d["core_fit"],
        "generations_done": d["generations_done"],
        "restarts_done": d.get("restarts_done", 0),
        "elapsed_s": d["elapsed_s"],
        "stored_loss": round(float(cand["loss"]), 5),
        "reproduced_loss": round(repro_loss_out, 5),
        "repro_diff": round(repro_diff, 8),
        "nominal_24s_h12": {k: round(float(repro_m[k]), 5) for k in sorted(repro_m)},
        "sustained_12_to_24s": _fmt(m_12_24),
        "dose_response_8_to_14s": dose,
        "half_step_convergence": {"dt_angle_max_diff_rad": round(dt_diff, 6), "fine_8_to_14s": _fmt(m_fine)},
        "controls_and_ablations_8_to_14s": abl,
        "top_circuit_params": _top_params(cand["z"], np.asarray(vals), priors),
    }


def validate_phase_b(path: str, index: int = 0) -> dict:
    d = json.load(open(path))
    cand = d["candidates"][index]
    z = jnp.asarray(cand["z"], dtype=jnp.float64)
    cfg_r = d["config"]
    dt_s, n_steps, substeps, stride = float(cfg_r["dt_s"]), int(cfg_r["n_steps"]), int(cfg_r["brain_substeps"]), int(cfg_r["stride"])
    cmode = d["control_mode"]
    drive_mode, avb_pA, rib_pA = d["drive_mode"], float(d["avb_pA"]), float(d["rib_pA"])

    d_core = json.load(open(d["core_fit"]))
    sample = sample_from_fit(d_core, int(d.get("core_index", 0)))
    base_net, _ = build_h31_network_from_core_sample(sample, H31NetworkConfig())
    assets = build_worm_static_assets(base_net)
    priors = circuit_priors()
    vals = decode_circuit_z(z, priors)
    sample_dt = dt_s * stride
    n_chunks = n_steps // stride
    ix = lambda s: int(round(s / sample_dt))

    if cmode == "sensory":
        world_a, world_b = make_sensory_h12_worlds(varied=False)
        sched_a, sched_b = None, None
        world_v, _ = make_sensory_h12_worlds(varied=True)
        sched_v = None
    else:
        world_a = world_b = world_v = make_neutral_world()
        sched_a, sched_b = make_command_schedule(assets, drive_mode, avb_pA, rib_pA, n_chunks, sample_dt, varied=False)
        sched_v, _ = make_command_schedule(assets, drive_mode, avb_pA, rib_pA, n_chunks, sample_dt, varied=True)

    repro_loss, repro_m = jax.jit(
        lambda zv: score_stage2_jax(zv, assets, priors, world_a, world_b, sched_a, sched_b, dt_s=dt_s, n_steps=n_steps, brain_substeps=substeps, stride=stride)
    )(z)
    if d.get("stage") == "H3.1_s2_propulsion_h12":
        from train_h31_s2_propulsion import make_compact_h12_worlds, score_s2_propulsion_jax

        wa_c, wb_c = make_compact_h12_worlds()
        tr_repro, _ = jax.jit(
            lambda zv: score_s2_propulsion_jax(
                zv, assets, priors, wa_c, wb_c,
                dt_s=dt_s, n_steps_a=int(cfg_r["train_n_steps_a"]), n_steps_b=int(cfg_r["train_n_steps_b"]),
                brain_substeps=substeps, stride=stride,
            )
        )(z)
        repro_diff = abs(float(tr_repro) - float(cand["loss"]))
        repro_loss_out = float(tr_repro)
    else:
        repro_diff = abs(float(repro_loss) - float(cand["loss"]))
        repro_loss_out = float(repro_loss)

    ang_a, pos_a, head_a, cv_a, hv_a, dv_a = jax.jit(
        lambda v: rollout_h31_worm(v, assets, world_a, dt_s=dt_s, n_steps=n_steps, brain_substeps=substeps, injected_schedule_pA=sched_a, stride=stride, return_diagnostics=True)
    )(vals)

    # dt/2 + h/2 convergence on Trial A
    sched_f = None if sched_a is None else make_command_schedule(assets, drive_mode, avb_pA, rib_pA, n_chunks, sample_dt, varied=False)[0]
    ang_f, pos_f, head_f, cv_f, hv_f, dv_f = jax.jit(
        lambda v: rollout_h31_worm(v, assets, world_a, dt_s=dt_s * 0.5, n_steps=n_steps * 2, brain_substeps=substeps, injected_schedule_pA=sched_f, stride=stride * 2, return_diagnostics=True)
    )(vals)
    dt_diff = float(np.max(np.abs(np.asarray(ang_a) - np.asarray(ang_f))))
    fine_summary = {
        "swim1": _fmt(window_wave_metrics(ang_f, pos_f, head_f, cv_f, hv_f, dv_f, ix(4.5), ix(11.0), sample_dt)),
        "stop": _fmt(window_wave_metrics(ang_f, pos_f, head_f, cv_f, hv_f, dv_f, ix(13.5), ix(16.0), sample_dt)),
        "swim2": _fmt(window_wave_metrics(ang_f, pos_f, head_f, cv_f, hv_f, dv_f, ix(17.5), ix(24.0), sample_dt)),
    }

    # Controls: held voltage, sensory-blocked (zero_chemical), zero_proprio, zero_smd_proprio
    ctrls = {}
    for name, kw in (
        ("held_voltage", {"hold_voltage": True}),
        ("sensory_blocked", {"zero_chemical": True}),
        ("zero_all_proprio", {"zero_proprio": True}),
        ("zero_smd_proprio", {"zero_smd_proprio": True}),
    ):
        a_x, p_x, h_x, cv_x, hv_x, dv_x = jax.jit(
            lambda v, k=kw: rollout_h31_worm(v, assets, world_a, dt_s=dt_s, n_steps=n_steps, brain_substeps=substeps, injected_schedule_pA=sched_a, stride=stride, return_diagnostics=True, **k)
        )(vals)
        ctrls[name] = _fmt(window_wave_metrics(a_x, p_x, h_x, cv_x, hv_x, dv_x, ix(4.5), ix(11.0), sample_dt))

    # Unseen varied cue timing generalization (Start 2-8.5, Stop 8.5-11.5, Rest 11.5-14, Restart 14-24)
    a_v, p_v, h_v, cv_v, hv_v, dv_v = jax.jit(
        lambda v: rollout_h31_worm(v, assets, world_v, dt_s=dt_s, n_steps=n_steps, brain_substeps=substeps, injected_schedule_pA=sched_v, stride=stride, return_diagnostics=True)
    )(vals)
    varied_out = {
        "rest0": _fmt(window_wave_metrics(a_v, p_v, h_v, cv_v, hv_v, dv_v, ix(0.5), ix(2.0), sample_dt)),
        "swim1": _fmt(window_wave_metrics(a_v, p_v, h_v, cv_v, hv_v, dv_v, ix(3.5), ix(8.5), sample_dt)),
        "stop": _fmt(window_wave_metrics(a_v, p_v, h_v, cv_v, hv_v, dv_v, ix(11.5), ix(14.0), sample_dt)),
        "swim2": _fmt(window_wave_metrics(a_v, p_v, h_v, cv_v, hv_v, dv_v, ix(15.5), ix(24.0), sample_dt)),
    }

    # Zero-shot transfer check on SI agar crawling body (same frozen brain & circuit weights!)
    from r_elegans.body.calibration import physical_muscle_body_params

    assets_agar = assets._replace(body_params=physical_muscle_body_params(12, medium="agar"))
    a_ag, p_ag, h_ag, cv_ag, hv_ag, dv_ag = jax.jit(
        lambda v: rollout_h31_worm(v, assets_agar, world_a, dt_s=dt_s, n_steps=n_steps, brain_substeps=substeps, injected_schedule_pA=sched_a, stride=stride, return_diagnostics=True)
    )(vals)
    agar_out = {
        "rest0": _fmt(window_wave_metrics(a_ag, p_ag, h_ag, cv_ag, hv_ag, dv_ag, ix(1.0), ix(3.0), sample_dt)),
        "swim1": _fmt(window_wave_metrics(a_ag, p_ag, h_ag, cv_ag, hv_ag, dv_ag, ix(4.5), ix(11.0), sample_dt)),
        "stop": _fmt(window_wave_metrics(a_ag, p_ag, h_ag, cv_ag, hv_ag, dv_ag, ix(13.5), ix(16.0), sample_dt)),
        "swim2": _fmt(window_wave_metrics(a_ag, p_ag, h_ag, cv_ag, hv_ag, dv_ag, ix(17.5), ix(24.0), sample_dt)),
    }

    return {
        "phase": "B",
        "file": path,
        "control_mode": cmode,
        "init_from": d["init_from"],
        "core_fit": d["core_fit"],
        "generations_done": d["generations_done"],
        "restarts_done": d.get("restarts_done", 0),
        "elapsed_s": d["elapsed_s"],
        "stored_loss": round(float(cand["loss"]), 5),
        "reproduced_loss": round(repro_loss_out, 5),
        "repro_diff": round(repro_diff, 8),
        "nominal_24s_h12": {k: round(float(repro_m[k]), 5) for k in sorted(repro_m)},
        "half_step_convergence": {"dt_angle_max_diff_rad": round(dt_diff, 6), "fine_windows": fine_summary},
        "controls_swim1": ctrls,
        "varied_timing_generalization": varied_out,
        "agar_crawl_transfer_24s": agar_out,
        "top_circuit_params": _top_params(cand["z"], np.asarray(vals), priors),
    }


def validate_phase_p1(path: str, index: int = 0) -> dict:
    d = json.load(open(path))
    cand = d["candidates"][index]
    z = jnp.asarray(cand["z"], dtype=jnp.float64)
    cfg_r = d["config"]
    dt_s = float(cfg_r["dt_s"])
    n_on, n_off = int(cfg_r["n_steps_on"]), int(cfg_r["n_steps_off"])
    substeps, stride = int(cfg_r["brain_substeps"]), int(cfg_r["stride"])
    cmode, dmode = d["control_mode"], d["drive_mode"]
    avb_pA, rib_pA = float(d["avb_pA"]), float(d["rib_pA"])

    d_core = json.load(open(d["core_fit"]))
    sample = sample_from_fit(d_core, int(d.get("core_index", 0)))
    base_net, _ = build_h31_network_from_core_sample(sample, H31NetworkConfig())
    assets = build_worm_static_assets(base_net)
    priors = circuit_priors()
    vals = decode_circuit_z(z, priors)
    sample_dt = dt_s * stride
    ix = lambda s: int(round(s / sample_dt))

    if cmode == "sensory":
        w_on, w_off = make_paired_sensory_worlds()
        s_on = s_off = None
    else:
        w_on = w_off = make_neutral_world()
        s_on, s_off = make_paired_command_schedules(assets, dmode, avb_pA, rib_pA, n_on // stride, n_off // stride, sample_dt)

    repro_loss, repro_m = jax.jit(
        lambda zv: score_paired_onoff_jax(
            zv, assets, priors, w_on, w_off, s_on, s_off,
            dt_s=dt_s, n_steps_on=n_on, n_steps_off=n_off, brain_substeps=substeps, stride=stride,
        )
    )(z)
    repro_diff = abs(float(repro_loss) - float(cand["loss"]))

    ang_on, pos_on, head_on, cv_on, hv_on, dv_on = jax.jit(
        lambda v: rollout_h31_worm(v, assets, w_on, dt_s=dt_s, n_steps=n_on, brain_substeps=substeps, injected_schedule_pA=s_on, stride=stride, return_diagnostics=True)
    )(vals)

    # 20 s ON persistence (score 10-20 s)
    n20 = int(round(20.0 / dt_s))
    s_20 = None if s_on is None else make_paired_command_schedules(assets, dmode, avb_pA, rib_pA, n20 // stride, 1, sample_dt)[0]
    a20, p20, h20, cv20, hv20, dv20 = jax.jit(
        lambda v: rollout_h31_worm(v, assets, w_on, dt_s=dt_s, n_steps=n20, brain_substeps=substeps, injected_schedule_pA=s_20, stride=stride, return_diagnostics=True)
    )(vals)
    m_10_20 = window_wave_metrics(a20, p20, h20, cv20, hv20, dv20, ix(10.0), a20.shape[0], sample_dt)

    # dt/2 + h/2 convergence on ON trial
    a_f, p_f, h_f, cv_f, hv_f, dv_f = jax.jit(
        lambda v: rollout_h31_worm(v, assets, w_on, dt_s=dt_s * 0.5, n_steps=n_on * 2, brain_substeps=substeps, injected_schedule_pA=s_on, stride=stride * 2, return_diagnostics=True)
    )(vals)
    dt_diff = float(np.max(np.abs(np.asarray(ang_on) - np.asarray(a_f))))
    m_fine = window_wave_metrics(a_f, p_f, h_f, cv_f, hv_f, dv_f, ix(6.25), a_f.shape[0], sample_dt)

    # Controls & ablations on ON trial (6.25-10 s)
    ctrls = {}
    for name, kw in (
        ("held_voltage", {"hold_voltage": True}),
        ("sensory_blocked", {"zero_chemical": True}),
        ("zero_all_proprio", {"zero_proprio": True}),
        ("zero_smd_proprio", {"zero_smd_proprio": True}),
        ("zero_b_proprio", {"zero_b_proprio": True}),
    ):
        ax, px, hx, cvx, hvx, dvx = jax.jit(
            lambda v, k=kw: rollout_h31_worm(v, assets, w_on, dt_s=dt_s, n_steps=n_on, brain_substeps=substeps, injected_schedule_pA=s_on, stride=stride, return_diagnostics=True, **k)
        )(vals)
        ctrls[name] = _fmt(window_wave_metrics(ax, px, hx, cvx, hvx, dvx, ix(6.25), ax.shape[0], sample_dt))

    return {
        "phase": "P1",
        "file": path,
        "control_mode": cmode,
        "drive_mode": dmode,
        "core_fit": d["core_fit"],
        "generations_done": d["generations_done"],
        "restarts_done": d.get("restarts_done", 0),
        "elapsed_s": d["elapsed_s"],
        "stored_loss": round(float(cand["loss"]), 5),
        "reproduced_loss": round(repro_loss_out, 5),
        "repro_diff": round(repro_diff, 8),
        "nominal_24s_h12": {k: round(float(repro_m[k]), 5) for k in sorted(repro_m)},
        "sustained_ON_10_to_20s": _fmt(m_10_20),
        "half_step_convergence": {"dt_angle_max_diff_rad": round(dt_diff, 6), "fine_6p25_to_10s": _fmt(m_fine)},
        "controls_and_ablations_ON": ctrls,
        "top_circuit_params": _top_params(cand["z"], np.asarray(vals), priors),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", choices=("A", "P1", "B"), required=True)
    ap.add_argument("files", nargs="+")
    ap.add_argument("--index", type=int, default=0)
    a = ap.parse_args()
    fn = validate_phase_a if a.phase == "A" else validate_phase_p1 if a.phase == "P1" else validate_phase_b
    out = [fn(p, a.index) for p in a.files]
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
