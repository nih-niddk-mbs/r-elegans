"""Untruncated post-run validator for Stage 1 H3.1 evoked liquid swimming checkpoints.

For each saved h31_swim_stage1_seed*.json checkpoint, verifies:
1. Exact reproduction of nominal 10 s AVB 10 pA rollout & loss (repro_diff).
2. 20 s sustained-gait persistence test (t = 10-20 s, beyond the 10 s training horizon).
3. Unstimulated 0 pA baseline control (checks whether AVB command actually turns on / boosts swimming).
4. AVB dose-response (5 pA, 15 pA, 20 pA).
5. Half-step numerical convergence (dt/2 = 0.002 s, brain h/2 = 0.1 ms midpoint).
6. Held-voltage control (brain frozen at initial state -> must stay motionless).
7. Proprioception ablation (zero_proprio = True -> quantifies stretch-receptor contribution).
8. Sensory responsiveness diagnostic (diacetyl 5 uM at 0 pA AVB -> baseline before Stage 2).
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
from r_elegans.body.embodied_sensory import ChemicalBathSchedule
from r_elegans.body.h31_worm import (
    build_worm_static_assets,
    circuit_priors,
    decode_circuit_z,
    rollout_h31_worm,
)
from r_elegans.brain.conductance_network_h31 import H31NetworkConfig, build_h31_network_from_core_sample
from train_h31_swim_stage1 import make_avb_current, make_neutral_world, score_stage1_jax, window_swim_metrics


def _fmt_win(m: dict) -> dict[str, float]:
    return {
        k: round(float(m[k]), 4)
        for k in ("tail_rng", "mid_rng", "head_rng", "min_reg_rng", "late_min_rng", "max_rng", "fwd_bl_s", "dom_freq", "band_frac", "cord_ac_mV", "dv_ac")
    }


def validate_checkpoint(path: str, index: int = 0) -> dict:
    d = json.load(open(path))
    cand = d["candidates"][index]
    z = jnp.asarray(cand["z"], dtype=jnp.float64)
    cfg_run = d["config"]
    dt_s = float(cfg_run["dt_s"])
    n_steps = int(cfg_run["n_steps"])
    substeps = int(cfg_run["brain_substeps"])
    stride = int(cfg_run["stride"])
    avb_pA = float(d.get("avb_pA", 10.0))

    d_core = json.load(open(d["core_fit"]))
    sample = sample_from_fit(d_core, int(d.get("core_index", 0)))
    base_net, _ = build_h31_network_from_core_sample(sample, H31NetworkConfig())
    assets = build_worm_static_assets(base_net)
    priors = circuit_priors()
    vals = decode_circuit_z(z, priors)
    world_neutral = make_neutral_world()
    avb_nom = make_avb_current(assets, avb_pA)
    sample_dt = dt_s * stride

    # 1. Exact reproduction
    repro_loss, repro_m = jax.jit(
        lambda zv: score_stage1_jax(
            zv, assets, priors, world_neutral, avb_nom,
            dt_s=dt_s, n_steps=n_steps, brain_substeps=substeps, stride=stride,
        )
    )(z)
    repro_loss_f = float(repro_loss)
    repro_diff = abs(repro_loss_f - float(cand["loss"]))

    ang_nom, pos_nom, head_nom, cv_nom, dv_nom = jax.jit(
        lambda v: rollout_h31_worm(
            v, assets, world_neutral, dt_s=dt_s, n_steps=n_steps, brain_substeps=substeps,
            injected_current_pA=avb_nom, stride=stride, return_diagnostics=True,
        )
    )(vals)

    # 2. 20 s sustained persistence (double horizon)
    ang_20, pos_20, head_20, cv_20, dv_20 = jax.jit(
        lambda v: rollout_h31_worm(
            v, assets, world_neutral, dt_s=dt_s, n_steps=2 * n_steps, brain_substeps=substeps,
            injected_current_pA=avb_nom, stride=stride, return_diagnostics=True,
        )
    )(vals)
    i10 = int(round(10.0 / sample_dt))
    m_late20 = window_swim_metrics(ang_20, pos_20, head_20, cv_20, dv_20, i10, ang_20.shape[0], sample_dt)

    # 3 & 4. Unstimulated 0 pA + AVB dose-response (5, 15, 20 pA)
    i2 = int(round(2.0 / sample_dt))
    dose_out = {}
    for amp in (0.0, 5.0, 15.0, 20.0):
        cur = make_avb_current(assets, amp)
        ang_d, pos_d, head_d, cv_d, dv_d = jax.jit(
            lambda v, c: rollout_h31_worm(
                v, assets, world_neutral, dt_s=dt_s, n_steps=n_steps, brain_substeps=substeps,
                injected_current_pA=c, stride=stride, return_diagnostics=True,
            )
        )(vals, cur)
        dose_out[f"AVB_{amp:.0f}pA"] = _fmt_win(
            window_swim_metrics(ang_d, pos_d, head_d, cv_d, dv_d, i2, ang_d.shape[0], sample_dt)
        )

    # 5. Half-step numerical convergence (dt/2 = 0.002 s, substeps = 20 -> h/2 = 0.1 ms)
    ang_f, pos_f, head_f, cv_f, dv_f = jax.jit(
        lambda v: rollout_h31_worm(
            v, assets, world_neutral, dt_s=dt_s * 0.5, n_steps=n_steps * 2, brain_substeps=substeps,
            injected_current_pA=avb_nom, stride=stride * 2, return_diagnostics=True,
        )
    )(vals)
    dt_angle_diff = float(np.max(np.abs(np.asarray(ang_nom) - np.asarray(ang_f))))
    m_fine = window_swim_metrics(ang_f, pos_f, head_f, cv_f, dv_f, i2, ang_f.shape[0], sample_dt)

    # 6. Held-voltage control
    ang_h, pos_h, head_h, cv_h, dv_h = jax.jit(
        lambda v: rollout_h31_worm(
            v, assets, world_neutral, dt_s=dt_s, n_steps=n_steps, brain_substeps=substeps,
            injected_current_pA=avb_nom, hold_voltage=True, stride=stride, return_diagnostics=True,
        )
    )(vals)
    m_held = window_swim_metrics(ang_h, pos_h, head_h, cv_h, dv_h, i2, ang_h.shape[0], sample_dt)

    # 7. Proprioception ablation (zero_proprio=True)
    ang_np, pos_np, head_np, cv_np, dv_np = jax.jit(
        lambda v: rollout_h31_worm(
            v, assets, world_neutral, dt_s=dt_s, n_steps=n_steps, brain_substeps=substeps,
            injected_current_pA=avb_nom, zero_proprio=True, stride=stride, return_diagnostics=True,
        )
    )(vals)
    m_noprop = window_swim_metrics(ang_np, pos_np, head_np, cv_np, dv_np, i2, ang_np.shape[0], sample_dt)

    # 8. Chemosensory baseline diagnostic (diacetyl 5 uM at t=2 s, 0 pA AVB)
    world_dia = ChemicalBathSchedule(
        times_s=jnp.array([0.0, 2.0, 10.0], dtype=jnp.float64),
        concentration_um=jnp.array([[0.0, 0.0, 50000.0], [5.0, 0.0, 50000.0], [5.0, 0.0, 50000.0]], dtype=jnp.float64),
    )
    ang_dia, pos_dia, head_dia, cv_dia, dv_dia = jax.jit(
        lambda v: rollout_h31_worm(
            v, assets, world_dia, dt_s=dt_s, n_steps=n_steps, brain_substeps=substeps,
            stride=stride, return_diagnostics=True,
        )
    )(vals)
    m_dia = window_swim_metrics(ang_dia, pos_dia, head_dia, cv_dia, dv_dia, i2, ang_dia.shape[0], sample_dt)

    z_np = np.asarray(cand["z"], dtype=np.float64)
    vals_np = np.asarray(vals, dtype=np.float64)
    top_idx = np.argsort(-np.abs(z_np))[:12]
    top_params = {priors[i].name: {"z": round(float(z_np[i]), 2), "val": round(float(vals_np[i]), 4)} for i in top_idx}

    return {
        "file": path,
        "core_fit": d["core_fit"],
        "generations_done": d["generations_done"],
        "restarts_done": d.get("restarts_done", 0),
        "elapsed_s": d["elapsed_s"],
        "stored_loss": round(float(cand["loss"]), 5),
        "reproduced_loss": round(repro_loss_f, 5),
        "repro_diff": round(repro_diff, 8),
        "nominal_AVB_10pA": {k: round(float(repro_m[k]), 5) for k in sorted(repro_m)},
        "sustained_10_to_20s": _fmt_win(m_late20),
        "dose_response": dose_out,
        "half_step_convergence": {
            "dt_angle_max_diff_rad": round(dt_angle_diff, 6),
            "fine_window": _fmt_win(m_fine),
        },
        "held_voltage_control": {
            "max_rng_rad": round(float(m_held["max_rng"]), 5),
            "fwd_bl_s": round(float(m_held["fwd_bl_s"]), 5),
        },
        "proprioception_ablation": _fmt_win(m_noprop),
        "diacetyl_5uM_0pA_diag": _fmt_win(m_dia),
        "top_circuit_params": top_params,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("files", nargs="+")
    ap.add_argument("--index", type=int, default=0)
    a = ap.parse_args()
    out = [validate_checkpoint(p, a.index) for p in a.files]
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
