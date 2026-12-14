"""Read-only post-run validation suite for trained H3.1 closed-loop worm checkpoints (scripts/train_h31_worm.py).

Runs untruncated validation on the selected best candidate(s):
1. Exact reproduction of Trial A (Start -> Sustain -> Stop -> Restart) and Trial B (No-Cue).
2. Timestep-halving numerical convergence check (dt_s vs dt_s/2 with matched neural substeps -> half body dt & half neural h).
3. Held-voltage negative control (hold_voltage=True: verifies 0 sustained propulsion).
4. Sensory-blocked control (zero_chemical=True under Trial A cues: verifies cues act strictly via physical chemosensory neurons).
5. Proprioception ablation (zero_proprio=True: measures dependence of swimming wave on stretch feedback).
6. Unseen varied cue-timing generalization (Start 2-7 s, Stop 7-10 s, Rest 10-13 s, Restart 13-20 s).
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
from train_h31_worm import _window_metrics, make_trial_worlds, score_candidate_jax
from r_elegans.body.embodied_sensory import ChemicalBathSchedule
from r_elegans.body.h31_worm import build_worm_static_assets, circuit_priors, decode_circuit_z, rollout_h31_worm
from r_elegans.brain.conductance_network_h31 import H31NetworkConfig, build_h31_network_from_core_sample


def validate_file(path: str, index: int = 0) -> dict:
    doc = json.load(open(path))
    core_doc = json.load(open(doc["core_fit"]))
    core_sample = sample_from_fit(core_doc, int(doc.get("core_index", 0)))
    base_net, net_meta = build_h31_network_from_core_sample(core_sample, H31NetworkConfig())
    assets = build_worm_static_assets(base_net)
    priors = circuit_priors()
    world_a, world_b = make_trial_worlds()

    dt_s = float(doc["dt_s"])
    substeps = int(doc["brain_substeps"])
    n_steps = int(round(20.0 / dt_s))
    stride = 5
    sample_dt = dt_s * stride

    cand = doc["candidates"][index]
    z = jnp.asarray(cand["z"], dtype=jnp.float64)
    vals = decode_circuit_z(z, priors)

    # 1. Exact reproduction
    loss_repro, m_repro = jax.jit(
        lambda zz: score_candidate_jax(zz, assets, priors, world_a, world_b, dt_s=dt_s, n_steps=n_steps, brain_substeps=substeps, stride=stride)
    )(z)
    m_repro_py = {k: round(float(v), 5) for k, v in m_repro.items()}
    repro_diff = abs(float(loss_repro) - float(cand["loss"]))

    # 2. Timestep-halving convergence (dt/2 and h/2 over Trial A)
    ang_c, pos_c, head_c = jax.jit(
        lambda v: rollout_h31_worm(v, assets, world_a, dt_s=dt_s, n_steps=n_steps, brain_substeps=substeps, stride=stride)
    )(vals)
    ang_f, pos_f, head_f = jax.jit(
        lambda v: rollout_h31_worm(v, assets, world_a, dt_s=dt_s / 2.0, n_steps=n_steps * 2, brain_substeps=substeps, stride=stride * 2)
    )(vals)
    dt_angle_max_diff = float(np.max(np.abs(np.asarray(ang_c) - np.asarray(ang_f))))
    idx = lambda s: int(round(s / sample_dt))
    m_fine_s1 = _window_metrics(ang_f, pos_f, head_f, idx(4.5), idx(10.0), sample_dt)
    m_fine_stop = _window_metrics(ang_f, pos_f, head_f, idx(12.0), idx(14.0), sample_dt)
    m_fine_s2 = _window_metrics(ang_f, pos_f, head_f, idx(15.5), idx(20.0), sample_dt)

    # 3. Held-voltage negative control
    ang_hv, pos_hv, head_hv = jax.jit(
        lambda v: rollout_h31_worm(v, assets, world_a, dt_s=dt_s, n_steps=n_steps, brain_substeps=substeps, stride=stride, hold_voltage=True)
    )(vals)
    m_hv = _window_metrics(ang_hv, pos_hv, head_hv, idx(4.5), idx(10.0), sample_dt)

    # 4. Sensory-blocked control (zero chemical gain under Trial A cues)
    ang_sb, pos_sb, head_sb = jax.jit(
        lambda v: rollout_h31_worm(v, assets, world_a, dt_s=dt_s, n_steps=n_steps, brain_substeps=substeps, stride=stride, zero_chemical=True)
    )(vals)
    m_sb = _window_metrics(ang_sb, pos_sb, head_sb, idx(3.0), idx(20.0), sample_dt)

    # 5. Proprioception ablation (zero b_bend/dva/smdd under Trial A cues)
    ang_pr, pos_pr, head_pr = jax.jit(
        lambda v: rollout_h31_worm(v, assets, world_a, dt_s=dt_s, n_steps=n_steps, brain_substeps=substeps, stride=stride, zero_proprio=True)
    )(vals)
    m_pr = _window_metrics(ang_pr, pos_pr, head_pr, idx(4.5), idx(10.0), sample_dt)

    # 6. Varied cue-timing generalization (unseen schedule: Start 2-7 s, Stop 7-10 s, Rest 10-13 s, Restart 13-20 s)
    world_var = ChemicalBathSchedule(
        times_s=jnp.array([0.0, 2.0, 7.0, 10.0, 13.0], dtype=jnp.float64),
        concentration_um=jnp.array(
            [
                [0.0, 0.0, 50000.0],
                [5.0, 0.0, 50000.0],
                [0.0, 0.0, 100000.0],
                [0.0, 0.0, 50000.0],
                [5.0, 0.0, 50000.0],
            ],
            dtype=jnp.float64,
        ),
    )
    ang_v, pos_v, head_v = jax.jit(
        lambda v: rollout_h31_worm(v, assets, world_var, dt_s=dt_s, n_steps=n_steps, brain_substeps=substeps, stride=stride)
    )(vals)
    mv_s1 = _window_metrics(ang_v, pos_v, head_v, idx(3.5), idx(7.0), sample_dt)
    mv_stop = _window_metrics(ang_v, pos_v, head_v, idx(10.0), idx(13.0), sample_dt)
    mv_s2 = _window_metrics(ang_v, pos_v, head_v, idx(14.5), idx(20.0), sample_dt)

    # Parameter movement summary
    z_np = np.asarray(cand["z"], dtype=float)
    top_idx = np.argsort(-np.abs(z_np))[:10]
    top_params = {doc["names"][i]: {"z": round(float(z_np[i]), 2), "val": round(float(np.asarray(vals)[i]), 4)} for i in top_idx}

    return {
        "file": path,
        "core_fit": doc["core_fit"],
        "generations_done": doc["generations_done"],
        "restarts_done": doc.get("restarts_done", 0),
        "elapsed_s": doc.get("elapsed_s"),
        "stored_loss": round(float(cand["loss"]), 5),
        "reproduced_loss": round(float(loss_repro), 5),
        "repro_diff": round(repro_diff, 6),
        "nominal": m_repro_py,
        "half_step_convergence": {
            "dt_angle_max_diff_rad": round(dt_angle_max_diff, 6),
            "fine_swim1_min_rng": round(float(m_fine_s1["min_reg_rng"]), 4),
            "fine_swim1_fwd": round(float(m_fine_s1["fwd_bl_s"]), 4),
            "fine_stop_rng": round(float(m_fine_stop["max_rng"]), 4),
            "fine_swim2_min_rng": round(float(m_fine_s2["min_reg_rng"]), 4),
            "fine_swim2_fwd": round(float(m_fine_s2["fwd_bl_s"]), 4),
        },
        "held_voltage_control": {
            "max_rng_rad": round(float(m_hv["max_rng"]), 5),
            "fwd_bl_s": round(float(m_hv["fwd_bl_s"]), 5),
        },
        "sensory_blocked_control": {
            "max_rng_rad": round(float(m_sb["max_rng"]), 5),
            "fwd_bl_s": round(float(m_sb["fwd_bl_s"]), 5),
        },
        "proprioception_ablation": {
            "swim1_min_rng": round(float(m_pr["min_reg_rng"]), 4),
            "swim1_fwd": round(float(m_pr["fwd_bl_s"]), 4),
            "swim1_freq": round(float(m_pr["dom_freq"]), 3),
        },
        "varied_timing_generalization": {
            "swim1_min_rng": round(float(mv_s1["min_reg_rng"]), 4),
            "swim1_fwd": round(float(mv_s1["fwd_bl_s"]), 4),
            "stop_rng": round(float(mv_stop["max_rng"]), 4),
            "swim2_min_rng": round(float(mv_s2["min_reg_rng"]), 4),
            "swim2_fwd": round(float(mv_s2["fwd_bl_s"]), 4),
        },
        "top_circuit_params": top_params,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("files", nargs="+")
    ap.add_argument("--index", type=int, default=0)
    a = ap.parse_args()
    out = [validate_file(p, a.index) for p in a.files]
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
