"""Phase 1 GPU-batched CMA-ES trainer: paired ON/OFF controllable 1:1-locked forward liquid swimming.

Fixes BOTH gaps diagnosed from h31-camp8h:
  1. 1:1 head-mid-tail frequency locking + upper cycle cap (<= 2.4 Hz) + muscle_slope >= 0.10:
     prevents A1's 6.4 Hz chaotic buzz (repro_diff > 0) AND A2's 5.3 Hz head / 1.44 Hz tail mismatch.
  2. Paired ON (10 s) + OFF (6 s) controllability from generation 0 (16 s total -> ~3x faster than 48 s):
     prevents Phase 1 from drifting into an autonomous 0 pA oscillator with disconnected sensory layers.

Supports two parallel modes across the two A100 80GB GPUs:
  - ``sensory`` (pure chemosensory, 0 pA injected, bias_pA = 0):
      Trial ON (10 s): 0-1 s baseline -> 1-10 s diacetyl 5 uM ON (scored 2.5-6.25 s and 6.25-10.0 s).
      Trial OFF (6 s): 0-6 s no-cue negative control (scored 1.5-6.0 s -> must stay quiet).
  - ``command`` (AVB 10 pA + RIB 5 pA vs 0 pA, bias_pA = 0):
      Trial ON (10 s): 0-1 s 0 pA -> 1-10 s AVB 10 pA + RIB 5 pA ON (scored 2.5-6.25 s and 6.25-10.0 s).
      Trial OFF (6 s): 0-6 s 0 pA negative control (scored 1.5-6.0 s -> must stay quiet).
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time

import jax
import jax.numpy as jnp
import numpy as np

jax.config.update("jax_enable_x64", True)

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ablate_core_h31 import sample_from_fit
from r_elegans.body.embodied_sensory import ChemicalBathSchedule
from r_elegans.body.h31_worm import (
    WormStaticAssets,
    build_worm_static_assets,
    circuit_priors,
    decode_circuit_z,
    rollout_h31_worm,
)
from r_elegans.brain.conductance_network_h31 import H31NetworkConfig, build_h31_network_from_core_sample
from train_h31_swim_stage1b import make_drive_current, make_neutral_world, save_atomic, window_wave_metrics


def make_paired_sensory_worlds() -> tuple[ChemicalBathSchedule, ChemicalBathSchedule]:
    world_on = ChemicalBathSchedule(
        times_s=jnp.array([0.0, 1.0, 10.0], dtype=jnp.float64),
        concentration_um=jnp.array(
            [
                [0.0, 0.0, 50000.0],
                [5.0, 0.0, 50000.0],
                [5.0, 0.0, 50000.0],
            ],
            dtype=jnp.float64,
        ),
    )
    world_off = ChemicalBathSchedule(
        times_s=jnp.array([0.0, 10.0], dtype=jnp.float64),
        concentration_um=jnp.array([[0.0, 0.0, 50000.0], [0.0, 0.0, 50000.0]], dtype=jnp.float64),
    )
    return world_on, world_off


def make_paired_command_schedules(
    assets: WormStaticAssets,
    drive_mode: str,
    avb_pA: float,
    rib_pA: float,
    n_chunks_on: int,
    n_chunks_off: int,
    sample_dt: float,
) -> tuple[jnp.ndarray, jnp.ndarray]:
    t_on = np.arange(n_chunks_on, dtype=np.float64) * sample_dt
    on_mask = (t_on >= 1.0).astype(np.float64)
    base_vec = np.asarray(make_drive_current(assets, drive_mode, avb_pA, rib_pA))
    sched_on = jnp.asarray(on_mask[:, None] * base_vec[None, :], dtype=jnp.float64)
    sched_off = jnp.zeros((n_chunks_off, 302), dtype=jnp.float64)
    return sched_on, sched_off


def locked_window_swim_loss(m: dict[str, jnp.ndarray], duration_s: float, target_fwd: float = 0.25) -> jnp.ndarray:
    """1:1 head-mid-tail frequency-locked 1.2-2.2 Hz forward traveling-wave loss on a window of length duration_s."""

    target_cyc = 1.6 * duration_s
    max_cyc = 2.4 * duration_s
    cyc_scale = 0.45 * duration_s

    neural_wake = (jnp.maximum(0.0, 4.0 - m["cord_ac_mV"]) / 2.0) ** 2 + 0.5 * (jnp.maximum(0.0, 4.0 - m["head_ac_mV"]) / 2.0) ** 2
    muscle_wake = (jnp.maximum(0.0, 0.15 - m["dv_ac"]) / 0.075) ** 2
    amp_short = (
        (jnp.maximum(0.0, 0.15 - m["tail_rng"]) / 0.05) ** 2
        + (jnp.maximum(0.0, 0.18 - m["mid_rng"]) / 0.06) ** 2
        + (jnp.maximum(0.0, 0.18 - m["head_rng"]) / 0.06) ** 2
    )
    amp_over = (jnp.maximum(0.0, m["max_rng"] - 0.78) / 0.10) ** 2

    # Cycle count lower & upper bounds (eliminates both single curls AND >2.5 Hz chaotic buzz!)
    cyc_low = (
        (jnp.maximum(0.0, target_cyc - m["head_cyc"]) / cyc_scale) ** 2
        + (jnp.maximum(0.0, target_cyc - m["mid_cyc"]) / cyc_scale) ** 2
        + (jnp.maximum(0.0, target_cyc - m["tail_cyc"]) / cyc_scale) ** 2
    )
    cyc_high = (
        (jnp.maximum(0.0, m["head_cyc"] - max_cyc) / cyc_scale) ** 2
        + (jnp.maximum(0.0, m["mid_cyc"] - max_cyc) / cyc_scale) ** 2
        + (jnp.maximum(0.0, m["tail_cyc"] - max_cyc) / cyc_scale) ** 2
    )
    # 1:1 regional frequency lock (eliminates A2's 5.3 Hz head / 1.44 Hz tail subharmonic mismatch!)
    lock_scale = 0.35 * duration_s
    freq_lock = (
        ((m["head_cyc"] - m["mid_cyc"]) / lock_scale) ** 2
        + ((m["mid_cyc"] - m["tail_cyc"]) / lock_scale) ** 2
    )

    wave_pen = (jnp.maximum(0.0, 0.35 - m["wave_fwd"]) / 0.25) ** 2
    spd_short = (jnp.maximum(0.0, target_fwd - m["fwd_bl_s"]) / 0.08) ** 2
    back_pen = (jnp.maximum(0.0, -m["fwd_bl_s"]) / 0.04) ** 2

    amp_gate = jnp.tanh(m["min_reg_rng"] / 0.04) * jnp.tanh(m["min_cyc"] / (0.4 * duration_s))
    eff_band = m["band_frac"] * amp_gate
    freq_pen = amp_gate * ((m["dom_freq"] - 1.6) / 0.45) ** 2 + ((1.0 - eff_band) / 0.30) ** 2

    return (
        0.35 * neural_wake
        + 0.50 * muscle_wake
        + 0.80 * amp_short
        + amp_over
        + 1.3 * cyc_low
        + 2.0 * cyc_high
        + 1.5 * freq_lock
        + 1.0 * wave_pen
        + 3.5 * spd_short
        + 3.5 * back_pen
        + 1.0 * freq_pen
    )


def score_paired_onoff_jax(
    z: jnp.ndarray,
    assets: WormStaticAssets,
    priors,
    world_on: ChemicalBathSchedule,
    world_off: ChemicalBathSchedule,
    sched_on: jnp.ndarray | None,
    sched_off: jnp.ndarray | None,
    *,
    dt_s: float = 0.004,
    n_steps_on: int = 2500,
    n_steps_off: int = 1500,
    brain_substeps: int = 20,
    stride: int = 5,
):
    """Score one z [63] on fast paired 10 s ON + 6 s OFF controllable 1:1 forward swimming."""

    vals = decode_circuit_z(z, priors)
    ang_on, pos_on, head_on, cv_on, hv_on, dv_on = rollout_h31_worm(
        vals, assets, world_on, dt_s=dt_s, n_steps=n_steps_on, brain_substeps=brain_substeps,
        injected_schedule_pA=sched_on, stride=stride, return_diagnostics=True,
    )
    ang_off, pos_off, head_off, cv_off, hv_off, dv_off = rollout_h31_worm(
        vals, assets, world_off, dt_s=dt_s, n_steps=n_steps_off, brain_substeps=brain_substeps,
        injected_schedule_pA=sched_off, stride=stride, return_diagnostics=True,
    )
    sample_dt = dt_s * stride
    ix = lambda s: int(round(s / sample_dt))
    m_e = window_wave_metrics(ang_on, pos_on, head_on, cv_on, hv_on, dv_on, ix(2.5), ix(6.25), sample_dt)
    m_l = window_wave_metrics(ang_on, pos_on, head_on, cv_on, hv_on, dv_on, ix(6.25), ang_on.shape[0], sample_dt)
    m_off = window_wave_metrics(ang_off, pos_off, head_off, cv_off, hv_off, dv_off, ix(1.5), ang_off.shape[0], sample_dt)

    swim_loss = 0.45 * locked_window_swim_loss(m_e, 3.75, target_fwd=0.25) + 0.55 * locked_window_swim_loss(m_l, 3.75, target_fwd=0.25)

    # Smoothly bounded OFF quiet penalty (<= 30 total so dead worm ~145 >> autonomous ~35 >> controllable ~0-5!)
    r_ex = jnp.maximum(0.0, m_off["max_rng"] - 0.008) / 0.025
    v_ex = jnp.maximum(0.0, jnp.abs(m_off["fwd_bl_s"]) - 0.008) / 0.025
    off_quiet_loss = 18.0 * jnp.tanh((r_ex * r_ex) / 18.0) + 12.0 * jnp.tanh((v_ex * v_ex) / 12.0)

    # Direct ON > OFF contrast shaping so controllable modulation is immediately rewarded
    contrast_rng = (jnp.maximum(0.0, 0.14 - (m_l["min_reg_rng"] - m_off["max_rng"])) / 0.06) ** 2
    prior_pen = 0.01 * 0.5 * jnp.sum(z * z)
    total = swim_loss + off_quiet_loss + 0.5 * contrast_rng + prior_pen

    finite_ok = jnp.isfinite(total) & jnp.all(jnp.isfinite(ang_on)) & jnp.all(jnp.isfinite(ang_off))
    total = jnp.where(finite_ok, total, 1e5)

    def _on_ok(m):
        lock_err = jnp.maximum(jnp.abs(m["head_cyc"] - m["mid_cyc"]), jnp.abs(m["mid_cyc"] - m["tail_cyc"]))
        return (
            (m["min_reg_rng"] >= 0.08)
            & (m["min_cyc"] >= 3.0)
            & (m["head_cyc"] <= 10.0)
            & (m["tail_cyc"] <= 10.0)
            & (lock_err <= 2.0)
            & (m["max_rng"] <= 0.85)
            & (m["dom_freq"] >= 0.8)
            & (m["dom_freq"] <= 2.5)
            & (m["band_frac"] >= 0.45)
            & (m["fwd_bl_s"] >= 0.10)
        )

    passed = finite_ok & _on_ok(m_e) & _on_ok(m_l) & (m_off["max_rng"] < 0.02) & (jnp.abs(m_off["fwd_bl_s"]) < 0.01)
    out = {
        "loss": total,
        "passed": passed.astype(jnp.float64),
        "swim_loss": swim_loss,
        "off_quiet_loss": off_quiet_loss,
        "off_rng": m_off["max_rng"],
        "off_fwd": m_off["fwd_bl_s"],
        "early_fwd": m_e["fwd_bl_s"],
        "late_min_rng": m_l["min_reg_rng"],
        "late_head_cyc": m_l["head_cyc"],
        "late_mid_cyc": m_l["mid_cyc"],
        "late_tail_cyc": m_l["tail_cyc"],
        "late_wave": m_l["wave_fwd"],
        "late_fwd": m_l["fwd_bl_s"],
        "late_freq": m_l["dom_freq"],
        "late_band": m_l["band_frac"],
        "late_cord_ac": m_l["cord_ac_mV"],
        "late_head_ac": m_l["head_ac_mV"],
        "prior_pen": prior_pen,
    }
    return total, out


def main() -> None:
    import cma

    ap = argparse.ArgumentParser()
    ap.add_argument("--core-fit", required=True)
    ap.add_argument("--core-index", type=int, default=0)
    ap.add_argument("--control-mode", choices=("sensory", "command"), required=True)
    ap.add_argument("--drive-mode", choices=("avb_rib", "avb_only"), default="avb_rib")
    ap.add_argument("--avb-pA", type=float, default=10.0)
    ap.add_argument("--rib-pA", type=float, default=5.0)
    ap.add_argument("--popsize", type=int, default=128)
    ap.add_argument("--gens", type=int, default=20000)
    ap.add_argument("--train-seconds", type=float, default=10800.0)
    ap.add_argument("--sigma0", type=float, default=0.8)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--dt-s", type=float, default=0.004)
    ap.add_argument("--n-steps-on", type=int, default=2500)
    ap.add_argument("--n-steps-off", type=int, default=1500)
    ap.add_argument("--brain-substeps", type=int, default=20)
    ap.add_argument("--stride", type=int, default=5)
    ap.add_argument("--keep", type=int, default=50)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    os.makedirs(a.out, exist_ok=True)
    d_core = json.load(open(a.core_fit))
    assert d_core["cls"] == "CORE" and d_core["candidates"][a.core_index]["response"]["all_classes_ok"] == 1
    sample = sample_from_fit(d_core, a.core_index)
    base_net, bridge_meta = build_h31_network_from_core_sample(sample, H31NetworkConfig())
    assets = build_worm_static_assets(base_net)
    priors = circuit_priors()

    sample_dt = a.dt_s * a.stride
    if a.control_mode == "sensory":
        world_on, world_off = make_paired_sensory_worlds()
        sched_on, sched_off = None, None
    else:
        world_on = world_off = make_neutral_world()
        sched_on, sched_off = make_paired_command_schedules(
            assets, a.drive_mode, a.avb_pA, a.rib_pA, a.n_steps_on // a.stride, a.n_steps_off // a.stride, sample_dt,
        )

    print(
        f"Phase 1 paired ON/OFF 1:1 swim trainer | mode={a.control_mode} | device={jax.devices()[0]} | "
        f"CORE={a.core_fit} | {len(priors)} free circuit params (0 fixed) | popsize={a.popsize} "
        f"steps={a.n_steps_on}+{a.n_steps_off} train_s={a.train_seconds:.0f}",
        flush=True,
    )

    @jax.jit
    def eval_batch(z_batch: jnp.ndarray):
        return jax.vmap(
            lambda z: score_paired_onoff_jax(
                z, assets, priors, world_on, world_off, sched_on, sched_off,
                dt_s=a.dt_s, n_steps_on=a.n_steps_on, n_steps_off=a.n_steps_off,
                brain_substeps=a.brain_substeps, stride=a.stride,
            )
        )(z_batch)

    t0 = time.time()
    l0_b, m0_b = eval_batch(jnp.zeros((a.popsize, len(priors)), dtype=jnp.float64))
    jax.block_until_ready(l0_b)
    m0 = {k: round(float(np.asarray(m0_b[k])[0]), 4) for k in ("loss", "passed", "off_rng", "late_min_rng", "late_head_cyc", "late_tail_cyc", "late_fwd", "late_band")}
    print(f"JIT compiled in {time.time() - t0:.1f}s | z=0 baseline: {m0}", flush=True)

    rng = np.random.default_rng(a.seed)
    restarts = 0
    best_pool: list[tuple[float, list[float], dict[str, float]]] = []
    out_path = os.path.join(a.out, f"phase1_{a.control_mode}_seed{a.seed}.json")

    def _new_es(center, sigma, s_idx):
        return cma.CMAEvolutionStrategy(
            center,
            sigma,
            {
                "popsize": a.popsize,
                "seed": a.seed + 10007 * s_idx,
                "bounds": [-3.5, 3.5],
                "verb_disp": 0,
                "verb_log": 0,
            },
        )

    es = _new_es(np.zeros(len(priors)), a.sigma0, 0)
    gens_done = 0

    for g in range(a.gens):
        if es.stop():
            restarts += 1
            x_start = np.clip(rng.normal(0.0, 0.7, size=len(priors)), -3.0, 3.0)
            es = _new_es(x_start, a.sigma0, restarts)
            print(f"gen {g}: CMA-ES fresh restart #{restarts}", flush=True)

        xs = es.ask()
        losses_j, metrics_j = eval_batch(jnp.asarray(xs, dtype=jnp.float64))
        losses = [float(v) for v in np.asarray(losses_j)]
        metrics_np = {k: np.asarray(v) for k, v in metrics_j.items()}
        es.tell(xs, losses)
        gens_done = g + 1

        for i, (z, loss) in enumerate(zip(xs, losses)):
            m_i = {k: float(metrics_np[k][i]) for k in metrics_np}
            best_pool.append((loss, [float(v) for v in z], m_i))
        best_pool.sort(key=lambda r: r[0])
        best_pool = best_pool[: a.keep]

        b_loss, _, b_m = best_pool[0]
        elapsed = time.time() - t0
        disp = {
            k: round(b_m[k], 4)
            for k in (
                "loss", "passed", "off_rng", "late_min_rng", "late_head_cyc",
                "late_mid_cyc", "late_tail_cyc", "late_wave", "late_fwd",
                "late_freq", "late_band",
            )
        }
        print(f"gen {g} (r{restarts}) best {b_loss:.2f} {disp} t {elapsed:.0f}s", flush=True)

        if g % 5 == 0 or g == a.gens - 1 or (a.train_seconds > 0 and elapsed >= a.train_seconds):
            payload = {
                "stage": "H3.1_phase1_paired_onoff_locked",
                "control_mode": a.control_mode,
                "drive_mode": a.drive_mode,
                "avb_pA": a.avb_pA,
                "rib_pA": a.rib_pA,
                "core_fit": a.core_fit,
                "core_index": a.core_index,
                "bridge_meta": bridge_meta,
                "config": {
                    "dt_s": a.dt_s,
                    "n_steps_on": a.n_steps_on,
                    "n_steps_off": a.n_steps_off,
                    "brain_substeps": a.brain_substeps,
                    "stride": a.stride,
                    "popsize": a.popsize,
                    "seed": a.seed,
                    "train_seconds": a.train_seconds,
                    "sigma0": a.sigma0,
                },
                "priors": [p.__dict__ for p in priors],
                "generations_done": gens_done,
                "restarts_done": restarts,
                "elapsed_s": round(elapsed, 2),
                "candidates": [{"loss": l, "z": z, "metrics": m} for l, z, m in best_pool],
            }
            save_atomic(out_path, payload)

        if a.train_seconds > 0 and elapsed >= a.train_seconds:
            print(f"reached train_seconds={a.train_seconds:.0f}s cleanly after generation {gens_done} (restarts={restarts})", flush=True)
            break


if __name__ == "__main__":
    main()
