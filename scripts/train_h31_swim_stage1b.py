"""Phase A (Stage 1b) GPU-batched CMA-ES trainer: multi-cycle forward traveling-wave liquid swimming.

All 194 H3.1 CORE single-cell parameters, all 2,921 Fenyves 2020 signed chemical edges, anatomical masks,
Wang 2024 NMJ signs, bias_pA = 0.0, and SI Lighthill liquid body mechanics remain 100% frozen. Only the
63 structured circuit / opposing head+cord proprioception / D-V balanced NMJ parameters float.

Fixes the Stage 1 single-curl exploit via:
  1. Opposing Yeon 2018 head stretch reception (SMDD <- ventral bend, SMDV <- dorsal bend, lag tau_smd)
     + Wen 2012 anterior DB/VB stretch reception + D/V-balanced NMJ gains.
  2. Smooth differentiable dorsal<->ventral full-cycle counter across TWO 6 s windows (2-8 s and 8-14 s),
     requiring >= 3 repeating alternating cycles in head, mid, and tail in BOTH windows.
  3. Head-to-tail traveling-wave lag correlation reward + strong forward axial propulsion reward.

Supports two parallel drive architectures:
  - ``avb_rib``: constant DC AVBL/R = 10 pA + RIBL/R = 5 pA (coordinated cord + head forward drive)
  - ``avb_only``: constant DC AVBL/R = 10 pA (ventral-cord command drive only)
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

BODY_LENGTH_M = 1.0e-3


def make_neutral_world() -> ChemicalBathSchedule:
    return ChemicalBathSchedule(
        times_s=jnp.array([0.0, 40.0], dtype=jnp.float64),
        concentration_um=jnp.array([[0.0, 0.0, 50000.0], [0.0, 0.0, 50000.0]], dtype=jnp.float64),
    )


def make_drive_current(assets: WormStaticAssets, mode: str, avb_pA: float = 10.0, rib_pA: float = 5.0) -> jnp.ndarray:
    i_ext = jnp.zeros((302,), dtype=jnp.float64)
    i_ext = i_ext.at[assets.avb_indices].set(avb_pA)
    if mode == "avb_rib":
        i_ext = i_ext.at[assets.rib_indices].set(rib_pA)
    elif mode != "avb_only":
        raise ValueError(f"Unknown drive mode: {mode}")
    return i_ext


def window_wave_metrics(
    angles: jnp.ndarray,
    pos: jnp.ndarray,
    head: jnp.ndarray,
    cord_v: jnp.ndarray,
    head_v: jnp.ndarray,
    dv_cmd: jnp.ndarray,
    i0: int,
    i1: int,
    sample_dt: float,
) -> dict[str, jnp.ndarray]:
    """Pure-JAX multi-cycle traveling-wave + propulsion + neural oscillation metrics on [i0:i1]."""

    a = angles[i0:i1]
    a_ac = a - jnp.mean(a, axis=0, keepdims=True)
    rng_all = jnp.max(a_ac, axis=0) - jnp.min(a_ac, axis=0)
    tail_rng = jnp.mean(rng_all[0:3])
    mid_rng = jnp.mean(rng_all[3:7])
    head_rng = jnp.mean(rng_all[7:11])
    min_reg_rng = jnp.minimum(jnp.minimum(tail_rng, mid_rng), head_rng)
    max_rng = jnp.max(rng_all)

    # Smooth differentiable full-cycle count per joint (1 full dorsal<->ventral cycle = 4 units of |diff(tanh)|)
    s_act = jnp.tanh(a_ac / 0.035)
    cycles_all = jnp.sum(jnp.abs(jnp.diff(s_act, axis=0)), axis=0) / 4.0
    tail_cyc = jnp.mean(cycles_all[0:3])
    mid_cyc = jnp.mean(cycles_all[3:7])
    head_cyc = jnp.mean(cycles_all[7:11])
    min_cyc = jnp.minimum(jnp.minimum(tail_cyc, mid_cyc), head_cyc)

    # Forward head->tail traveling-wave asymmetry: corr(anterior(t), posterior(t+lag)) - corr(anterior(t+lag), posterior(t))
    lag = max(1, int(round(0.16 / sample_dt)))
    ant = jnp.mean(a_ac[:, 7:10], axis=1)
    mid_s = jnp.mean(a_ac[:, 3:6], axis=1)
    post = jnp.mean(a_ac[:, 0:3], axis=1)

    def _lag_corr(x, y, k):
        x0, y1 = x[:-k], y[k:]
        denom = jnp.sqrt(jnp.sum(x0 * x0) * jnp.sum(y1 * y1) + 1e-10)
        return jnp.sum(x0 * y1) / denom

    wave_fwd = 0.5 * ((_lag_corr(ant, mid_s, lag) - _lag_corr(mid_s, ant, lag)) + (_lag_corr(mid_s, post, lag) - _lag_corr(post, mid_s, lag)))

    # Forward axial speed in BL/s along (cos(heading), sin(heading))
    dp = pos[i0 + 1 : i1] - pos[i0 : i1 - 1]
    h_mid = 0.5 * (head[i0 + 1 : i1] + head[i0 : i1 - 1])
    fwd_step = dp[:, 0] * jnp.cos(h_mid) + dp[:, 1] * jnp.sin(h_mid)
    fwd_bl_s = jnp.mean(fwd_step) / (sample_dt * BODY_LENGTH_M)

    # Swimming band [0.8, 2.5] Hz power fraction & smooth dominant frequency
    sig = a_ac[:, 2:10]
    n = sig.shape[0]
    freqs = jnp.fft.rfftfreq(n, d=sample_dt)
    spec = jnp.mean(jnp.abs(jnp.fft.rfft(sig, axis=0)) ** 2, axis=1).at[0].set(0.0)
    total_pow = jnp.maximum(jnp.sum(spec), 1e-14)
    band_mask = (freqs >= 0.8) & (freqs <= 2.5)
    band_frac = jnp.sum(jnp.where(band_mask, spec, 0.0)) / total_pow
    f_mask = (freqs >= 0.4) & (freqs <= 4.0)
    f_pow = jnp.where(f_mask, spec, 0.0)
    dom_freq = jnp.sum(freqs * f_pow) / jnp.maximum(jnp.sum(f_pow), 1e-14)

    cord_ac_mV = jnp.mean(jnp.std(cord_v[i0:i1], axis=0))
    head_ac_mV = jnp.mean(jnp.std(head_v[i0:i1], axis=0))
    dv_ac = jnp.mean(jnp.std(dv_cmd[i0:i1], axis=0))
    return {
        "tail_rng": tail_rng,
        "mid_rng": mid_rng,
        "head_rng": head_rng,
        "min_reg_rng": min_reg_rng,
        "max_rng": max_rng,
        "tail_cyc": tail_cyc,
        "mid_cyc": mid_cyc,
        "head_cyc": head_cyc,
        "min_cyc": min_cyc,
        "wave_fwd": wave_fwd,
        "fwd_bl_s": fwd_bl_s,
        "dom_freq": dom_freq,
        "band_frac": band_frac,
        "cord_ac_mV": cord_ac_mV,
        "head_ac_mV": head_ac_mV,
        "dv_ac": dv_ac,
    }


def _single_window_swim_loss(m: dict[str, jnp.ndarray], target_cycles: float = 6.0, target_fwd: float = 0.30) -> jnp.ndarray:
    neural_wake = (jnp.maximum(0.0, 4.0 - m["cord_ac_mV"]) / 2.0) ** 2 + 0.5 * (jnp.maximum(0.0, 4.0 - m["head_ac_mV"]) / 2.0) ** 2
    muscle_wake = (jnp.maximum(0.0, 0.15 - m["dv_ac"]) / 0.075) ** 2
    amp_short = (
        (jnp.maximum(0.0, 0.16 - m["tail_rng"]) / 0.05) ** 2
        + (jnp.maximum(0.0, 0.20 - m["mid_rng"]) / 0.06) ** 2
        + (jnp.maximum(0.0, 0.20 - m["head_rng"]) / 0.06) ** 2
    )
    amp_over = (jnp.maximum(0.0, m["max_rng"] - 0.80) / 0.10) ** 2
    # Explicit anti-curl multi-cycle term (single monotonic curl scores ~0.5 cycles -> huge penalty!)
    cyc_pen = (
        (jnp.maximum(0.0, target_cycles - m["head_cyc"]) / 2.0) ** 2
        + (jnp.maximum(0.0, target_cycles - m["mid_cyc"]) / 2.0) ** 2
        + (jnp.maximum(0.0, target_cycles - m["tail_cyc"]) / 2.0) ** 2
    )
    wave_pen = (jnp.maximum(0.0, 0.35 - m["wave_fwd"]) / 0.25) ** 2
    spd_short = (jnp.maximum(0.0, target_fwd - m["fwd_bl_s"]) / 0.08) ** 2
    back_pen = (jnp.maximum(0.0, -m["fwd_bl_s"]) / 0.04) ** 2
    amp_gate = jnp.tanh(m["min_reg_rng"] / 0.04) * jnp.tanh(m["min_cyc"] / 1.5)
    eff_band = m["band_frac"] * amp_gate
    freq_pen = amp_gate * ((m["dom_freq"] - 1.65) / 0.5) ** 2 + ((1.0 - eff_band) / 0.35) ** 2
    return (
        0.4 * neural_wake
        + 0.6 * muscle_wake
        + 0.8 * amp_short
        + amp_over
        + 1.5 * cyc_pen
        + 1.2 * wave_pen
        + 3.0 * spd_short
        + 3.0 * back_pen
        + 0.6 * freq_pen
    )


def score_stage1b_jax(
    z: jnp.ndarray,
    assets: WormStaticAssets,
    priors,
    world: ChemicalBathSchedule,
    drive_current: jnp.ndarray,
    *,
    dt_s: float = 0.004,
    n_steps: int = 3500,
    brain_substeps: int = 20,
    stride: int = 5,
):
    """Score one circuit vector z [63] on 14 s multi-cycle evoked liquid swimming (early 2-8 s + late 8-14 s)."""

    vals = decode_circuit_z(z, priors)
    angles, pos, head, cord_v, head_v, dv_cmd = rollout_h31_worm(
        vals,
        assets,
        world,
        dt_s=dt_s,
        n_steps=n_steps,
        brain_substeps=brain_substeps,
        injected_current_pA=drive_current,
        stride=stride,
        return_diagnostics=True,
    )
    sample_dt = dt_s * stride
    i2 = int(round(2.0 / sample_dt))
    i8 = int(round(8.0 / sample_dt))
    i14 = angles.shape[0]
    m_early = window_wave_metrics(angles, pos, head, cord_v, head_v, dv_cmd, i2, i8, sample_dt)
    m_late = window_wave_metrics(angles, pos, head, cord_v, head_v, dv_cmd, i8, i14, sample_dt)

    loss_early = _single_window_swim_loss(m_early, target_cycles=6.0, target_fwd=0.30)
    loss_late = _single_window_swim_loss(m_late, target_cycles=6.0, target_fwd=0.30)
    # Very gentle regularization ("overfitting is ok; get the behavior")
    prior_pen = 0.01 * 0.5 * jnp.sum(z * z)
    total = 0.45 * loss_early + 0.55 * loss_late + prior_pen

    finite_ok = jnp.isfinite(total) & jnp.all(jnp.isfinite(angles)) & jnp.all(jnp.isfinite(cord_v))
    total = jnp.where(finite_ok, total, 1e5)

    def _win_pass(m):
        return (
            (m["min_reg_rng"] >= 0.08)
            & (m["min_cyc"] >= 3.0)
            & (m["max_rng"] <= 0.85)
            & (m["dom_freq"] >= 0.8)
            & (m["dom_freq"] <= 2.5)
            & (m["band_frac"] >= 0.40)
            & (m["fwd_bl_s"] >= 0.10)
        )

    passed = finite_ok & _win_pass(m_early) & _win_pass(m_late)
    out = {
        "loss": total,
        "passed": passed.astype(jnp.float64),
        "early_min_rng": m_early["min_reg_rng"],
        "early_min_cyc": m_early["min_cyc"],
        "early_fwd": m_early["fwd_bl_s"],
        "late_tail": m_late["tail_rng"],
        "late_mid": m_late["mid_rng"],
        "late_head": m_late["head_rng"],
        "late_min_rng": m_late["min_reg_rng"],
        "late_min_cyc": m_late["min_cyc"],
        "late_wave": m_late["wave_fwd"],
        "late_fwd": m_late["fwd_bl_s"],
        "late_freq": m_late["dom_freq"],
        "late_band": m_late["band_frac"],
        "late_cord_ac": m_late["cord_ac_mV"],
        "late_head_ac": m_late["head_ac_mV"],
        "prior_pen": prior_pen,
    }
    return total, out


def save_atomic(path: str, payload: dict) -> None:
    tmp = f"{path}.tmp.{os.getpid()}"
    with open(tmp, "w") as f:
        json.dump(payload, f, indent=2)
    os.replace(tmp, path)


def main() -> None:
    import cma

    ap = argparse.ArgumentParser()
    ap.add_argument("--core-fit", required=True)
    ap.add_argument("--core-index", type=int, default=0)
    ap.add_argument("--drive-mode", choices=("avb_rib", "avb_only"), default="avb_rib")
    ap.add_argument("--avb-pA", type=float, default=10.0)
    ap.add_argument("--rib-pA", type=float, default=5.0)
    ap.add_argument("--popsize", type=int, default=128)
    ap.add_argument("--gens", type=int, default=20000)
    ap.add_argument("--train-seconds", type=float, default=12600.0)
    ap.add_argument("--sigma0", type=float, default=0.8)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--dt-s", type=float, default=0.004)
    ap.add_argument("--n-steps", type=int, default=3500)
    ap.add_argument("--brain-substeps", type=int, default=20)
    ap.add_argument("--stride", type=int, default=5)
    ap.add_argument("--keep", type=int, default=50)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    os.makedirs(a.out, exist_ok=True)
    d_core = json.load(open(a.core_fit))
    assert d_core["cls"] == "CORE" and d_core["candidates"][a.core_index]["response"]["all_classes_ok"] == 1
    sample = sample_from_fit(d_core, a.core_index)
    cfg = H31NetworkConfig()
    base_net, bridge_meta = build_h31_network_from_core_sample(sample, cfg)
    assets = build_worm_static_assets(base_net)
    priors = circuit_priors()
    world = make_neutral_world()
    drive_cur = make_drive_current(assets, a.drive_mode, a.avb_pA, a.rib_pA)

    print(
        f"Phase A (Stage 1b) multi-cycle swim trainer | device={jax.devices()[0]} | mode={a.drive_mode} "
        f"(AVB={a.avb_pA}, RIB={a.rib_pA} pA) | {len(priors)} free circuit params (0 fixed) | "
        f"popsize={a.popsize} steps={a.n_steps} train_s={a.train_seconds:.0f}",
        flush=True,
    )

    @jax.jit
    def eval_batch(z_batch: jnp.ndarray):
        return jax.vmap(
            lambda z: score_stage1b_jax(
                z, assets, priors, world, drive_cur,
                dt_s=a.dt_s, n_steps=a.n_steps, brain_substeps=a.brain_substeps, stride=a.stride,
            )
        )(z_batch)

    t0 = time.time()
    l0_b, m0_b = eval_batch(jnp.zeros((a.popsize, len(priors)), dtype=jnp.float64))
    jax.block_until_ready(l0_b)
    m0 = {k: round(float(np.asarray(m0_b[k])[0]), 4) for k in ("loss", "passed", "late_min_rng", "late_min_cyc", "late_wave", "late_fwd", "late_cord_ac", "late_head_ac")}
    print(f"JIT compiled in {time.time() - t0:.1f}s | z=0 baseline: {m0}", flush=True)

    rng = np.random.default_rng(a.seed)
    restarts = 0
    best_pool: list[tuple[float, list[float], dict[str, float]]] = []
    out_path = os.path.join(a.out, f"phaseA_{a.drive_mode}_seed{a.seed}.json")

    def _new_es(x0, sigma, s_idx):
        return cma.CMAEvolutionStrategy(
            x0,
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
                "loss", "passed", "early_min_cyc", "early_fwd", "late_min_rng",
                "late_min_cyc", "late_wave", "late_fwd", "late_freq", "late_band",
                "late_cord_ac", "late_head_ac",
            )
        }
        print(f"gen {g} (r{restarts}) best {b_loss:.2f} {disp} t {elapsed:.0f}s", flush=True)

        if g % 5 == 0 or g == a.gens - 1 or (a.train_seconds > 0 and elapsed >= a.train_seconds):
            payload = {
                "stage": "H3.1_phaseA_multicycle_swim",
                "drive_mode": a.drive_mode,
                "avb_pA": a.avb_pA,
                "rib_pA": a.rib_pA,
                "core_fit": a.core_fit,
                "core_index": a.core_index,
                "bridge_meta": bridge_meta,
                "config": {
                    "dt_s": a.dt_s,
                    "n_steps": a.n_steps,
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
