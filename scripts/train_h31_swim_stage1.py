"""Stage 1 GPU-batched CMA-ES trainer: evoked forward liquid swimming in the frozen H3.1 302-neuron brain.

Keeps ALL 194 H3.1 single-cell CORE parameters, 2,921 Fenyves 2020 edge signs, anatomical masks/NMJ signs,
bias_pA = 0.0, and SI Lighthill liquid body mechanics 100% FROZEN. Only the 42 structured circuit/synaptic/
release/proprioception/NMJ parameters float under Bridge v3 defaults (un-shunted operating point).

Input: constant DC forward-command current (AVBL/AVBR = 10 pA) with zero external motor pacing or phase clock.
Any oscillation, dorsal-ventral alternation, head-to-tail wave, and forward propulsion must emerge from the
H3.1 302-neuron biophysics + connectome + anatomical NMJs + embodied proprioception + SI liquid body.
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
        times_s=jnp.array([0.0, 30.0], dtype=jnp.float64),
        concentration_um=jnp.array([[0.0, 0.0, 50000.0], [0.0, 0.0, 50000.0]], dtype=jnp.float64),
    )


def make_avb_current(assets: WormStaticAssets, amp_pA: float = 10.0) -> jnp.ndarray:
    i_ext = jnp.zeros((302,), dtype=jnp.float64)
    return i_ext.at[assets.avb_indices].set(amp_pA)


def window_swim_metrics(
    angles: jnp.ndarray,
    pos: jnp.ndarray,
    head: jnp.ndarray,
    cord_v: jnp.ndarray,
    dv_cmd: jnp.ndarray,
    i0: int,
    i1: int,
    sample_dt: float,
    cord_v_ref: jnp.ndarray | None = None,
) -> dict[str, jnp.ndarray]:
    """Pure-JAX swim + neural/NMJ oscillation metrics on window [i0:i1]."""

    a = angles[i0:i1]
    a_ac = a - jnp.mean(a, axis=0, keepdims=True)
    rng_all = jnp.max(a_ac, axis=0) - jnp.min(a_ac, axis=0)
    tail_rng = jnp.mean(rng_all[0:3])
    mid_rng = jnp.mean(rng_all[3:7])
    head_rng = jnp.mean(rng_all[7:11])
    min_reg_rng = jnp.minimum(jnp.minimum(tail_rng, mid_rng), head_rng)
    max_rng = jnp.max(rng_all)

    # Late persistence sub-window (final 37.5% of window, e.g. 7-10 s out of 2-10 s)
    i_late = i0 + (5 * (i1 - i0)) // 8
    a_late = angles[i_late:i1]
    a_late_ac = a_late - jnp.mean(a_late, axis=0, keepdims=True)
    rng_late = jnp.max(a_late_ac, axis=0) - jnp.min(a_late_ac, axis=0)
    late_min_rng = jnp.minimum(
        jnp.minimum(jnp.mean(rng_late[0:3]), jnp.mean(rng_late[3:7])),
        jnp.mean(rng_late[7:11]),
    )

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

    # Smooth neural & NMJ dynamic oscillation signals (provide non-flat wake-up gradient on gen 0)
    cord_ac_mV = jnp.mean(jnp.std(cord_v[i0:i1], axis=0))
    dv_ac = jnp.mean(jnp.std(dv_cmd[i0:i1], axis=0))
    # Mean depolarization of cord motor neurons relative to isolated resting baseline
    ref = cord_v[0:1] if cord_v_ref is None else cord_v_ref[None, :]
    cord_dv_mV = jnp.mean(cord_v[i0:i1] - ref)

    return {
        "tail_rng": tail_rng,
        "mid_rng": mid_rng,
        "head_rng": head_rng,
        "min_reg_rng": min_reg_rng,
        "late_min_rng": late_min_rng,
        "max_rng": max_rng,
        "fwd_bl_s": fwd_bl_s,
        "dom_freq": dom_freq,
        "band_frac": band_frac,
        "cord_ac_mV": cord_ac_mV,
        "dv_ac": dv_ac,
        "cord_dv_mV": cord_dv_mV,
    }


def score_stage1_jax(
    z: jnp.ndarray,
    assets: WormStaticAssets,
    priors,
    world: ChemicalBathSchedule,
    avb_current: jnp.ndarray,
    *,
    dt_s: float = 0.004,
    n_steps: int = 2500,
    brain_substeps: int = 20,
    stride: int = 5,
):
    """Score one circuit vector z [42] on 10 s AVB-evoked liquid swimming."""

    vals = decode_circuit_z(z, priors)
    angles, pos, head, cord_v, dv_cmd = rollout_h31_worm(
        vals,
        assets,
        world,
        dt_s=dt_s,
        n_steps=n_steps,
        brain_substeps=brain_substeps,
        injected_current_pA=avb_current,
        stride=stride,
        return_diagnostics=True,
    )
    sample_dt = dt_s * stride
    i0 = int(round(2.0 / sample_dt))
    i1 = angles.shape[0]
    m = window_swim_metrics(
        angles, pos, head, cord_v, dv_cmd, i0, i1, sample_dt,
        cord_v_ref=assets.v_rest_iso[assets.cord_bd_indices],
    )

    # 1. Smooth wake-up shaping (guides CMA-ES out of fixed points immediately on gen 0)
    neural_wake = (jnp.maximum(0.0, 4.0 - m["cord_ac_mV"]) / 2.0) ** 2
    muscle_wake = (jnp.maximum(0.0, 0.15 - m["dv_ac"]) / 0.075) ** 2

    # 2. Whole-body sustained dynamic wave amplitude
    amp_short = (
        (jnp.maximum(0.0, 0.15 - m["tail_rng"]) / 0.05) ** 2
        + (jnp.maximum(0.0, 0.18 - m["mid_rng"]) / 0.06) ** 2
        + (jnp.maximum(0.0, 0.18 - m["head_rng"]) / 0.06) ** 2
        + (jnp.maximum(0.0, 0.12 - m["late_min_rng"]) / 0.04) ** 2
    )
    amp_over = (jnp.maximum(0.0, m["max_rng"] - 0.75) / 0.10) ** 2

    # 3. Physical forward propulsion in SI liquid (strongly penalize backward motion)
    spd_short = (jnp.maximum(0.0, 0.30 - m["fwd_bl_s"]) / 0.08) ** 2
    back_pen = (jnp.maximum(0.0, -m["fwd_bl_s"]) / 0.04) ** 2

    # 4. Amplitude-gated swimming band & frequency (zero reward for FFT noise on a motionless worm)
    amp_gate = jnp.tanh(m["min_reg_rng"] / 0.04)
    eff_band = m["band_frac"] * amp_gate
    freq_pen = amp_gate * ((m["dom_freq"] - 1.7) / 0.5) ** 2 + ((1.0 - eff_band) / 0.35) ** 2

    prior_pen = 0.04 * 0.5 * jnp.sum(z * z)
    total = 0.75 * neural_wake + 1.0 * muscle_wake + amp_short + amp_over + 2.5 * spd_short + 2.5 * back_pen + 0.6 * freq_pen + prior_pen

    finite_ok = jnp.isfinite(total) & jnp.all(jnp.isfinite(angles)) & jnp.all(jnp.isfinite(cord_v))
    total = jnp.where(finite_ok, total, 1e5)

    passed = (
        finite_ok
        & (m["min_reg_rng"] >= 0.08)
        & (m["late_min_rng"] >= 0.06)
        & (m["max_rng"] <= 0.85)
        & (m["dom_freq"] >= 0.8)
        & (m["dom_freq"] <= 2.5)
        & (m["band_frac"] >= 0.40)
        & (m["fwd_bl_s"] >= 0.10)
    )
    out = {
        "loss": total,
        "passed": passed.astype(jnp.float64),
        "tail_rng": m["tail_rng"],
        "mid_rng": m["mid_rng"],
        "head_rng": m["head_rng"],
        "min_reg_rng": m["min_reg_rng"],
        "late_min_rng": m["late_min_rng"],
        "max_rng": m["max_rng"],
        "fwd_bl_s": m["fwd_bl_s"],
        "dom_freq": m["dom_freq"],
        "band_frac": m["band_frac"],
        "cord_ac_mV": m["cord_ac_mV"],
        "dv_ac": m["dv_ac"],
        "cord_dv_mV": m["cord_dv_mV"],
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
    ap.add_argument("--avb-pA", type=float, default=10.0)
    ap.add_argument("--popsize", type=int, default=32)
    ap.add_argument("--gens", type=int, default=20000)
    ap.add_argument("--train-seconds", type=float, default=7200.0)
    ap.add_argument("--sigma0", type=float, default=0.7)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--dt-s", type=float, default=0.004)
    ap.add_argument("--n-steps", type=int, default=2500)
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
    avb_current = make_avb_current(assets, a.avb_pA)

    print(
        f"H3.1 Stage 1 evoked-swim trainer | device={jax.devices()[0]} | CORE={a.core_fit} | "
        f"AVB={a.avb_pA} pA | {len(priors)} free circuit params (0 fixed) | "
        f"popsize={a.popsize} dt={a.dt_s}s substeps={a.brain_substeps} steps={a.n_steps}",
        flush=True,
    )

    @jax.jit
    def eval_batch(z_batch: jnp.ndarray):
        return jax.vmap(
            lambda z: score_stage1_jax(
                z,
                assets,
                priors,
                world,
                avb_current,
                dt_s=a.dt_s,
                n_steps=a.n_steps,
                brain_substeps=a.brain_substeps,
                stride=a.stride,
            )
        )(z_batch)

    t0 = time.time()
    # Warm up JIT & log baseline z=0 diagnostics immediately
    z0_batch = jnp.zeros((a.popsize, len(priors)), dtype=jnp.float64)
    l0_b, m0_b = eval_batch(z0_batch)
    jax.block_until_ready(l0_b)
    m0 = {k: round(float(np.asarray(m0_b[k])[0]), 4) for k in ("loss", "passed", "cord_ac_mV", "cord_dv_mV", "dv_ac", "min_reg_rng", "late_min_rng", "fwd_bl_s", "dom_freq", "band_frac")}
    print(f"JIT compiled in {time.time() - t0:.1f}s | z=0 baseline: {m0}", flush=True)

    rng = np.random.default_rng(a.seed)
    restarts = 0
    best_pool: list[tuple[float, list[float], dict[str, float]]] = []
    out_path = os.path.join(a.out, f"h31_swim_stage1_seed{a.seed}.json")

    def _new_es(x0, sigma, s_idx):
        return cma.CMAEvolutionStrategy(
            x0,
            sigma,
            {
                "popsize": a.popsize,
                "seed": a.seed + 10007 * s_idx,
                "bounds": [-3.0, 3.0],
                "verb_disp": 0,
                "verb_log": 0,
            },
        )

    es = _new_es(np.zeros(len(priors)), a.sigma0, 0)
    gens_done = 0

    for g in range(a.gens):
        if es.stop():
            restarts += 1
            x_start = np.clip(rng.normal(0.0, 0.6, size=len(priors)), -2.5, 2.5)
            es = _new_es(x_start, a.sigma0, restarts)
            print(f"gen {g}: CMA-ES fresh restart #{restarts}", flush=True)

        xs = es.ask()
        z_arr = jnp.asarray(xs, dtype=jnp.float64)
        losses_j, metrics_j = eval_batch(z_arr)
        losses = [float(v) for v in np.asarray(losses_j)]
        metrics_np = {k: np.asarray(v) for k, v in metrics_j.items()}
        es.tell(xs, losses)
        gens_done = g + 1

        for i, (z, loss) in enumerate(zip(xs, losses)):
            m_i = {k: float(metrics_np[k][i]) for k in metrics_np}
            best_pool.append((loss, [float(v) for v in z], m_i))
        best_pool.sort(key=lambda r: r[0])
        best_pool = best_pool[: a.keep]

        b_loss, b_z, b_m = best_pool[0]
        elapsed = time.time() - t0
        disp = {
            k: round(b_m[k], 4)
            for k in (
                "loss", "passed", "cord_ac_mV", "dv_ac", "tail_rng", "mid_rng",
                "head_rng", "late_min_rng", "fwd_bl_s", "dom_freq", "band_frac",
            )
        }
        print(f"gen {g} (r{restarts}) best {b_loss:.2f} {disp} t {elapsed:.0f}s", flush=True)

        if g % 5 == 0 or g == a.gens - 1 or (a.train_seconds > 0 and elapsed >= a.train_seconds):
            payload = {
                "stage": "H3.1_stage1_evoked_swim",
                "core_fit": a.core_fit,
                "core_index": a.core_index,
                "avb_pA": a.avb_pA,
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
