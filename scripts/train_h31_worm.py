"""GPU-batched CMA-ES trainer for a controllable H3.1 302-neuron closed-loop liquid worm (6-hour run).

Keeps ALL single-cell H3.1 CORE biophysics (conductances, capacitances, reversals, shared kinetics,
SLO2_FREE gating), Fenyves 2020 edge polarity, anatomical masks/NMJ signs, and SI Lighthill liquid body
mechanics 100% FROZEN, with bias_pA = 0. Only the 42 structured circuit/release/proprioception/NMJ
parameters float.

Every candidate in the CMA-ES population is evaluated in parallel on GPU via ``jax.vmap`` across TWO
paired 20 s closed-loop trials:
  - Trial A (Start -> Sustain -> Stop -> Restart): quiet 0-3 s, diacetyl ON 3-10 s, NaCl stop 10-12 s +
    rest 12-14 s, diacetyl restart 14-20 s.
  - Trial B (No-Cue Negative Control): zero cues 0-20 s; worm must stay quiet throughout.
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

HERE = os.path.dirname(os.path.abspath(__file__))
BODY_LENGTH_M = 1.0e-3


def make_trial_worlds() -> tuple[ChemicalBathSchedule, ChemicalBathSchedule]:
    """Trial A: Start (3-10 s) -> Stop (10-12 s) -> Rest (12-14 s) -> Restart (14-20 s). Trial B: No-cue."""

    # Columns: (diacetyl_uM, benzaldehyde_uM, NaCl_uM)
    world_a = ChemicalBathSchedule(
        times_s=jnp.array([0.0, 3.0, 10.0, 12.0, 14.0], dtype=jnp.float64),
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
    world_b = ChemicalBathSchedule(
        times_s=jnp.array([0.0, 20.0], dtype=jnp.float64),
        concentration_um=jnp.array([[0.0, 0.0, 50000.0], [0.0, 0.0, 50000.0]], dtype=jnp.float64),
    )
    return world_a, world_b


def _window_metrics(angles: jnp.ndarray, pos: jnp.ndarray, head: jnp.ndarray, i0: int, i1: int, sample_dt: float) -> dict[str, jnp.ndarray]:
    """Pure-JAX metrics on window [i0:i1] (angles [T,11], pos [T,2], head [T])."""

    a = angles[i0:i1]
    a_ac = a - jnp.mean(a, axis=0, keepdims=True)
    # Regional peak-to-peak excursion (half-range = dynamic amplitude in rad)
    rng_all = jnp.max(a_ac, axis=0) - jnp.min(a_ac, axis=0)
    tail_rng = jnp.mean(rng_all[0:3])
    mid_rng = jnp.mean(rng_all[3:7])
    head_rng = jnp.mean(rng_all[7:11])
    max_rng = jnp.max(rng_all)
    min_reg_rng = jnp.minimum(jnp.minimum(tail_rng, mid_rng), head_rng)

    # Forward axial speed in body lengths / s along (cos(heading), sin(heading))
    dp = pos[i0 + 1 : i1] - pos[i0 : i1 - 1]
    h_mid = 0.5 * (head[i0 + 1 : i1] + head[i0 : i1 - 1])
    fwd_step = dp[:, 0] * jnp.cos(h_mid) + dp[:, 1] * jnp.sin(h_mid)
    fwd_bl_s = jnp.mean(fwd_step) / (sample_dt * BODY_LENGTH_M)

    # Dominant frequency & band power fraction (0.8-2.5 Hz) on mid+head AC bend
    sig = a_ac[:, 3:10]
    n = sig.shape[0]
    freqs = jnp.fft.rfftfreq(n, d=sample_dt)
    spec = jnp.mean(jnp.abs(jnp.fft.rfft(sig, axis=0)) ** 2, axis=1)
    # Ignore DC (index 0)
    spec_ac = spec.at[0].set(0.0)
    total_pow = jnp.maximum(jnp.sum(spec_ac), 1e-12)
    band_mask = (freqs >= 0.8) & (freqs <= 2.5)
    band_frac = jnp.sum(jnp.where(band_mask, spec_ac, 0.0)) / total_pow
    # Smooth power-weighted frequency inside [0.4, 4.0] Hz
    f_mask = (freqs >= 0.4) & (freqs <= 4.0)
    f_pow = jnp.where(f_mask, spec_ac, 0.0)
    dom_freq = jnp.sum(freqs * f_pow) / jnp.maximum(jnp.sum(f_pow), 1e-12)
    return {
        "tail_rng": tail_rng,
        "mid_rng": mid_rng,
        "head_rng": head_rng,
        "min_reg_rng": min_reg_rng,
        "max_rng": max_rng,
        "fwd_bl_s": fwd_bl_s,
        "dom_freq": dom_freq,
        "band_frac": band_frac,
    }


def score_candidate_jax(z: jnp.ndarray, assets: WormStaticAssets, priors, world_a, world_b, *, dt_s: float = 0.004, n_steps: int = 5000, brain_substeps: int = 20, stride: int = 5):
    """Evaluate one z vector [42] on Trial A + Trial B; return (loss, metrics_dict)."""

    vals = decode_circuit_z(z, priors)
    ang_a, pos_a, head_a = rollout_h31_worm(vals, assets, world_a, dt_s=dt_s, n_steps=n_steps, brain_substeps=brain_substeps, stride=stride)
    ang_b, pos_b, head_b = rollout_h31_worm(vals, assets, world_b, dt_s=dt_s, n_steps=n_steps, brain_substeps=brain_substeps, stride=stride)

    sample_dt = dt_s * stride
    idx = lambda s: int(round(s / sample_dt))
    m_rest0 = _window_metrics(ang_a, pos_a, head_a, idx(1.0), idx(3.0), sample_dt)
    m_swim1 = _window_metrics(ang_a, pos_a, head_a, idx(4.5), idx(10.0), sample_dt)
    m_stop = _window_metrics(ang_a, pos_a, head_a, idx(12.0), idx(14.0), sample_dt)
    m_swim2 = _window_metrics(ang_a, pos_a, head_a, idx(15.5), idx(20.0), sample_dt)
    m_nocue = _window_metrics(ang_b, pos_b, head_b, idx(3.0), idx(20.0), sample_dt)

    # Rest / stop / no-cue quiet penalties (target max_rng < 0.005 rad and |speed| < 0.005 BL/s)
    def _quiet_pen(m):
        r_ex = jnp.maximum(0.0, m["max_rng"] - 0.004) / 0.01
        v_ex = jnp.maximum(0.0, jnp.abs(m["fwd_bl_s"]) - 0.005) / 0.02
        return r_ex * r_ex + v_ex * v_ex

    # Active swim loss: reward forward propulsion + whole-body dynamic bends + swimming band purity
    def _swim_loss(m):
        amp_short = (
            (jnp.maximum(0.0, 0.12 - m["tail_rng"]) / 0.04) ** 2
            + (jnp.maximum(0.0, 0.15 - m["mid_rng"]) / 0.05) ** 2
            + (jnp.maximum(0.0, 0.15 - m["head_rng"]) / 0.05) ** 2
        )
        amp_over = (jnp.maximum(0.0, m["max_rng"] - 0.70) / 0.10) ** 2
        # Reward real forward axial speed up to 0.40 BL/s; heavily penalize backward motion
        spd_short = (jnp.maximum(0.0, 0.30 - m["fwd_bl_s"]) / 0.08) ** 2
        back_pen = (jnp.maximum(0.0, -m["fwd_bl_s"]) / 0.04) ** 2
        freq_pen = ((m["dom_freq"] - 1.7) / 0.5) ** 2 + ((1.0 - m["band_frac"]) / 0.3) ** 2
        return amp_short + amp_over + 2.0 * spd_short + 2.0 * back_pen + 0.5 * freq_pen

    quiet_loss = 1.5 * _quiet_pen(m_rest0) + 2.5 * _quiet_pen(m_stop) + 2.0 * _quiet_pen(m_nocue)
    swim_loss = _swim_loss(m_swim1) + _swim_loss(m_swim2)
    prior_pen = 0.05 * 0.5 * jnp.sum(z * z)
    total = quiet_loss + swim_loss + prior_pen

    finite_ok = jnp.isfinite(total) & jnp.all(jnp.isfinite(ang_a)) & jnp.all(jnp.isfinite(ang_b))
    total = jnp.where(finite_ok, total, 1e5)

    # Prospective strict H1.2 + propulsion pass flag
    passed = (
        finite_ok
        & (m_rest0["max_rng"] < 0.01)
        & (m_stop["max_rng"] < 0.01)
        & (m_nocue["max_rng"] < 0.01)
        & (m_swim1["min_reg_rng"] >= 0.04)
        & (m_swim2["min_reg_rng"] >= 0.04)
        & (m_swim1["dom_freq"] >= 0.8) & (m_swim1["dom_freq"] <= 2.5)
        & (m_swim2["dom_freq"] >= 0.8) & (m_swim2["dom_freq"] <= 2.5)
        & (m_swim1["fwd_bl_s"] >= 0.05)
        & (m_swim2["fwd_bl_s"] >= 0.05)
    )
    metrics = {
        "loss": total,
        "quiet_loss": quiet_loss,
        "swim_loss": swim_loss,
        "prior_pen": prior_pen,
        "passed": passed.astype(jnp.float64),
        "rest0_rng": m_rest0["max_rng"],
        "stop_rng": m_stop["max_rng"],
        "nocue_rng": m_nocue["max_rng"],
        "swim1_tail": m_swim1["tail_rng"],
        "swim1_mid": m_swim1["mid_rng"],
        "swim1_head": m_swim1["head_rng"],
        "swim1_freq": m_swim1["dom_freq"],
        "swim1_band": m_swim1["band_frac"],
        "swim1_fwd": m_swim1["fwd_bl_s"],
        "swim2_min_rng": m_swim2["min_reg_rng"],
        "swim2_freq": m_swim2["dom_freq"],
        "swim2_fwd": m_swim2["fwd_bl_s"],
    }
    return total, metrics


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--core-fit", required=True, help="Path to qualified fit_CORE_h31_seed*.json")
    ap.add_argument("--core-index", type=int, default=0)
    ap.add_argument("--popsize", type=int, default=32)
    ap.add_argument("--gens", type=int, default=20000)
    ap.add_argument("--train-seconds", type=float, default=21600.0)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--dt-s", type=float, default=0.004)
    ap.add_argument("--brain-substeps", type=int, default=20)
    ap.add_argument("--out", required=True)
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    import cma

    core_doc = json.load(open(a.core_fit))
    core_sample = sample_from_fit(core_doc, a.core_index)
    net_cfg = H31NetworkConfig()
    base_net, net_meta = build_h31_network_from_core_sample(core_sample, net_cfg)
    assets = build_worm_static_assets(base_net)
    priors = circuit_priors()
    world_a, world_b = make_trial_worlds()
    n_steps = int(round(20.0 / a.dt_s))
    stride = 5

    print(
        f"H3.1 worm trainer: device={jax.devices()[0]}, core={a.core_fit} (idx {a.core_index}), "
        f"isolated_rest={net_meta['isolated_rest_min_med_max_mV']} mV, circuit_params={len(priors)}, "
        f"popsize={a.popsize}, dt={a.dt_s}s, substeps={a.brain_substeps}",
        flush=True,
    )

    if a.smoke:
        # Short 2 s smoke check on CPU/GPU
        t0 = time.time()
        z0 = jnp.zeros((len(priors),), dtype=jnp.float64)
        short_steps = int(round(2.0 / a.dt_s))
        eval_short = jax.jit(
            lambda z: rollout_h31_worm(decode_circuit_z(z, priors), assets, world_a, dt_s=a.dt_s, n_steps=short_steps, brain_substeps=a.brain_substeps, stride=stride)
        )
        ang, pos, _ = eval_short(z0)
        jax.block_until_ready(ang)
        t1 = time.time()
        ang2, pos2, _ = eval_short(z0)
        jax.block_until_ready(ang2)
        t2 = time.time()
        print(
            f"smoke 2s rollout: compile+eval={t1 - t0:.2f}s, warm={t2 - t1:.3f}s, "
            f"finite={bool(np.isfinite(np.asarray(ang2)).all())}, max_angle={float(np.max(np.abs(np.asarray(ang2)))):.4f}",
            flush=True,
        )
        return

    eval_batch = jax.jit(
        jax.vmap(
            lambda z: score_candidate_jax(z, assets, priors, world_a, world_b, dt_s=a.dt_s, n_steps=n_steps, brain_substeps=a.brain_substeps, stride=stride)
        )
    )

    os.makedirs(a.out, exist_ok=True)
    from experiment_records import capture_run_record

    capture_run_record(a.out, os.path.join(HERE, ".."), a)
    path = os.path.join(a.out, f"h31_worm_seed{a.seed}.json")

    names = [p.name for p in priors]
    kinds = [p.kind for p in priors]
    centers = [p.center for p in priors]
    sds = [p.sd for p in priors]

    es = cma.CMAEvolutionStrategy([0.0] * len(priors), 0.5, {"popsize": a.popsize, "bounds": [-3, 3], "seed": a.seed, "verbose": -9})
    allc, t0, restarts = [], time.time(), 0
    for g in range(a.gens):
        if es.stop():
            restarts += 1
            print(f"gen {g} CMA-ES stop ({es.stop()}); fresh restart #{restarts} (seed {a.seed + 100 * restarts})", flush=True)
            es = cma.CMAEvolutionStrategy([0.0] * len(priors), 0.5, {"popsize": a.popsize, "bounds": [-3, 3], "seed": a.seed + 100 * restarts, "verbose": -9})
        zs = es.ask()
        z_arr = jnp.asarray(zs, dtype=jnp.float64)
        losses_j, metrics_j = eval_batch(z_arr)
        losses = [float(x) for x in np.asarray(losses_j)]
        metrics_np = {k: np.asarray(v) for k, v in metrics_j.items()}
        es.tell(zs, losses)
        for i, z in enumerate(zs):
            resp = {k: float(metrics_np[k][i]) for k in metrics_np}
            allc.append({"loss": losses[i], "z": list(map(float, z)), "response": resp})
        bi = int(np.argmin(losses))
        bresp = {k: round(float(metrics_np[k][bi]), 4) for k in ("loss", "passed", "rest0_rng", "stop_rng", "nocue_rng", "swim1_tail", "swim1_mid", "swim1_head", "swim1_freq", "swim1_fwd", "swim2_min_rng", "swim2_fwd")}
        elapsed = time.time() - t0
        print(f"gen {g} (r{restarts}) best {losses[bi]:.2f} {bresp} t {elapsed:.0f}s", flush=True)
        # Keep best 200 evaluated candidates atomically
        allc = sorted(allc, key=lambda c: c["loss"])[:200]
        tmp = f"{path}.tmp"
        with open(tmp, "w") as fh:
            json.dump(
                {
                    "core_fit": a.core_fit,
                    "core_index": a.core_index,
                    "net_meta": net_meta,
                    "dt_s": a.dt_s,
                    "brain_substeps": a.brain_substeps,
                    "names": names,
                    "kinds": kinds,
                    "centers": centers,
                    "sds": sds,
                    "candidates": allc,
                    "generations_done": g + 1,
                    "restarts_done": restarts,
                    "elapsed_s": round(elapsed, 2),
                    "train_seconds": a.train_seconds,
                },
                fh,
            )
        os.replace(tmp, path)
        if a.train_seconds > 0 and elapsed >= a.train_seconds:
            print(f"reached train_seconds={a.train_seconds:.0f}s cleanly after generation {g + 1} (restarts={restarts})", flush=True)
            break


if __name__ == "__main__":
    main()
