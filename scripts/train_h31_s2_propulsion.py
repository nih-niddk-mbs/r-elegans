"""Focused GPU-batched CMA-ES trainer: warm-start from S2 pure-chemosensory H1.2 worm to add forward propulsion.

Starts directly from the working H1.2 sensory-gated CPG checkpoint S2 (h31-ctrl5h/S2-sensory-h12:
repro_diff=0.0, rest0=0.002, nocue=0.0002, sensory_blocked=0.0, diacetyl swim1=0.439, NaCl stop=0.039,
diacetyl swim2=0.436, unseen varied-timing generalization), keeping ALL 194 H3.1 CORE single-cell params,
2,921 Fenyves signed edges, Wang 2024 NMJ signs, bias_pA=0, injected_current=0 pA, and SI Lighthill
liquid body mechanics 100% frozen.

Uses a compact 20 s Trial A (rest 0-2.5 s -> diacetyl 2.5-9.5 s -> NaCl stop 9.5-12.0 s + rest 12.0-13.5 s
-> diacetyl restart 13.5-20.0 s) + 8 s Trial B (no-cue control) = 28 s total (~1.7x faster per gen than 48 s,
giving ~90-95 gens x POP=128 per GPU in 2 hours), then validates untruncated on the FULL 24 s H1.2 protocol
+ unseen varied cue timing + dt/2 + h/2 + all controls/ablations via validate_h31_campaign.py --phase B.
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
from train_h31_swim_stage1b import save_atomic, window_wave_metrics


def make_compact_h12_worlds() -> tuple[ChemicalBathSchedule, ChemicalBathSchedule]:
    """20 s Trial A (Start -> Sustain -> Stop/Rest -> Restart) + 8 s Trial B (No-Cue)."""

    world_a = ChemicalBathSchedule(
        times_s=jnp.array([0.0, 2.5, 9.5, 12.0, 13.5], dtype=jnp.float64),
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
        times_s=jnp.array([0.0, 8.0], dtype=jnp.float64),
        concentration_um=jnp.array([[0.0, 0.0, 50000.0], [0.0, 0.0, 50000.0]], dtype=jnp.float64),
    )
    return world_a, world_b


def _multi_lag_wave_fwd(angles: jnp.ndarray, i0: int, i1: int, sample_dt: float) -> jnp.ndarray:
    """Mean forward head->tail lag-correlation asymmetry across physiological lags (0.10 s, 0.16 s, 0.22 s)."""

    a = angles[i0:i1]
    a_ac = a - jnp.mean(a, axis=0, keepdims=True)
    ant = jnp.mean(a_ac[:, 7:10], axis=1)
    mid = jnp.mean(a_ac[:, 3:6], axis=1)
    post = jnp.mean(a_ac[:, 0:3], axis=1)

    def _lc(x, y, k):
        x0, y1 = x[:-k], y[k:]
        return jnp.sum(x0 * y1) / jnp.sqrt(jnp.sum(x0 * x0) * jnp.sum(y1 * y1) + 1e-10)

    scores = []
    for lag_s in (0.10, 0.16, 0.22):
        k = max(1, int(round(lag_s / sample_dt)))
        s1 = _lc(ant, mid, k) - _lc(mid, ant, k)
        s2 = _lc(mid, post, k) - _lc(post, mid, k)
        scores.append(0.5 * (s1 + s2))
    return jnp.max(jnp.stack(scores))


def _propulsion_wave_window_loss(
    m: dict[str, jnp.ndarray],
    wave_multi: jnp.ndarray,
    duration_s: float,
) -> jnp.ndarray:
    """Physical full-stroke liquid swimming loss: lifts max_rng cap to 1.55 rad (2*0.833=1.67 rad ceiling)."""

    target_cyc = 1.75 * duration_s
    max_cyc = 2.6 * duration_s
    cyc_scale = 0.45 * duration_s

    # Full physical liquid stroke: Lighthill water speed scales as f * A^2 (synthetic 1.5 Hz ceiling = 0.117 BL/s at rng=1.09 rad)
    amp_short = (
        (jnp.maximum(0.0, 0.60 - m["tail_rng"]) / 0.20) ** 2
        + (jnp.maximum(0.0, 0.80 - m["mid_rng"]) / 0.25) ** 2
        + (jnp.maximum(0.0, 0.65 - m["head_rng"]) / 0.20) ** 2
    )
    amp_over = (jnp.maximum(0.0, m["max_rng"] - 1.55) / 0.12) ** 2
    muscle_stroke = (jnp.maximum(0.0, 0.34 - m["dv_ac"]) / 0.12) ** 2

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
    lock_scale = 0.35 * duration_s
    freq_lock = ((m["head_cyc"] - m["mid_cyc"]) / lock_scale) ** 2 + ((m["mid_cyc"] - m["tail_cyc"]) / lock_scale) ** 2

    # Realistic liquid water ceiling at 1.5-2.0 Hz is +0.11-0.14 BL/s with wave_multi ~ 1.3-1.5
    wave_pen = (jnp.maximum(0.0, 1.15 - wave_multi) / 0.35) ** 2
    spd_short = (jnp.maximum(0.0, 0.12 - m["fwd_bl_s"]) / 0.03) ** 2
    back_pen = (jnp.maximum(0.0, -m["fwd_bl_s"]) / 0.015) ** 2
    fwd_linear = -60.0 * jnp.clip(m["fwd_bl_s"], -0.05, 0.16)

    amp_gate = jnp.tanh(m["min_reg_rng"] / 0.08) * jnp.tanh(m["min_cyc"] / (0.4 * duration_s))
    eff_band = m["band_frac"] * amp_gate
    freq_pen = amp_gate * ((m["dom_freq"] - 1.75) / 0.45) ** 2 + ((1.0 - eff_band) / 0.28) ** 2

    return (
        0.9 * amp_short
        + amp_over
        + 1.2 * muscle_stroke
        + 0.9 * cyc_low
        + 2.0 * cyc_high
        + 1.3 * freq_lock
        + 3.5 * wave_pen
        + 3.5 * spd_short
        + 4.0 * back_pen
        + fwd_linear
        + 1.8 * freq_pen
    )


def score_s2_propulsion_jax(
    z: jnp.ndarray,
    assets: WormStaticAssets,
    priors,
    world_a: ChemicalBathSchedule,
    world_b: ChemicalBathSchedule,
    *,
    dt_s: float = 0.004,
    n_steps_a: int = 5000,
    n_steps_b: int = 2000,
    brain_substeps: int = 20,
    stride: int = 5,
):
    """Score one z [63] on compact 20 s H1.2 Trial A + 8 s No-Cue Trial B with heavy propulsion/wave focus."""

    vals = decode_circuit_z(z, priors)
    ang_a, pos_a, head_a, cv_a, hv_a, dv_a = rollout_h31_worm(
        vals, assets, world_a, dt_s=dt_s, n_steps=n_steps_a, brain_substeps=brain_substeps,
        stride=stride, return_diagnostics=True,
    )
    ang_b, pos_b, head_b, cv_b, hv_b, dv_b = rollout_h31_worm(
        vals, assets, world_b, dt_s=dt_s, n_steps=n_steps_b, brain_substeps=brain_substeps,
        stride=stride, return_diagnostics=True,
    )
    sample_dt = dt_s * stride
    ix = lambda s: int(round(s / sample_dt))
    m_rest0 = window_wave_metrics(ang_a, pos_a, head_a, cv_a, hv_a, dv_a, ix(0.8), ix(2.5), sample_dt)
    m_swim1 = window_wave_metrics(ang_a, pos_a, head_a, cv_a, hv_a, dv_a, ix(4.0), ix(9.5), sample_dt)
    m_stop = window_wave_metrics(ang_a, pos_a, head_a, cv_a, hv_a, dv_a, ix(11.5), ix(13.5), sample_dt)
    m_swim2 = window_wave_metrics(ang_a, pos_a, head_a, cv_a, hv_a, dv_a, ix(15.0), ix(20.0), sample_dt)
    m_nocue = window_wave_metrics(ang_b, pos_b, head_b, cv_b, hv_b, dv_b, ix(2.0), ix(8.0), sample_dt)

    w1 = _multi_lag_wave_fwd(ang_a, ix(4.0), ix(9.5), sample_dt)
    w2 = _multi_lag_wave_fwd(ang_a, ix(15.0), ix(20.0), sample_dt)

    # Preserve quiet rest & no-cue AND tighten stop_rng below 0.015 rad
    def _quiet_pen(m, tol=0.008):
        r_ex = jnp.maximum(0.0, m["max_rng"] - tol) / 0.02
        v_ex = jnp.maximum(0.0, jnp.abs(m["fwd_bl_s"]) - 0.006) / 0.02
        return 18.0 * jnp.tanh((r_ex * r_ex) / 18.0) + 12.0 * jnp.tanh((v_ex * v_ex) / 12.0)

    quiet_loss = 1.2 * _quiet_pen(m_rest0) + 2.2 * _quiet_pen(m_stop, tol=0.008) + 1.8 * _quiet_pen(m_nocue)
    swim_loss = _propulsion_wave_window_loss(m_swim1, w1, 5.5) + _propulsion_wave_window_loss(m_swim2, w2, 5.0)
    prior_pen = 0.01 * 0.5 * jnp.sum(z * z)
    total = quiet_loss + swim_loss + prior_pen

    finite_ok = jnp.isfinite(total) & jnp.all(jnp.isfinite(ang_a)) & jnp.all(jnp.isfinite(ang_b))
    total = jnp.where(finite_ok, total, 1e5)

    def _active_ok(m, dur):
        lock_err = jnp.maximum(jnp.abs(m["head_cyc"] - m["mid_cyc"]), jnp.abs(m["mid_cyc"] - m["tail_cyc"]))
        return (
            (m["min_reg_rng"] >= 0.25)
            & (m["min_cyc"] >= 0.7 * dur)
            & (m["head_cyc"] <= 2.7 * dur)
            & (m["tail_cyc"] <= 2.7 * dur)
            & (lock_err <= 0.65 * dur)
            & (m["max_rng"] <= 1.60)
            & (m["dom_freq"] >= 0.8)
            & (m["dom_freq"] <= 2.5)
            & (m["band_frac"] >= 0.35)
            & (m["fwd_bl_s"] >= 0.05)
        )

    passed = (
        finite_ok
        & (m_rest0["max_rng"] < 0.02)
        & (m_stop["max_rng"] < 0.02)
        & (m_nocue["max_rng"] < 0.02)
        & _active_ok(m_swim1, 5.5)
        & _active_ok(m_swim2, 5.0)
    )
    out = {
        "loss": total,
        "passed": passed.astype(jnp.float64),
        "quiet_loss": quiet_loss,
        "swim_loss": swim_loss,
        "rest0_rng": m_rest0["max_rng"],
        "stop_rng": m_stop["max_rng"],
        "nocue_rng": m_nocue["max_rng"],
        "swim1_min_rng": m_swim1["min_reg_rng"],
        "swim1_cyc": m_swim1["min_cyc"],
        "swim1_wave": w1,
        "swim1_fwd": m_swim1["fwd_bl_s"],
        "swim1_freq": m_swim1["dom_freq"],
        "swim1_band": m_swim1["band_frac"],
        "swim2_min_rng": m_swim2["min_reg_rng"],
        "swim2_cyc": m_swim2["min_cyc"],
        "swim2_wave": w2,
        "swim2_fwd": m_swim2["fwd_bl_s"],
        "prior_pen": prior_pen,
    }
    return total, out


def unlock_wave_params(x0: np.ndarray, priors) -> np.ndarray:
    """Preserve S2's sensory/interneuron/command switching while unlocking corner-pinned wave/proprio params."""

    x = x0.copy()
    idx = {p.name: i for i, p in enumerate(priors)}
    # Nudge the 6 wave-propagation params out of their +/-3.3 corners without touching sensory/command routing
    overrides = {
        "b_bend_gain_DB_nS": 0.6,
        "b_bend_gain_VB_nS": 0.6,
        "b_bend_tau_s": 0.0,
        "smdd_bend_gain_nS": 0.5,
        "smdv_bend_gain_nS": 0.5,
        "chem_D_to_B": 0.0,
        "gap_AVB_B": 1.4,
    }
    for nm, val in overrides.items():
        x[idx[nm]] = val
    return x


def boost_stroke_params(x0: np.ndarray, priors) -> np.ndarray:
    """Keep W1-exact sensory H1.2 switching intact while nudging NMJ/proprio stroke deeper toward full liquid bend."""

    x = x0.copy()
    idx = {p.name: i for i, p in enumerate(priors)}
    for nm, delta in (
        ("nmj_gain_DB", +0.8),
        ("nmj_gain_VB", +0.8),
        ("nmj_gain_DD", +0.5),
        ("nmj_gain_VD", +0.5),
        ("nmj_gain_RMDD", +0.6),
        ("nmj_gain_RMDV", +0.6),
        ("b_bend_gain_DB_nS", +0.8),
        ("b_bend_gain_VB_nS", +0.8),
    ):
        x[idx[nm]] = float(np.clip(x[idx[nm]] + delta, -3.2, 3.2))
    return x


def main() -> None:
    import cma

    ap = argparse.ArgumentParser()
    ap.add_argument("--init-from", required=True, help="Parent H1.2 checkpoint JSON to warm-start from")
    ap.add_argument("--init-mode", choices=("exact", "unlock_wave", "boost_stroke"), default="exact")
    ap.add_argument("--popsize", type=int, default=128)
    ap.add_argument("--gens", type=int, default=20000)
    ap.add_argument("--train-seconds", type=float, default=7200.0)
    ap.add_argument("--sigma0", type=float, default=0.50)
    ap.add_argument("--seed", type=int, default=41)
    ap.add_argument("--dt-s", type=float, default=0.004)
    ap.add_argument("--n-steps-a", type=int, default=5000)
    ap.add_argument("--n-steps-b", type=int, default=2000)
    ap.add_argument("--brain-substeps", type=int, default=20)
    ap.add_argument("--stride", type=int, default=5)
    ap.add_argument("--keep", type=int, default=50)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    os.makedirs(a.out, exist_ok=True)
    d_init = json.load(open(a.init_from))
    x_s2 = np.asarray(d_init["candidates"][0]["z"], dtype=np.float64)
    core_fit = d_init["core_fit"]
    core_index = int(d_init.get("core_index", 0))

    d_core = json.load(open(core_fit))
    sample = sample_from_fit(d_core, core_index)
    base_net, bridge_meta = build_h31_network_from_core_sample(sample, H31NetworkConfig())
    assets = build_worm_static_assets(base_net)
    priors = circuit_priors()
    assert len(x_s2) == len(priors)

    if a.init_mode == "exact":
        x_start = x_s2.copy()
    elif a.init_mode == "unlock_wave":
        x_start = unlock_wave_params(x_s2, priors)
    else:
        x_start = boost_stroke_params(x_s2, priors)
    world_a, world_b = make_compact_h12_worlds()

    print(
        f"S2->Propulsion H1.2 trainer | init_mode={a.init_mode} | device={jax.devices()[0]} | "
        f"init={a.init_from} | 63 free circuit params | popsize={a.popsize} "
        f"steps={a.n_steps_a}+{a.n_steps_b} train_s={a.train_seconds:.0f}",
        flush=True,
    )

    @jax.jit
    def eval_batch(z_batch: jnp.ndarray):
        return jax.vmap(
            lambda z: score_s2_propulsion_jax(
                z, assets, priors, world_a, world_b,
                dt_s=a.dt_s, n_steps_a=a.n_steps_a, n_steps_b=a.n_steps_b,
                brain_substeps=a.brain_substeps, stride=a.stride,
            )
        )(z_batch)

    t0 = time.time()
    # Evaluate both x_s2 and x_start on warmup
    probe = np.repeat(x_start[None, :], a.popsize, axis=0)
    probe[0] = x_s2
    l0_b, m0_b = eval_batch(jnp.asarray(probe, dtype=jnp.float64))
    jax.block_until_ready(l0_b)
    m_s2 = {k: round(float(np.asarray(m0_b[k])[0]), 4) for k in ("loss", "rest0_rng", "stop_rng", "nocue_rng", "swim1_wave", "swim1_fwd", "swim1_band", "swim2_fwd")}
    m_st = {k: round(float(np.asarray(m0_b[k])[1]), 4) for k in ("loss", "rest0_rng", "stop_rng", "nocue_rng", "swim1_wave", "swim1_fwd", "swim1_band", "swim2_fwd")}
    print(f"JIT compiled in {time.time() - t0:.1f}s | S2 baseline: {m_s2} | start({a.init_mode}): {m_st}", flush=True)

    rng = np.random.default_rng(a.seed)
    restarts = 0
    best_pool: list[tuple[float, list[float], dict[str, float]]] = [
        (float(np.asarray(l0_b)[0]), [float(v) for v in x_s2], {k: float(np.asarray(m0_b[k])[0]) for k in m0_b})
    ]
    out_path = os.path.join(a.out, f"s2_prop_{a.init_mode}_seed{a.seed}.json")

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

    es = _new_es(x_start, a.sigma0, 0)
    gens_done = 0

    for g in range(a.gens):
        if es.stop():
            restarts += 1
            best_z = np.asarray(best_pool[0][1], dtype=np.float64)
            center = np.clip(best_z + rng.normal(0.0, 0.35, size=len(priors)), -3.0, 3.0)
            es = _new_es(center, a.sigma0, restarts)
            print(f"gen {g}: CMA-ES warm restart #{restarts}", flush=True)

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
                "loss", "passed", "rest0_rng", "stop_rng", "nocue_rng",
                "swim1_min_rng", "swim1_cyc", "swim1_wave", "swim1_fwd",
                "swim1_freq", "swim1_band", "swim2_wave", "swim2_fwd",
            )
        }
        print(f"gen {g} (r{restarts}) best {b_loss:.2f} {disp} t {elapsed:.0f}s", flush=True)

        if g % 5 == 0 or g == a.gens - 1 or (a.train_seconds > 0 and elapsed >= a.train_seconds):
            # Store compatible schema for validate_h31_campaign.py --phase B (full 24 s H1.2 + varied timing validation!)
            payload = {
                "stage": "H3.1_s2_propulsion_h12",
                "control_mode": "sensory",
                "init_mode": a.init_mode,
                "init_from": a.init_from,
                "drive_mode": "avb_rib",
                "avb_pA": 10.0,
                "rib_pA": 5.0,
                "core_fit": core_fit,
                "core_index": core_index,
                "bridge_meta": bridge_meta,
                "config": {
                    "dt_s": a.dt_s,
                    "n_steps": 6000,  # full 24 s validation horizon for validate_h31_campaign.py --phase B
                    "train_n_steps_a": a.n_steps_a,
                    "train_n_steps_b": a.n_steps_b,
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
