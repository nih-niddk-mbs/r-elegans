"""GPU-batched CMA-ES trainer: Unified Multi-Skill Single-Brain H3.1 Worm (0 pA motor/command).

Tests whether ONE single set of circuit weights on the 100% frozen H3.1 CORE-seed1 302-neuron brain
(no neuromodulatory context switching!) can jointly execute:
  - mode=forage_escape (72/72 free): MOV-01 + CHE-02/MOV-03 2D benzaldehyde chemotaxis (pure 0 pA)
                                     + MOV-02 + CHE-04 250 mM NaCl aversive escape reversal (pure 0 pA!).
  - mode=forage_omega  (68/68 free): MOV-01 + CHE-02/MOV-03 2D benzaldehyde chemotaxis (pure 0 pA)
                                     + MOV-04 RIVL/R-triggered Omega Turn / Deep Reorientation (+120 deg+).

Warm-starts from our promoted C12/U1 chemotaxis champion (and splices E2's 4 A-class params for forage_escape).
All 194 CORE-seed1 single-cell params, Bridge v3, 2,921 Fenyves signed edges, Wang 2024 NMJ signs,
bias_pA = 0.0, and SI Lighthill agar body mechanics remain 100% frozen.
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
    circuit_priors_chemotaxis_awc,
    circuit_priors_unified,
    decode_circuit_z,
    rollout_h31_worm,
)
from r_elegans.brain.conductance_network_h31 import H31NetworkConfig, build_h31_network_from_core_sample
from train_h31_chemotaxis_2d import make_chemotaxis_worlds, score_chemotaxis_2d_jax
from train_h31_omega_turn import _turn_metrics, make_omega_worlds, make_riv_schedule
from train_h31_realistic_agar import window_bio_agar_metrics
from train_h31_swim_stage1b import save_atomic


def make_nacl_escape_single_world() -> ChemicalBathSchedule:
    """12 s pure 0 pA high-NaCl escape probe: 0-1.5s neutral (50 mM) | 1.5-8.5s 250 mM NaCl | 8.5-12s neutral stop."""

    neutral = [0.0, 0.0, 50000.0]
    aversive = [0.0, 0.0, 250000.0]
    return ChemicalBathSchedule(
        times_s=jnp.asarray([0.0, 1.5, 8.5], dtype=jnp.float64),
        concentration_um=jnp.asarray([neutral, aversive, neutral], dtype=jnp.float64),
    )


def score_unified_jax(
    z: jnp.ndarray,
    assets: WormStaticAssets,
    priors,
    w_left,
    w_right,
    w_flat,
    w_zero,
    *,
    mode: str,
    w_extra=None,
    sched_riv: jnp.ndarray | None = None,
    src_x_mm: float = 2.6,
    src_y_mm: float = 1.6,
    chemo_tonic_min: float = 0.50,
    dt_s: float = 0.004,
    n_steps_chemo: int = 3750,
    n_steps_zero: int = 1500,
    n_steps_extra: int = 3000,
    brain_substeps: int = 20,
    stride: int = 5,
    chemo_weight: float = 1.0,
    extra_weight: float = 1.0,
):
    """Jointly score 2D benzaldehyde chemotaxis + either high-NaCl escape reversal or RIVL/R omega turn."""

    l_chemo, m_chemo = score_chemotaxis_2d_jax(
        z, assets, priors, w_left, w_right, w_flat, w_zero,
        src_x_mm=src_x_mm, src_y_mm=src_y_mm, chemo_tonic_min=chemo_tonic_min,
        enable_ria_compartments=True, enable_awc_steering=True,
        smooth_penalty=True, steer_priority=True, sym_balance=True,
        dt_s=dt_s, n_steps=n_steps_chemo, n_steps_zero=n_steps_zero,
        brain_substeps=brain_substeps, stride=stride,
    )

    vals = decode_circuit_z(z, priors)
    sample_dt = dt_s * stride
    ix = lambda s: int(round(s / sample_dt))

    if mode == "forage_escape":
        a_r, p_r, h_r, c_r, hv_r, dv_r = rollout_h31_worm(
            vals, assets, w_extra, dt_s=dt_s, n_steps=n_steps_extra, brain_substeps=brain_substeps,
            enable_a_proprio=True, decouple_avb_gap=True,
            enable_ria_compartments=True, enable_awc_steering=True,
            stride=stride, return_diagnostics=True, chemo_tonic_min=chemo_tonic_min,
        )
        m_rest = window_bio_agar_metrics(a_r, p_r, h_r, c_r, hv_r, dv_r, ix(0.5), ix(1.4), sample_dt, f_lo=0.40, f_hi=1.80)
        m_rev = window_bio_agar_metrics(a_r, p_r, h_r, c_r, hv_r, dv_r, ix(4.0), ix(8.5), sample_dt, f_lo=0.40, f_hi=1.80)
        m_stop = window_bio_agar_metrics(a_r, p_r, h_r, c_r, hv_r, dv_r, ix(9.5), int(a_r.shape[0]), sample_dt, f_lo=0.40, f_hi=1.80)
        l_extra = (
            35.0 * jnp.tanh(jnp.maximum(0.0, m_rest["max_rng"] - 0.02) / 0.18)
            + 45.0 * jnp.tanh(jnp.maximum(0.0, m_stop["max_rng"] - 0.02) / 0.18)
            + 26.0 * (jnp.maximum(0.0, -m_rev["fwd_bl_s"] - 0.35) / 0.15) ** 2
            + 38.0 * (jnp.maximum(0.0, 0.20 - (-m_rev["fwd_bl_s"])) / 0.12) ** 2
            - 28.0 * jnp.clip(-m_rev["fwd_bl_s"], -0.1, 0.38)
            + 28.0 * (jnp.maximum(0.0, 0.65 - (-m_rev["adj_wquad"])) / 0.30) ** 2
            + 16.0 * (jnp.maximum(0.0, 0.22 - m_rev["min_reg_brms"]) / 0.12) ** 2
        )
        extra_out = {
            "rev_fwd": m_rev["fwd_bl_s"],
            "rev_wquad": m_rev["adj_wquad"],
            "rev_brms": m_rev["min_reg_brms"],
            "rev_stop": m_stop["max_rng"],
            "rev_rest": m_rest["max_rng"],
        }
        extra_ok = (m_rev["fwd_bl_s"] <= -0.15) & (m_rev["adj_wquad"] <= -0.40) & (m_stop["max_rng"] < 0.03)
    elif mode == "forage_omega":
        a_o, p_o, h_o, c_o, hv_o, dv_o = rollout_h31_worm(
            vals, assets, w_extra, dt_s=dt_s, n_steps=n_steps_extra, brain_substeps=brain_substeps,
            injected_schedule_pA=sched_riv, enable_ria_compartments=True, enable_awc_steering=True,
            stride=stride, return_diagnostics=True, chemo_tonic_min=chemo_tonic_min,
        )
        tm = _turn_metrics(a_o, p_o, h_o, sample_dt, t_on_s=3.0, t_off_s=5.0)
        m_post = window_bio_agar_metrics(a_o, p_o, h_o, c_o, hv_o, dv_o, ix(7.5), int(a_o.shape[0]), sample_dt, f_lo=0.35, f_hi=1.40)
        dh_clamped = jnp.minimum(tm["d_head_abs"], 3.4)
        l_extra = (
            26.0 * (jnp.maximum(0.0, 0.90 - tm["peak_head_rad"]) / 0.40) ** 2
            + 38.0 * (jnp.maximum(0.0, 2.20 - tm["d_head_abs"]) / 0.80) ** 2
            - 20.0 * dh_clamped
            + 26.0 * (jnp.maximum(0.0, tm["dir_cos"] + 0.30) / 0.65) ** 2
            + 16.0 * (jnp.maximum(0.0, 0.12 - m_post["fwd_bl_s"]) / 0.08) ** 2
            + 12.0 * (jnp.maximum(0.0, 0.40 - m_post["adj_wquad"]) / 0.25) ** 2
        )
        extra_out = {
            "omega_deg": tm["d_head_abs"] * (180.0 / jnp.pi),
            "omega_head_rad": tm["peak_head_rad"],
            "omega_dir_cos": tm["dir_cos"],
            "omega_post_fwd": m_post["fwd_bl_s"],
        }
        extra_ok = (tm["d_head_abs"] >= 2.09) & (tm["dir_cos"] <= -0.25) & (m_post["fwd_bl_s"] >= 0.10)
    else:
        raise ValueError(f"Unknown mode: {mode!r}")

    total = chemo_weight * l_chemo + extra_weight * l_extra
    finite_ok = jnp.isfinite(total)
    total = jnp.where(finite_ok, total, 1e5)

    out = dict(m_chemo)
    out.update(extra_out)
    out["loss"] = total
    out["loss_chemo"] = l_chemo
    out["loss_extra"] = l_extra
    out["passed"] = (finite_ok & (m_chemo["passed"] > 0.5) & extra_ok).astype(jnp.float64)
    return total, out


def main() -> None:
    import cma

    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=("forage_escape", "forage_omega"), required=True)
    ap.add_argument("--init-from", required=True, help="Qualified 68-D chemotaxis parent (e.g. C12 or U1)")
    ap.add_argument("--splice-rev-from", default=None, help="67-D rev_sensory parent (e.g. E2) to initialize 4 A-class params for forage_escape")
    ap.add_argument("--core-fit", default=None)
    ap.add_argument("--core-index", type=int, default=0)
    ap.add_argument("--src-x-mm", type=float, default=2.6)
    ap.add_argument("--src-y-mm", type=float, default=1.6)
    ap.add_argument("--peak-um", type=float, default=4.0)
    ap.add_argument("--width-mm", type=float, default=1.8)
    ap.add_argument("--chemo-tonic-min", type=float, default=0.50)
    ap.add_argument("--chemo-weight", type=float, default=1.0)
    ap.add_argument("--extra-weight", type=float, default=1.0)
    ap.add_argument("--popsize", type=int, default=128)
    ap.add_argument("--gens", type=int, default=20000)
    ap.add_argument("--train-seconds", type=float, default=36000.0)
    ap.add_argument("--sigma0", type=float, default=0.18)
    ap.add_argument("--seed", type=int, default=232)
    ap.add_argument("--dt-s", type=float, default=0.004)
    ap.add_argument("--n-steps-chemo", type=int, default=3750)
    ap.add_argument("--n-steps-zero", type=int, default=1500)
    ap.add_argument("--n-steps-extra", type=int, default=3000)
    ap.add_argument("--brain-substeps", type=int, default=20)
    ap.add_argument("--stride", type=int, default=5)
    ap.add_argument("--keep", type=int, default=50)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    os.makedirs(a.out, exist_ok=True)
    priors = circuit_priors_unified() if a.mode == "forage_escape" else circuit_priors_chemotaxis_awc()
    d_init = json.load(open(a.init_from))
    z_init = np.asarray(d_init["candidates"][0]["z"], dtype=np.float64)
    x0 = np.zeros(len(priors), dtype=np.float64)
    x0[: min(len(z_init), len(priors))] = z_init[: min(len(z_init), len(priors))]
    if a.mode == "forage_escape" and a.splice_rev_from is not None:
        d_rev = json.load(open(a.splice_rev_from))
        z_rev = np.asarray(d_rev["candidates"][0]["z"], dtype=np.float64)
        # Copy E2's 4 A-class reversal params (63..66 in 67-D -> 68..71 in 72-D)
        x0[68:72] = z_rev[63:67]
    x0 = np.clip(x0, -3.45, 3.45)

    core_fit = a.core_fit or d_init["core_fit"]
    core_index = int(d_init.get("core_index", a.core_index))
    d_core = json.load(open(core_fit))
    sample = sample_from_fit(d_core, core_index)
    base_net, bridge_meta = build_h31_network_from_core_sample(sample, H31NetworkConfig())
    assets = build_worm_static_assets(base_net, medium="agar", proprio_mode="boyle2012")
    w_left, w_right, w_flat, w_zero = make_chemotaxis_worlds(
        a.src_x_mm, a.src_y_mm, a.peak_um, a.width_mm, plume_mode="awc_benzaldehyde", awc_pre_adapted=True
    )
    sample_dt = a.dt_s * a.stride
    if a.mode == "forage_escape":
        w_extra = make_nacl_escape_single_world()
        sched_riv = None
        extra_disp = ("rev_fwd", "rev_wquad", "rev_stop")
    else:
        w_extra, _ = make_omega_worlds(5.0)
        sched_riv = make_riv_schedule(a.n_steps_extra // a.stride, sample_dt, t_on_s=3.0, t_off_s=5.0, riv_pA=20.0)
        extra_disp = ("omega_deg", "omega_dir_cos", "omega_post_fwd")

    print(
        f"Unified H3.1 Worm trainer | mode={a.mode} | init={os.path.basename(a.init_from)} | "
        f"{len(priors)}/{len(priors)} free (0 frozen) | device={jax.devices()[0]} | "
        f"popsize={a.popsize} sigma0={a.sigma0} train_s={a.train_seconds:.0f}",
        flush=True,
    )

    @jax.jit
    def eval_batch(z_batch: jnp.ndarray):
        return jax.vmap(
            lambda z: score_unified_jax(
                z, assets, priors, w_left, w_right, w_flat, w_zero,
                mode=a.mode, w_extra=w_extra, sched_riv=sched_riv,
                src_x_mm=a.src_x_mm, src_y_mm=a.src_y_mm, chemo_tonic_min=a.chemo_tonic_min,
                dt_s=a.dt_s, n_steps_chemo=a.n_steps_chemo, n_steps_zero=a.n_steps_zero,
                n_steps_extra=a.n_steps_extra, brain_substeps=a.brain_substeps, stride=a.stride,
                chemo_weight=a.chemo_weight, extra_weight=a.extra_weight,
            )
        )(z_batch)

    t0 = time.time()
    probe = np.repeat(x0[None, :], a.popsize, axis=0)
    l0_b, m0_b = eval_batch(jnp.asarray(probe, dtype=jnp.float64))
    jax.block_until_ready(l0_b)
    disp_keys = ("loss", "passed", "zero_rng", "ci_L", "ci_R", "lat_L_mm", "lat_R_mm", "lat_sep_mm", "flat_y_mm") + extra_disp
    m0_disp = {k: round(float(np.asarray(m0_b[k])[0]), 4) for k in disp_keys}
    print(f"JIT compiled in {time.time() - t0:.1f}s | init baseline: {m0_disp}", flush=True)

    rng = np.random.default_rng(a.seed)
    restarts = 0
    best_pool: list[tuple[float, list[float], dict[str, float]]] = [
        (float(np.asarray(l0_b)[0]), [float(v) for v in x0], {k: float(np.asarray(m0_b[k])[0]) for k in m0_b})
    ]
    out_path = os.path.join(a.out, f"unified_{a.mode}_seed{a.seed}.json")

    def _new_es(center, sigma, s_idx):
        return cma.CMAEvolutionStrategy(
            center, sigma,
            {"popsize": a.popsize, "seed": a.seed + 10007 * s_idx, "bounds": [-3.5, 3.5], "verb_disp": 0, "verb_log": 0},
        )

    es = _new_es(x0, a.sigma0, 0)
    gens_done = 0

    for g in range(a.gens):
        if es.stop():
            restarts += 1
            best_z = np.asarray(best_pool[0][1], dtype=np.float64)
            center = np.clip(best_z + rng.normal(0.0, 0.20, size=len(priors)), -3.0, 3.0)
            es = _new_es(center, a.sigma0, restarts)
            print(f"gen {g}: CMA-ES warm restart #{restarts}", flush=True)

        xs = np.asarray(es.ask(), dtype=np.float64)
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
        disp = {k: round(b_m[k], 4) for k in disp_keys}
        print(f"gen {g} (r{restarts}) best {b_loss:.2f} {disp} t {elapsed:.0f}s", flush=True)

        if g % 5 == 0 or g == a.gens - 1 or (a.train_seconds > 0 and elapsed >= a.train_seconds):
            payload = {
                "stage": f"H3.1_unified_{a.mode}",
                "mode": a.mode,
                "control_mode": "sensory" if a.mode == "forage_escape" else "sensory_plus_riv",
                "medium": "agar",
                "proprio_mode": "boyle2012",
                "plume_mode": "awc_benzaldehyde",
                "enable_ria_compartments": True,
                "enable_awc_steering": True,
                "smooth_penalty": True,
                "steer_priority": True,
                "sym_balance": True,
                "chemo_tonic_min": a.chemo_tonic_min,
                "init_from": a.init_from,
                "splice_rev_from": a.splice_rev_from,
                "free_params": [p.name for p in priors],
                "frozen_params": [],
                "freeze_reason": None,
                "arena": {"src_x_mm": a.src_x_mm, "src_y_mm": a.src_y_mm, "peak_um": a.peak_um, "width_mm": a.width_mm},
                "core_fit": core_fit,
                "core_index": core_index,
                "bridge_meta": bridge_meta,
                "config": {
                    "dt_s": a.dt_s,
                    "train_n_steps_chemo": a.n_steps_chemo,
                    "train_n_steps_zero": a.n_steps_zero,
                    "train_n_steps_extra": a.n_steps_extra,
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
            print(
                f"reached train_seconds={a.train_seconds:.0f}s cleanly after generation {gens_done} (restarts={restarts})",
                flush=True,
            )
            break


if __name__ == "__main__":
    main()
