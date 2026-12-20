"""GPU-batched CMA-ES trainer: MOV-04 Omega Turn / Deep Reorientation via RIVL/R -> SMDVL/R.

Warm-starts from our qualified 0.80 Hz pure-chemosensory SI agar crawler R2-head_active (bio_agar_head_active_seed112.json)
and triggers canonical Gray et al. (2005) Omega Turns by delivering a brief receptor/interneuron command pulse ONLY to
RIVL/R (Cook 2019: RIVL/R -> SMDVL/R, c=5 [s=+1], g=10; 0 pA injected to all motor neurons and command neurons!):
  1. OMEGA    (14 s): uniform 5.0 uM diacetyl bath + 2.0 s RIVL/R pulse (+20 pA at 4.0-6.0 s)
                      -> pre-turn forward crawl, deep head bend (|head_bend| >= 1.15 rad), >= 120 deg reorientation,
                         and recovered forward escape crawl traveling back toward the new heading (cos(dH) < 0).
  2. STRAIGHT (14 s): identical uniform 5.0 uM diacetyl bath, RIVL/R = 0 pA
                      -> must crawl straight forward (|dH| <= 0.40 rad), proving causal RIV trigger.
  3. ZERO     ( 6 s): 0 uM diacetyl, RIVL/R = 0 pA
                      -> must stay dead silent (< 0.02 rad), preserving H1.2 sensory gating.

All 194 H3.1 CORE single-cell params, Bridge v3, all 2,921 Fenyves signed edges, Wang 2024 NMJ signs,
bias_pA = 0.0, and SI Lighthill agar body mechanics remain 100% frozen. All 63 circuit params float freely (0 fixed).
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
from r_elegans.body.embodied_sensory import ChemicalWorld
from r_elegans.body.h31_worm import (
    WormStaticAssets,
    build_worm_static_assets,
    circuit_priors,
    decode_circuit_z,
    rollout_h31_worm,
)
from r_elegans.brain.conductance_network_h31 import H31NetworkConfig, build_h31_network_from_core_sample
from r_elegans.model import load_builtin_model
from train_h31_realistic_agar import window_bio_agar_metrics
from train_h31_swim_stage1b import save_atomic


def riv_indices() -> tuple[int, int]:
    """Neuron indices of canonical omega-turn interneurons RIVL, RIVR in the 302-neuron model."""

    ids = list(load_builtin_model().neuron_ids)
    return ids.index("RIVL"), ids.index("RIVR")


def make_omega_worlds(peak_um: float = 5.0) -> tuple[ChemicalWorld, ChemicalWorld]:
    """Uniform diacetyl bath (forward crawling carrier) and zero-odor silent control."""

    w_bath = ChemicalWorld(
        source_position_m=jnp.zeros((3, 2), dtype=jnp.float64),
        width_m=jnp.array([1.0, 1.0, 1.0], dtype=jnp.float64),
        background_um=jnp.array([0.0, 0.0, 50000.0], dtype=jnp.float64),
        peak_um=jnp.array([peak_um, 0.0, 0.0], dtype=jnp.float64),
        onset_s=jnp.array([0.2, 1e6, 1e6], dtype=jnp.float64),
        washout_s=jnp.array([1e6, 2e6, 2e6], dtype=jnp.float64),
    )
    w_zero = ChemicalWorld(
        source_position_m=jnp.zeros((3, 2), dtype=jnp.float64),
        width_m=jnp.array([1.0, 1.0, 1.0], dtype=jnp.float64),
        background_um=jnp.array([0.0, 0.0, 50000.0], dtype=jnp.float64),
        peak_um=jnp.array([0.0, 0.0, 0.0], dtype=jnp.float64),
        onset_s=jnp.array([1e6, 1e6, 1e6], dtype=jnp.float64),
        washout_s=jnp.array([2e6, 2e6, 2e6], dtype=jnp.float64),
    )
    return w_bath, w_zero


def make_riv_schedule(
    n_chunks: int,
    sample_dt: float,
    *,
    t_on_s: float = 4.0,
    t_off_s: float = 6.0,
    riv_pA: float = 20.0,
) -> jnp.ndarray:
    """[n_chunks, 302] schedule injecting a brief pulse exclusively into RIVL/R (0 pA everywhere else)."""

    il, ir = riv_indices()
    vec = jnp.zeros((302,), dtype=jnp.float64).at[il].set(riv_pA).at[ir].set(riv_pA)
    t = jnp.arange(n_chunks, dtype=jnp.float64) * sample_dt
    mask = ((t >= t_on_s) & (t < t_off_s)).astype(jnp.float64)[:, None]
    return mask * vec[None, :]


def _turn_metrics(
    angles: jnp.ndarray,
    pos: jnp.ndarray,
    head: jnp.ndarray,
    sample_dt: float,
    *,
    t_on_s: float = 4.0,
    t_off_s: float = 6.0,
) -> dict[str, jnp.ndarray]:
    """Compute geometric omega-turn metrics (peak head bend, net heading reorientation, pre/post direction dot)."""

    i_p0 = int(round(1.0 / sample_dt))
    i_p1 = int(round((t_on_s - 0.1) / sample_dt))
    i_t0 = int(round(t_on_s / sample_dt))
    i_t1 = int(round((t_off_s + 1.5) / sample_dt))
    i_r0 = int(round((t_off_s + 2.5) / sample_dt))

    # Mean anterior head curvature proxy (top 3 anterior joints)
    head_bend = jnp.mean(angles[i_t0:i_t1, -3:], axis=1)
    peak_head_rad = jnp.max(jnp.abs(head_bend))
    peak_body_rad = jnp.max(jnp.abs(angles[i_t0:i_t1, :]))

    # Reorientation angle: compare post-turn stable heading vs pre-turn heading
    h_pre = head[i_p1]
    h_post = jnp.mean(head[i_r0:])
    d_head_abs = jnp.abs(h_post - h_pre)
    d_head_signed = h_post - h_pre
    d_head_max = jnp.max(jnp.abs(head[i_t0:] - h_pre))

    # Velocity alignment between pre-turn and post-turn trajectories (negative = reversed direction!)
    v_pre = pos[i_p1] - pos[i_p0]
    v_post = pos[-1] - pos[i_r0]
    n_pre = jnp.sqrt(jnp.sum(v_pre * v_pre) + 1e-18)
    n_post = jnp.sqrt(jnp.sum(v_post * v_post) + 1e-18)
    dir_cos = jnp.sum(v_pre * v_post) / (n_pre * n_post)

    return {
        "peak_head_rad": peak_head_rad,
        "peak_body_rad": peak_body_rad,
        "d_head_abs": d_head_abs,
        "d_head_signed": d_head_signed,
        "d_head_max": d_head_max,
        "dir_cos": dir_cos,
        "pre_disp_mm": n_pre * 1e3,
        "post_disp_mm": n_post * 1e3,
    }


def score_omega_turn_jax(
    z: jnp.ndarray,
    assets: WormStaticAssets,
    priors,
    w_bath: ChemicalWorld,
    w_zero: ChemicalWorld,
    sched_riv: jnp.ndarray,
    *,
    t_on_s: float = 4.0,
    t_off_s: float = 6.0,
    chemo_tonic_min: float = 0.50,
    dt_s: float = 0.004,
    n_steps: int = 3500,
    n_steps_zero: int = 1500,
    brain_substeps: int = 20,
    stride: int = 5,
    strict_polish: bool = False,
):
    """Score one z [63] on OMEGA (RIV pulse), STRAIGHT (0 pA RIV), and ZERO (0 uM odor) rollouts."""

    vals = decode_circuit_z(z, priors)
    sample_dt = dt_s * stride

    def _roll(w, n_st, sched=None):
        return rollout_h31_worm(
            vals, assets, w, dt_s=dt_s, n_steps=n_st, brain_substeps=brain_substeps,
            injected_schedule_pA=sched, stride=stride, return_diagnostics=True,
            chemo_tonic_min=chemo_tonic_min,
        )

    a_o, p_o, h_o, c_o, hv_o, dv_o = _roll(w_bath, n_steps, sched_riv)
    a_s, p_s, h_s, c_s, hv_s, dv_s = _roll(w_bath, n_steps, None)
    a_z, p_z, h_z, c_z, hv_z, dv_z = _roll(w_zero, n_steps_zero, None)

    ix = lambda s: int(round(s / sample_dt))

    # 1. ZERO odor silence control
    m_z = window_bio_agar_metrics(a_z, p_z, h_z, c_z, hv_z, dv_z, ix(1.0), int(a_z.shape[0]), sample_dt, f_lo=0.35, f_hi=1.40)
    zero_rng = m_z["max_rng"]
    r_over = jnp.maximum(0.0, zero_rng - (0.006 if strict_polish else 0.008))
    zero_loss = (
        (60.0 if strict_polish else 45.0) * jnp.tanh(((r_over / 0.025) ** 2) / 10.0)
        + (85.0 if strict_polish else 65.0) * jnp.tanh(jnp.maximum(0.0, zero_rng - 0.015) / 0.20)
    )
    quiet_gate = 0.25 + 0.75 * jnp.exp(-jnp.maximum(0.0, zero_rng - 0.02) / 0.12)

    # 2. STRAIGHT no-RIV control (must crawl forward & straight)
    m_s = window_bio_agar_metrics(a_s, p_s, h_s, c_s, hv_s, dv_s, ix(1.5), int(a_s.shape[0]), sample_dt, f_lo=0.35, f_hi=1.40)
    straight_dh = jnp.abs(h_s[-1] - h_s[ix(1.5)])
    straight_fwd_w = 28.0 if strict_polish else 14.0
    straight_fwd_tgt = 0.18 if strict_polish else 0.15
    straight_loss = (
        22.0 * (jnp.maximum(0.0, straight_dh - 0.20) / 0.30) ** 2
        + straight_fwd_w * (jnp.maximum(0.0, straight_fwd_tgt - m_s["fwd_bl_s"]) / 0.08) ** 2
        + 12.0 * (jnp.maximum(0.0, 0.50 - m_s["adj_wquad"]) / 0.25) ** 2
        + 10.0 * (jnp.maximum(0.0, 0.25 - m_s["min_reg_brms"]) / 0.12) ** 2
        + 8.0 * (jnp.maximum(0.0, m_s["max_rng"] - 1.35) / 0.15) ** 2
        + 6.0 * (jnp.maximum(0.0, 0.55 - m_s["band_frac"]) / 0.25) ** 2
    )

    # 3. OMEGA turn rollout: pre-turn crawl -> deep head bend & >=135 deg reorientation -> post-turn escape crawl
    tm = _turn_metrics(a_o, p_o, h_o, sample_dt, t_on_s=t_on_s, t_off_s=t_off_s)
    m_pre = window_bio_agar_metrics(a_o, p_o, h_o, c_o, hv_o, dv_o, ix(1.0), ix(t_on_s - 0.1), sample_dt, f_lo=0.35, f_hi=1.40)
    m_post = window_bio_agar_metrics(a_o, p_o, h_o, c_o, hv_o, dv_o, ix(t_off_s + 2.5), int(a_o.shape[0]), sample_dt, f_lo=0.35, f_hi=1.40)

    # Target reorientation: 2.35 - 3.14 rad (135 - 180 deg) with strong head bend (1.0 - 1.6 rad) without exploding
    dh_clamped = jnp.minimum(tm["d_head_abs"], 3.4)
    omega_loss = (
        # Deep head bend during RIV pulse
        28.0 * (jnp.maximum(0.0, 1.15 - tm["peak_head_rad"]) / 0.45) ** 2
        + 10.0 * (jnp.maximum(0.0, tm["peak_body_rad"] - 2.3) / 0.40) ** 2
        # Large net reorientation (target 135-180 deg)
        + 40.0 * (jnp.maximum(0.0, 2.35 - tm["d_head_abs"]) / 0.80) ** 2
        + 12.0 * (jnp.maximum(0.0, tm["d_head_abs"] - 3.6) / 0.80) ** 2
        - 22.0 * quiet_gate * dh_clamped
        # Negative velocity alignment (actually crawls BACK in opposite direction after turn!)
        + 28.0 * (jnp.maximum(0.0, tm["dir_cos"] + 0.35) / 0.65) ** 2
        # Clean pre-turn and post-turn forward escape crawl
        + 10.0 * (jnp.maximum(0.0, 0.10 - m_pre["fwd_bl_s"]) / 0.08) ** 2
        + 14.0 * (jnp.maximum(0.0, 0.12 - m_post["fwd_bl_s"]) / 0.08) ** 2
        + 12.0 * (jnp.maximum(0.0, 0.45 - m_post["adj_wquad"]) / 0.25) ** 2
        + 8.0 * (jnp.maximum(0.0, 0.22 - m_post["min_reg_brms"]) / 0.12) ** 2
        # Prevent over-turning into endless spinning after RIV turns off
        + 10.0 * (jnp.maximum(0.0, jnp.abs(h_o[-1] - h_o[ix(t_off_s + 2.5)]) - 0.50) / 0.45) ** 2
    )

    prior_pen = 0.01 * 0.5 * jnp.sum(z * z)
    smooth_pen = 6.0 * (jnp.maximum(0.0, 0.12 - vals[62]) / 0.04) ** 2
    if strict_polish:
        # Gently lower excessive DB/VB NMJ gains (O2 hit DB=19.3, VB=11.0 amplifying held_voltage drift to 0.0445 rad)
        # and boost deep head bend toward >= 1.0 rad
        smooth_pen = (
            smooth_pen
            + 8.0 * (jnp.maximum(0.0, vals[53] - 12.0) / 4.0) ** 2
            + 8.0 * (jnp.maximum(0.0, vals[54] - 8.0) / 2.5) ** 2
            + 18.0 * (jnp.maximum(0.0, 1.05 - tm["peak_head_rad"]) / 0.35) ** 2
        )
    total = zero_loss + straight_loss + omega_loss + prior_pen + smooth_pen

    finite_ok = (
        jnp.isfinite(total)
        & jnp.all(jnp.isfinite(p_o))
        & jnp.all(jnp.isfinite(p_s))
        & jnp.all(jnp.isfinite(p_z))
    )
    total = jnp.where(finite_ok, total, 1e5)

    passed = (
        finite_ok
        & (zero_rng < 0.02)
        & (straight_dh <= 0.40)
        & (m_s["fwd_bl_s"] >= 0.12)
        & (tm["peak_head_rad"] >= 1.00)
        & (tm["d_head_abs"] >= 2.09)
        & (tm["dir_cos"] <= -0.25)
        & (m_post["fwd_bl_s"] >= 0.10)
    )

    out = {
        "loss": total,
        "passed": passed.astype(jnp.float64),
        "zero_rng": zero_rng,
        "straight_dh": straight_dh,
        "straight_fwd": m_s["fwd_bl_s"],
        "straight_wquad": m_s["adj_wquad"],
        "peak_head_rad": tm["peak_head_rad"],
        "d_head_abs": tm["d_head_abs"],
        "d_head_signed": tm["d_head_signed"],
        "dir_cos": tm["dir_cos"],
        "pre_fwd": m_pre["fwd_bl_s"],
        "post_fwd": m_post["fwd_bl_s"],
        "post_wquad": m_post["adj_wquad"],
        "prior_pen": prior_pen,
    }
    return total, out


def main() -> None:
    import cma

    ap = argparse.ArgumentParser()
    ap.add_argument("--init-from", required=True, help="Qualified 63-D pure-chemosensory agar crawler (e.g. R2-head_active)")
    ap.add_argument("--core-fit", default=None)
    ap.add_argument("--core-index", type=int, default=0)
    ap.add_argument("--peak-um", type=float, default=5.0)
    ap.add_argument("--riv-pA", type=float, default=20.0)
    ap.add_argument("--t-on-s", type=float, default=4.0)
    ap.add_argument("--t-off-s", type=float, default=6.0)
    ap.add_argument("--chemo-tonic-min", type=float, default=0.50)
    ap.add_argument("--strict-polish", action="store_true", help="Tighter zero_odor (<0.02), straight_fwd (>=0.12), peak_head_rad (>=1.0), and DB/VB NMJ ceiling for held_voltage (<0.02)")
    ap.add_argument("--popsize", type=int, default=128)
    ap.add_argument("--gens", type=int, default=20000)
    ap.add_argument("--train-seconds", type=float, default=10800.0)
    ap.add_argument("--sigma0", type=float, default=0.35)
    ap.add_argument("--seed", type=int, default=205)
    ap.add_argument("--dt-s", type=float, default=0.004)
    ap.add_argument("--n-steps", type=int, default=3500)
    ap.add_argument("--n-steps-zero", type=int, default=1500)
    ap.add_argument("--brain-substeps", type=int, default=20)
    ap.add_argument("--stride", type=int, default=5)
    ap.add_argument("--keep", type=int, default=50)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    os.makedirs(a.out, exist_ok=True)
    priors = circuit_priors()
    d_init = json.load(open(a.init_from))
    x0 = np.clip(np.asarray(d_init["candidates"][0]["z"][: len(priors)], dtype=np.float64), -3.45, 3.45)
    core_fit = a.core_fit or d_init["core_fit"]
    core_index = int(d_init.get("core_index", a.core_index))

    d_core = json.load(open(core_fit))
    sample = sample_from_fit(d_core, core_index)
    base_net, bridge_meta = build_h31_network_from_core_sample(sample, H31NetworkConfig())
    assets = build_worm_static_assets(base_net, medium="agar", proprio_mode="boyle2012")
    w_bath, w_zero = make_omega_worlds(a.peak_um)
    sample_dt = a.dt_s * a.stride
    sched_riv = make_riv_schedule(a.n_steps // a.stride, sample_dt, t_on_s=a.t_on_s, t_off_s=a.t_off_s, riv_pA=a.riv_pA)

    print(
        f"MOV-04 Omega Turn trainer (RIVL/R={a.riv_pA} pA, 0 pA motor) | init={os.path.basename(a.init_from)} | "
        f"pulse=[{a.t_on_s},{a.t_off_s}]s | {len(priors)}/{len(priors)} free (0 frozen) | "
        f"device={jax.devices()[0]} | popsize={a.popsize} steps=2x{a.n_steps}+{a.n_steps_zero} train_s={a.train_seconds:.0f}",
        flush=True,
    )

    @jax.jit
    def eval_batch(z_batch: jnp.ndarray):
        return jax.vmap(
            lambda z: score_omega_turn_jax(
                z, assets, priors, w_bath, w_zero, sched_riv,
                t_on_s=a.t_on_s, t_off_s=a.t_off_s, chemo_tonic_min=a.chemo_tonic_min,
                dt_s=a.dt_s, n_steps=a.n_steps, n_steps_zero=a.n_steps_zero,
                brain_substeps=a.brain_substeps, stride=a.stride,
                strict_polish=a.strict_polish,
            )
        )(z_batch)

    t0 = time.time()
    probe = np.repeat(x0[None, :], a.popsize, axis=0)
    l0_b, m0_b = eval_batch(jnp.asarray(probe, dtype=jnp.float64))
    jax.block_until_ready(l0_b)
    disp_keys = (
        "loss", "passed", "zero_rng", "straight_dh", "straight_fwd", "peak_head_rad",
        "d_head_abs", "dir_cos", "pre_fwd", "post_fwd", "post_wquad",
    )
    m0_disp = {k: round(float(np.asarray(m0_b[k])[0]), 4) for k in disp_keys}
    print(f"JIT compiled in {time.time() - t0:.1f}s | init baseline: {m0_disp}", flush=True)

    rng = np.random.default_rng(a.seed)
    restarts = 0
    best_pool: list[tuple[float, list[float], dict[str, float]]] = [
        (float(np.asarray(l0_b)[0]), [float(v) for v in x0], {k: float(np.asarray(m0_b[k])[0]) for k in m0_b})
    ]
    out_path = os.path.join(a.out, f"omega_turn_seed{a.seed}.json")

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
            center = np.clip(best_z + rng.normal(0.0, 0.25, size=len(priors)), -3.0, 3.0)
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
                "stage": "H3.1_omega_turn_mov04",
                "control_mode": "riv_interneuron_trigger",
                "medium": "agar",
                "proprio_mode": "boyle2012",
                "riv_pA": a.riv_pA,
                "t_on_s": a.t_on_s,
                "t_off_s": a.t_off_s,
                "peak_um": a.peak_um,
                "chemo_tonic_min": a.chemo_tonic_min,
                "strict_polish": bool(a.strict_polish),
                "init_from": a.init_from,
                "free_params": [p.name for p in priors],
                "frozen_params": [],
                "freeze_reason": None,
                "core_fit": core_fit,
                "core_index": core_index,
                "bridge_meta": bridge_meta,
                "config": {
                    "dt_s": a.dt_s,
                    "train_n_steps": a.n_steps,
                    "train_n_steps_zero": a.n_steps_zero,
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
