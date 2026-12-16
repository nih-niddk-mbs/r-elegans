"""Phase 1 GPU-batched CMA-ES trainer: AVB/RIB command-gated ON/OFF full-stroke Motor CPG (agar & liquid).

Decouples locomotion gait discovery from upstream chemosensory routing so the frozen 302-neuron H3.1 brain
first learns a clean, fast, stopping forward traveling wave driven by physiological forward-command interneurons
(AVBL/R = +12 pA, RIBL/R = +6 pA) that stops dead (< 0.015 rad) when command returns to 0 pA.

Key fixes over prior runs:
  1. Non-aliasing quadrature cross-spectral forward wave metric (wave_quad in [-1, +1]) inside [0.8, 2.5] Hz:
     mathematically immune to the 2.3-6 Hz backward-wave phase-aliasing bug in _multi_lag_wave_fwd.
  2. Exact Parseval in-band [0.8, 2.5] Hz periodic RMS (brms) + strong 1:1 cycle lock in late windows
     (3.5-5.5 s and 5.5-7.5 s post-onset, plus non-decay penalty).
  3. True ON -> OFF stopping (Trial A: 0-7.5 s ON -> 7.5-11.0 s OFF, scored 9.0-11.0 s) PLUS 0 pA No-Cue
     (Trial B: 0-3.5 s OFF, scored 1.5-3.5 s) with a strong quiet penalty + quiet-gated speed bonus so
     autonomous always-ON oscillators cannot cheat.

All 194 H3.1 CORE single-cell params, Bridge v3, 2,921 Fenyves signed edges, Wang 2024 NMJ signs,
bias_pA = 0.0, and SI Lighthill body mechanics (medium = agar or liquid) remain 100% frozen.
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
from r_elegans.body.h31_worm import (
    WormStaticAssets,
    build_worm_static_assets,
    circuit_priors,
    decode_circuit_z,
    rollout_h31_worm,
)
from r_elegans.brain.conductance_network_h31 import H31NetworkConfig, build_h31_network_from_core_sample
from train_h31_swim_stage1b import make_drive_current, make_neutral_world, save_atomic
from train_h31_tonic_rms_h12 import MEDIUM_SPECS, window_rms_wave_metrics


def quadrature_wave_fwd(angles: jnp.ndarray, i0: int, i1: int, sample_dt: float) -> jnp.ndarray:
    """Non-aliasing forward head->tail traveling-wave score in [-1, +1] via [0.8, 2.5] Hz cross-spectrum.

    Positive iff anterior (joints 7..9) leads mid (3..5) and mid leads posterior (0..2) in [0.8, 2.5] Hz.
    Backward waves at ANY frequency in [0.8, 2.5] Hz score strictly negative; standing waves, C-curls,
    0.5-cycle ramps, and >2.5 Hz buzz score ~0.
    """

    a = angles[i0:i1]
    a_ac = a - jnp.mean(a, axis=0, keepdims=True)
    ant = jnp.mean(a_ac[:, 7:10], axis=1)
    mid = jnp.mean(a_ac[:, 3:6], axis=1)
    post = jnp.mean(a_ac[:, 0:3], axis=1)

    n = a_ac.shape[0]
    freqs = jnp.fft.rfftfreq(n, d=sample_dt)
    mask = ((freqs >= 0.8) & (freqs <= 2.5)).astype(jnp.float64)

    A = jnp.fft.rfft(ant)
    M = jnp.fft.rfft(mid)
    P = jnp.fft.rfft(post)

    pA = jnp.sum((jnp.abs(A) ** 2) * mask)
    pM = jnp.sum((jnp.abs(M) ** 2) * mask)
    pP = jnp.sum((jnp.abs(P) ** 2) * mask)

    # In rfft (exp(-i*w*t)), ant(t)=cos(w*t+phi), mid(t)=cos(w*t) => conj(M)*A ~ exp(+i*phi) => imag = +sin(phi) > 0
    s_am = jnp.sum(jnp.imag(jnp.conj(M) * A) * mask) / jnp.sqrt(pA * pM + 1e-14)
    s_mp = jnp.sum(jnp.imag(jnp.conj(P) * M) * mask) / jnp.sqrt(pM * pP + 1e-14)
    return 0.5 * (s_am + s_mp)


def window_cpg_metrics(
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
    """Full window metrics combining Parseval band-RMS with non-aliasing quadrature forward wave."""

    m = window_rms_wave_metrics(angles, pos, head, cord_v, head_v, dv_cmd, i0, i1, sample_dt)
    m["wave_quad"] = quadrature_wave_fwd(angles, i0, i1, sample_dt)
    return m


def make_avb_onoff_schedules(
    assets: WormStaticAssets,
    *,
    drive_mode: str = "avb_rib",
    avb_pA: float = 12.0,
    rib_pA: float = 6.0,
    n_chunks_a: int = 550,
    n_chunks_b: int = 175,
    sample_dt: float = 0.02,
    on_end_s: float = 7.5,
) -> tuple[jnp.ndarray, jnp.ndarray]:
    """Trial A: 0..7.5 s command ON -> 7.5..11.0 s command OFF (tests stopping after swimming); Trial B: 0 pA."""

    drive = make_drive_current(assets, drive_mode, avb_pA, rib_pA)
    t_a = jnp.arange(n_chunks_a, dtype=jnp.float64) * sample_dt
    on_mask = (t_a < on_end_s).astype(jnp.float64)[:, None]
    sched_a = on_mask * drive[None, :]
    sched_b = jnp.zeros((n_chunks_b, 302), dtype=jnp.float64)
    return sched_a, sched_b


def _cpg_window_loss(
    m: dict[str, jnp.ndarray],
    duration_s: float,
    spec: dict[str, float],
    quiet_gate: jnp.ndarray,
    *,
    include_spectral: bool = True,
) -> jnp.ndarray:
    """Non-aliasing Parseval band-RMS + quadrature forward wave + quiet-gated propulsion loss."""

    target_cyc = spec["target_freq_hz"] * duration_s
    max_cyc = spec["max_cyc_hz"] * duration_s
    cyc_scale = 0.45 * duration_s
    lock_scale = 0.35 * duration_s

    amp_short = (
        (jnp.maximum(0.0, spec["target_tail_rms"] - m["tail_brms"]) / 0.18) ** 2
        + (jnp.maximum(0.0, spec["target_mid_rms"] - m["mid_brms"]) / 0.22) ** 2
        + (jnp.maximum(0.0, spec["target_head_rms"] - m["head_brms"]) / 0.18) ** 2
    )
    amp_over = (jnp.maximum(0.0, m["max_rng"] - 1.55) / 0.12) ** 2
    muscle_stroke = (jnp.maximum(0.0, spec["target_dv_ac"] - m["dv_ac"]) / 0.10) ** 2
    neural_ac = (jnp.maximum(0.0, 2.0 - m["cord_ac_mV"]) / 1.2) ** 2 + 0.6 * (
        jnp.maximum(0.0, 2.0 - m["head_ac_mV"]) / 1.2
    ) ** 2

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
    freq_lock = ((m["head_cyc"] - m["mid_cyc"]) / lock_scale) ** 2 + ((m["mid_cyc"] - m["tail_cyc"]) / lock_scale) ** 2

    # Non-aliasing quadrature forward wave in [-1, +1]: target >= +0.75, strongly penalize backward (< 0)
    wave_pen = (jnp.maximum(0.0, 0.78 - m["wave_quad"]) / 0.28) ** 2
    wave_back = (jnp.maximum(0.0, -m["wave_quad"]) / 0.25) ** 2

    spd_short = (jnp.maximum(0.0, spec["target_fwd"] - m["fwd_bl_s"]) / spec["spd_scale"]) ** 2
    back_pen = (jnp.maximum(0.0, -m["fwd_bl_s"]) / (0.5 * spec["spd_scale"])) ** 2
    # Gate positive speed bonus by quiet_gate so always-ON oscillators cannot collect speed credit
    fwd_pos = jnp.maximum(0.0, jnp.minimum(m["fwd_bl_s"], spec["fwd_clip_hi"]))
    fwd_neg = jnp.minimum(0.0, jnp.maximum(m["fwd_bl_s"], spec["fwd_clip_lo"]))
    fwd_linear = -spec["fwd_linear_w"] * (quiet_gate * fwd_pos + fwd_neg)

    loss = (
        1.2 * amp_short
        + amp_over
        + 1.0 * muscle_stroke
        + 0.6 * neural_ac
        + 1.6 * cyc_low
        + 2.2 * cyc_high
        + 1.3 * freq_lock
        + 3.5 * wave_pen
        + 4.0 * wave_back
        + 3.2 * spd_short
        + 3.5 * back_pen
        + fwd_linear
    )
    if include_spectral:
        amp_gate = jnp.tanh(m["min_reg_brms"] / 0.08) * jnp.tanh(m["min_cyc"] / (0.4 * duration_s))
        eff_band = m["band_frac"] * amp_gate
        freq_pen = amp_gate * ((m["dom_freq"] - spec["target_freq_hz"]) / 0.45) ** 2 + ((1.0 - eff_band) / 0.26) ** 2
        loss = loss + 1.8 * freq_pen
    return loss


def score_avb_cpg_jax(
    z: jnp.ndarray,
    assets: WormStaticAssets,
    priors,
    world,
    sched_a: jnp.ndarray,
    sched_b: jnp.ndarray,
    *,
    medium: str = "agar",
    dt_s: float = 0.004,
    n_steps_a: int = 2750,
    n_steps_b: int = 875,
    brain_substeps: int = 20,
    stride: int = 5,
):
    """Score one z [63] on paired 11 s ON->OFF Trial A + 3.5 s 0 pA No-Cue Trial B."""

    spec = MEDIUM_SPECS[medium]
    vals = decode_circuit_z(z, priors)
    ang_a, pos_a, head_a, cv_a, hv_a, dv_a = rollout_h31_worm(
        vals, assets, world, dt_s=dt_s, n_steps=n_steps_a, brain_substeps=brain_substeps,
        injected_schedule_pA=sched_a, stride=stride, return_diagnostics=True,
    )
    ang_b, pos_b, head_b, cv_b, hv_b, dv_b = rollout_h31_worm(
        vals, assets, world, dt_s=dt_s, n_steps=n_steps_b, brain_substeps=brain_substeps,
        injected_schedule_pA=sched_b, stride=stride, return_diagnostics=True,
    )

    sample_dt = dt_s * stride
    ix = lambda s: int(round(s / sample_dt))
    # Sustained late command-ON windows (3.5-5.5 s, 5.5-7.5 s, and full 3.5-7.5 s)
    m_ona = window_cpg_metrics(ang_a, pos_a, head_a, cv_a, hv_a, dv_a, ix(3.5), ix(5.5), sample_dt)
    m_onb = window_cpg_metrics(ang_a, pos_a, head_a, cv_a, hv_a, dv_a, ix(5.5), ix(7.5), sample_dt)
    m_on = window_cpg_metrics(ang_a, pos_a, head_a, cv_a, hv_a, dv_a, ix(3.5), ix(7.5), sample_dt)
    # Stopping after swimming (command off at 7.5 s; score 9.0-11.0 s)
    m_stop = window_cpg_metrics(ang_a, pos_a, head_a, cv_a, hv_a, dv_a, ix(9.0), ix(11.0), sample_dt)
    # Quiet from rest at 0 pA (1.5-3.5 s)
    m_off = window_cpg_metrics(ang_b, pos_b, head_b, cv_b, hv_b, dv_b, ix(1.5), ix(3.5), sample_dt)

    # Strong quiet penalty (cannot be ignored by always-ON autonomous oscillators!)
    def _quiet_pen(m, tol=0.008):
        r_over = jnp.maximum(0.0, m["max_rng"] - tol)
        v_over = jnp.maximum(0.0, jnp.abs(m["fwd_bl_s"]) - 0.005)
        r_soft = 35.0 * jnp.tanh(((r_over / 0.025) ** 2) / 10.0)
        r_lin = 180.0 * jnp.maximum(0.0, m["max_rng"] - 0.02)
        v_soft = 15.0 * jnp.tanh(((v_over / 0.02) ** 2) / 6.0)
        return r_soft + r_lin + v_soft

    quiet_loss = 1.2 * _quiet_pen(m_stop) + 1.1 * _quiet_pen(m_off)
    off_max = jnp.maximum(m_stop["max_rng"], m_off["max_rng"])
    quiet_gate = jnp.exp(-jnp.maximum(0.0, off_max - 0.02) / 0.08)

    # Non-decay penalty between late half 1 (3.5-5.5 s) and late half 2 (5.5-7.5 s)
    brms_decay = (jnp.maximum(0.0, 0.80 * m_ona["min_reg_brms"] - m_onb["min_reg_brms"]) / 0.10) ** 2
    fwd_decay = (
        jnp.maximum(0.0, 0.80 * jnp.maximum(0.0, m_ona["fwd_bl_s"]) - m_onb["fwd_bl_s"]) / spec["spd_scale"]
    ) ** 2
    decay_pen = 4.0 * brms_decay + 4.0 * fwd_decay

    swim_loss = (
        0.50 * _cpg_window_loss(m_ona, 2.0, spec, quiet_gate, include_spectral=False)
        + 0.80 * _cpg_window_loss(m_onb, 2.0, spec, quiet_gate, include_spectral=False)
        + 0.90 * _cpg_window_loss(m_on, 4.0, spec, quiet_gate, include_spectral=True)
        + decay_pen
    )

    contrast_bonus = -14.0 * jnp.clip(m_onb["min_reg_brms"] - off_max, -0.5, 0.5)
    prior_pen = 0.01 * 0.5 * jnp.sum(z * z)
    total = quiet_loss + swim_loss + contrast_bonus + prior_pen

    finite_ok = jnp.isfinite(total) & jnp.all(jnp.isfinite(ang_a)) & jnp.all(jnp.isfinite(ang_b))
    total = jnp.where(finite_ok, total, 1e5)

    lock_err = jnp.maximum(jnp.abs(m_on["head_cyc"] - m_on["mid_cyc"]), jnp.abs(m_on["mid_cyc"] - m_on["tail_cyc"]))
    passed = (
        finite_ok
        & (m_stop["max_rng"] < 0.02)
        & (m_off["max_rng"] < 0.02)
        & (m_onb["min_reg_brms"] >= spec["pass_min_rms"])
        & (m_onb["fwd_bl_s"] >= spec["pass_fwd"])
        & (m_on["min_reg_brms"] >= spec["pass_min_rms"])
        & (m_on["min_cyc"] >= 3.0)
        & (m_on["head_cyc"] <= spec["max_cyc_hz"] * 4.0)
        & (m_on["tail_cyc"] <= spec["max_cyc_hz"] * 4.0)
        & (lock_err <= 2.6)
        & (m_on["max_rng"] <= 1.60)
        & (m_on["wave_quad"] >= 0.40)
        & (m_on["dom_freq"] >= 0.8)
        & (m_on["dom_freq"] <= 2.5)
        & (m_on["band_frac"] >= 0.35)
        & (m_on["fwd_bl_s"] >= spec["pass_fwd"])
    )

    out = {
        "loss": total,
        "passed": passed.astype(jnp.float64),
        "quiet_loss": quiet_loss,
        "swim_loss": swim_loss,
        "decay_pen": decay_pen,
        "stop_rng": m_stop["max_rng"],
        "off_rng": m_off["max_rng"],
        "ona_brms": m_ona["min_reg_brms"],
        "onb_brms": m_onb["min_reg_brms"],
        "onb_fwd": m_onb["fwd_bl_s"],
        "on_brms": m_on["min_reg_brms"],
        "on_cyc": m_on["min_cyc"],
        "on_wquad": m_on["wave_quad"],
        "on_wfwd": m_on["wave_fwd"],
        "on_fwd": m_on["fwd_bl_s"],
        "on_freq": m_on["dom_freq"],
        "on_band": m_on["band_frac"],
        "on_cord_ac": m_on["cord_ac_mV"],
        "on_head_ac": m_on["head_ac_mV"],
        "on_dv": m_on["dv_ac"],
        "prior_pen": prior_pen,
    }
    return total, out


def main() -> None:
    import cma

    ap = argparse.ArgumentParser()
    ap.add_argument("--core-fit", required=True, help="Qualified H3.1 CORE fit JSON")
    ap.add_argument("--core-index", type=int, default=0)
    ap.add_argument("--medium", choices=("agar", "liquid"), required=True)
    ap.add_argument("--drive-mode", choices=("avb_rib", "avb_only"), default="avb_rib")
    ap.add_argument("--avb-pA", type=float, default=12.0)
    ap.add_argument("--rib-pA", type=float, default=6.0)
    ap.add_argument("--popsize", type=int, default=128)
    ap.add_argument("--gens", type=int, default=20000)
    ap.add_argument("--train-seconds", type=float, default=10800.0)
    ap.add_argument("--sigma0", type=float, default=0.85)
    ap.add_argument("--seed", type=int, default=81)
    ap.add_argument("--dt-s", type=float, default=0.004)
    ap.add_argument("--n-steps-a", type=int, default=2750)
    ap.add_argument("--n-steps-b", type=int, default=875)
    ap.add_argument("--brain-substeps", type=int, default=20)
    ap.add_argument("--stride", type=int, default=5)
    ap.add_argument("--keep", type=int, default=50)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    os.makedirs(a.out, exist_ok=True)
    d_core = json.load(open(a.core_fit))
    sample = sample_from_fit(d_core, a.core_index)
    base_net, bridge_meta = build_h31_network_from_core_sample(sample, H31NetworkConfig())
    assets = build_worm_static_assets(base_net, medium=a.medium)
    priors = circuit_priors()
    world = make_neutral_world()
    sample_dt = a.dt_s * a.stride
    sched_a, sched_b = make_avb_onoff_schedules(
        assets,
        drive_mode=a.drive_mode,
        avb_pA=a.avb_pA,
        rib_pA=a.rib_pA,
        n_chunks_a=a.n_steps_a // a.stride,
        n_chunks_b=a.n_steps_b // a.stride,
        sample_dt=sample_dt,
    )

    print(
        f"Phase 1 AVB-CPG ON/OFF trainer | medium={a.medium} | drive={a.drive_mode} "
        f"(AVB={a.avb_pA:.1f}, RIB={a.rib_pA:.1f} pA) | device={jax.devices()[0]} | CORE={a.core_fit} | "
        f"popsize={a.popsize} steps={a.n_steps_a}+{a.n_steps_b} train_s={a.train_seconds:.0f}",
        flush=True,
    )

    @jax.jit
    def eval_batch(z_batch: jnp.ndarray):
        return jax.vmap(
            lambda z: score_avb_cpg_jax(
                z, assets, priors, world, sched_a, sched_b,
                medium=a.medium, dt_s=a.dt_s, n_steps_a=a.n_steps_a, n_steps_b=a.n_steps_b,
                brain_substeps=a.brain_substeps, stride=a.stride,
            )
        )(z_batch)

    t0 = time.time()
    x0 = np.zeros(len(priors), dtype=np.float64)
    probe = np.repeat(x0[None, :], a.popsize, axis=0)
    l0_b, m0_b = eval_batch(jnp.asarray(probe, dtype=jnp.float64))
    jax.block_until_ready(l0_b)
    m0_disp = {
        k: round(float(np.asarray(m0_b[k])[0]), 4)
        for k in ("loss", "stop_rng", "off_rng", "ona_brms", "onb_brms", "on_cyc", "on_wquad", "onb_fwd")
    }
    print(f"JIT compiled in {time.time() - t0:.1f}s | z=0 baseline: {m0_disp}", flush=True)

    rng = np.random.default_rng(a.seed)
    restarts = 0
    best_pool: list[tuple[float, list[float], dict[str, float]]] = [
        (float(np.asarray(l0_b)[0]), [float(v) for v in x0], {k: float(np.asarray(m0_b[k])[0]) for k in m0_b})
    ]
    out_path = os.path.join(a.out, f"avb_cpg_{a.medium}_seed{a.seed}.json")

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

    es = _new_es(x0, a.sigma0, 0)
    gens_done = 0

    for g in range(a.gens):
        if es.stop():
            restarts += 1
            best_z = np.asarray(best_pool[0][1], dtype=np.float64)
            center = np.clip(best_z + rng.normal(0.0, 0.45, size=len(priors)), -3.0, 3.0)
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
                "loss", "passed", "stop_rng", "off_rng", "ona_brms", "onb_brms",
                "on_cyc", "on_wquad", "onb_fwd", "on_freq", "on_band", "on_cord_ac", "on_head_ac",
            )
        }
        print(f"gen {g} (r{restarts}) best {b_loss:.2f} {disp} t {elapsed:.0f}s", flush=True)

        if g % 5 == 0 or g == a.gens - 1 or (a.train_seconds > 0 and elapsed >= a.train_seconds):
            payload = {
                "stage": "H3.1_avb_cpg_phase1",
                "control_mode": "command",
                "medium": a.medium,
                "drive_mode": a.drive_mode,
                "avb_pA": a.avb_pA,
                "rib_pA": a.rib_pA,
                "core_fit": a.core_fit,
                "core_index": a.core_index,
                "bridge_meta": bridge_meta,
                "config": {
                    "dt_s": a.dt_s,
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
            print(
                f"reached train_seconds={a.train_seconds:.0f}s cleanly after generation {gens_done} (restarts={restarts})",
                flush=True,
            )
            break


if __name__ == "__main__":
    main()
