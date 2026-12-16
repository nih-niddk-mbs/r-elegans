"""Fresh-search GPU-batched CMA-ES trainer: sustained-tonic RMS H1.2 crawling (agar) & swimming (liquid).

Directly fixes the two failure modes diagnosed in the overnight 8h F1-exact run:
  1. Enforces chemo_tonic_min = 0.35 (Liu et al. 2018 sustained AWA plateau during continuous odor
     exposure), permanently preventing the 99.1% 2-second transient-receptor collapse inherited from S1.
  2. Replaces onset-exploitable max-min (rng) with sustained periodic RMS peak-to-peak amplitude
     (2 * sqrt(2) * std(a_ac)) and scores diacetyl swimming ONLY in late sustained sub-windows
     (3.0-5.0 s and 5.0-7.0 s AFTER odor onset, plus a non-decay penalty between halves).

All 194 H3.1 CORE single-cell parameters, all 2,921 Fenyves 2020 signed chemical edges, Wang 2024 NMJ
signs, bias_pA = 0.0, injected_current = 0 pA, and SI Lighthill body mechanics (medium = agar or liquid)
remain 100% frozen. Only the 63 structured circuit / proprioception / NMJ parameters float from fresh z = 0.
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
from train_h31_s2_propulsion import _multi_lag_wave_fwd
from train_h31_swim_stage1b import save_atomic, window_wave_metrics

MEDIUM_SPECS: dict[str, dict[str, float]] = {
    "agar": {
        "target_tail_rms": 0.45,
        "target_mid_rms": 0.55,
        "target_head_rms": 0.45,
        "target_dv_ac": 0.24,
        "target_freq_hz": 1.50,
        "max_cyc_hz": 2.60,
        "target_fwd": 0.30,
        "spd_scale": 0.08,
        "fwd_linear_w": 35.0,
        "fwd_clip_lo": -0.10,
        "fwd_clip_hi": 0.50,
        "pass_min_rms": 0.25,
        "pass_fwd": 0.15,
    },
    "liquid": {
        "target_tail_rms": 0.60,
        "target_mid_rms": 0.78,
        "target_head_rms": 0.62,
        "target_dv_ac": 0.32,
        "target_freq_hz": 1.75,
        "max_cyc_hz": 2.70,
        "target_fwd": 0.10,
        "spd_scale": 0.03,
        "fwd_linear_w": 70.0,
        "fwd_clip_lo": -0.05,
        "fwd_clip_hi": 0.15,
        "pass_min_rms": 0.30,
        "pass_fwd": 0.05,
    },
}


def make_tonic_h12_worlds() -> tuple[ChemicalBathSchedule, ChemicalBathSchedule]:
    """Fast paired 16 s Trial A (Rest -> 7 s Diacetyl -> NaCl Stop -> Rest -> 4.5 s Restart) + 5 s No-Cue."""

    world_a = ChemicalBathSchedule(
        times_s=jnp.array([0.0, 1.5, 8.5, 10.5, 11.5], dtype=jnp.float64),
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
        times_s=jnp.array([0.0, 5.0], dtype=jnp.float64),
        concentration_um=jnp.array([[0.0, 0.0, 50000.0], [0.0, 0.0, 50000.0]], dtype=jnp.float64),
    )
    return world_a, world_b


def window_rms_wave_metrics(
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
    """Extend window_wave_metrics with sustained periodic RMS peak-to-peak amplitude (2*sqrt(2)*std)."""

    m = window_wave_metrics(angles, pos, head, cord_v, head_v, dv_cmd, i0, i1, sample_dt)
    a = angles[i0:i1]
    a_ac = a - jnp.mean(a, axis=0, keepdims=True)
    rms_all = 2.0 * jnp.sqrt(2.0) * jnp.std(a_ac, axis=0)
    tail_rms = jnp.mean(rms_all[0:3])
    mid_rms = jnp.mean(rms_all[3:7])
    head_rms = jnp.mean(rms_all[7:11])
    min_reg_rms = jnp.minimum(jnp.minimum(tail_rms, mid_rms), head_rms)
    max_rms = jnp.max(rms_all)
    m["tail_rms"] = tail_rms
    m["mid_rms"] = mid_rms
    m["head_rms"] = head_rms
    m["min_reg_rms"] = min_reg_rms
    m["max_rms"] = max_rms

    # Exact Parseval in-band [0.8, 2.5] Hz periodic RMS per joint (kills 0.5-cycle ramps, C-curls, and 6 Hz buzz)
    n = a_ac.shape[0]
    freqs = jnp.fft.rfftfreq(n, d=sample_dt)
    in_band = (freqs >= 0.8) & (freqs <= 2.5)
    interior = (freqs > 0.0) & (freqs < (0.5 / sample_dt) - 1e-9)
    parseval_w = jnp.where(in_band, jnp.where(interior, 2.0, 1.0), 0.0)
    fft_pow = jnp.abs(jnp.fft.rfft(a_ac, axis=0)) ** 2
    band_var = jnp.sum(fft_pow * parseval_w[:, None], axis=0) / (float(n) * float(n))
    brms_all = 2.0 * jnp.sqrt(2.0) * jnp.sqrt(jnp.maximum(band_var, 0.0) + 1e-14)
    tail_brms = jnp.mean(brms_all[0:3])
    mid_brms = jnp.mean(brms_all[3:7])
    head_brms = jnp.mean(brms_all[7:11])
    m["tail_brms"] = tail_brms
    m["mid_brms"] = mid_brms
    m["head_brms"] = head_brms
    m["min_reg_brms"] = jnp.minimum(jnp.minimum(tail_brms, mid_brms), head_brms)
    m["max_brms"] = jnp.max(brms_all)
    m["wave_multi"] = _multi_lag_wave_fwd(angles, i0, i1, sample_dt)
    return m


def _sustained_window_loss(
    m: dict[str, jnp.ndarray],
    duration_s: float,
    spec: dict[str, float],
    *,
    include_spectral: bool = True,
    scoring_mode: str = "rms",
) -> jnp.ndarray:
    """Medium-calibrated sustained periodic RMS swimming/crawling loss (anti-transient, anti-curl, anti-buzz)."""

    target_cyc = spec["target_freq_hz"] * duration_s
    max_cyc = spec["max_cyc_hz"] * duration_s
    cyc_scale = 0.45 * duration_s
    lock_scale = 0.35 * duration_s

    use_band = scoring_mode == "band_rms"
    t_amp = m["tail_brms"] if use_band else m["tail_rms"]
    m_amp = m["mid_brms"] if use_band else m["mid_rms"]
    h_amp = m["head_brms"] if use_band else m["head_rms"]
    min_amp = m["min_reg_brms"] if use_band else m["min_reg_rms"]

    # Sustained periodic RMS amplitude (band_rms uses exact Parseval [0.8, 2.5] Hz power)
    amp_short = (
        (jnp.maximum(0.0, spec["target_tail_rms"] - t_amp) / 0.18) ** 2
        + (jnp.maximum(0.0, spec["target_mid_rms"] - m_amp) / 0.22) ** 2
        + (jnp.maximum(0.0, spec["target_head_rms"] - h_amp) / 0.18) ** 2
    )
    amp_over = (jnp.maximum(0.0, m["max_rng"] - 1.55) / 0.12) ** 2
    muscle_stroke = (jnp.maximum(0.0, spec["target_dv_ac"] - m["dv_ac"]) / 0.10) ** 2
    neural_ac = (jnp.maximum(0.0, 1.5 - m["cord_ac_mV"]) / 1.0) ** 2 + 0.5 * (
        jnp.maximum(0.0, 1.5 - m["head_ac_mV"]) / 1.0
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

    wave_pen = (jnp.maximum(0.0, 1.10 - m["wave_multi"]) / 0.35) ** 2
    spd_short = (jnp.maximum(0.0, spec["target_fwd"] - m["fwd_bl_s"]) / spec["spd_scale"]) ** 2
    back_pen = (jnp.maximum(0.0, -m["fwd_bl_s"]) / (0.5 * spec["spd_scale"])) ** 2
    fwd_linear = -spec["fwd_linear_w"] * jnp.clip(m["fwd_bl_s"], spec["fwd_clip_lo"], spec["fwd_clip_hi"])

    cyc_w = 1.8 if use_band else 0.9
    loss = (
        1.1 * amp_short
        + amp_over
        + 1.0 * muscle_stroke
        + 0.4 * neural_ac
        + cyc_w * cyc_low
        + 2.0 * cyc_high
        + 1.3 * freq_lock
        + 2.8 * wave_pen
        + 3.0 * spd_short
        + 3.5 * back_pen
        + fwd_linear
    )
    if include_spectral:
        amp_gate = jnp.tanh(min_amp / 0.08) * jnp.tanh(m["min_cyc"] / (0.4 * duration_s))
        eff_band = m["band_frac"] * amp_gate
        freq_pen = amp_gate * ((m["dom_freq"] - spec["target_freq_hz"]) / 0.45) ** 2 + ((1.0 - eff_band) / 0.28) ** 2
        loss = loss + 1.6 * freq_pen
    return loss


def score_tonic_rms_h12_jax(
    z: jnp.ndarray,
    assets: WormStaticAssets,
    priors,
    world_a: ChemicalBathSchedule,
    world_b: ChemicalBathSchedule,
    *,
    medium: str = "agar",
    chemo_tonic_min: float = 0.35,
    scoring_mode: str = "rms",
    dt_s: float = 0.004,
    n_steps_a: int = 4000,
    n_steps_b: int = 1250,
    brain_substeps: int = 20,
    stride: int = 5,
):
    """Score one z [63] on paired 16 s H1.2 Trial A + 5 s No-Cue Trial B with sustained-tonic RMS metrics."""

    spec = MEDIUM_SPECS[medium]
    vals = decode_circuit_z(z, priors)
    ang_a, pos_a, head_a, cv_a, hv_a, dv_a = rollout_h31_worm(
        vals, assets, world_a, dt_s=dt_s, n_steps=n_steps_a, brain_substeps=brain_substeps,
        stride=stride, return_diagnostics=True, chemo_tonic_min=chemo_tonic_min,
    )
    ang_b, pos_b, head_b, cv_b, hv_b, dv_b = rollout_h31_worm(
        vals, assets, world_b, dt_s=dt_s, n_steps=n_steps_b, brain_substeps=brain_substeps,
        stride=stride, return_diagnostics=True, chemo_tonic_min=chemo_tonic_min,
    )

    sample_dt = dt_s * stride
    ix = lambda s: int(round(s / sample_dt))
    m_rest0 = window_rms_wave_metrics(ang_a, pos_a, head_a, cv_a, hv_a, dv_a, ix(0.6), ix(1.5), sample_dt)
    # Score diacetyl swim1 ONLY 3.0-7.0 s AFTER onset (split into two 2 s halves + full 4 s late window for FFT)
    m_swim1a = window_rms_wave_metrics(ang_a, pos_a, head_a, cv_a, hv_a, dv_a, ix(4.5), ix(6.5), sample_dt)
    m_swim1b = window_rms_wave_metrics(ang_a, pos_a, head_a, cv_a, hv_a, dv_a, ix(6.5), ix(8.5), sample_dt)
    m_swim1 = window_rms_wave_metrics(ang_a, pos_a, head_a, cv_a, hv_a, dv_a, ix(4.5), ix(8.5), sample_dt)
    m_stop = window_rms_wave_metrics(ang_a, pos_a, head_a, cv_a, hv_a, dv_a, ix(10.0), ix(11.5), sample_dt)
    m_swim2 = window_rms_wave_metrics(ang_a, pos_a, head_a, cv_a, hv_a, dv_a, ix(13.5), ix(16.0), sample_dt)
    m_nocue = window_rms_wave_metrics(ang_b, pos_b, head_b, cv_b, hv_b, dv_b, ix(1.5), ix(5.0), sample_dt)

    # Smoothly bounded quiet penalty (max ~34) so fresh search escapes motionless z=0 first, then locks < 0.02 rad
    def _quiet_pen(m, tol=0.008):
        r_ex = jnp.maximum(0.0, m["max_rng"] - tol) / 0.025
        v_ex = jnp.maximum(0.0, jnp.abs(m["fwd_bl_s"]) - 0.006) / 0.025
        return 7.5 * jnp.tanh((r_ex * r_ex) / 7.5) + 3.5 * jnp.tanh((v_ex * v_ex) / 3.5)

    quiet_loss = 0.9 * _quiet_pen(m_rest0) + 1.4 * _quiet_pen(m_stop) + 1.0 * _quiet_pen(m_nocue)

    # Non-decay penalty between late half 1 (4.5-6.5 s) and late half 2 (6.5-8.5 s)
    amp_key = "min_reg_brms" if scoring_mode == "band_rms" else "min_reg_rms"
    rms_decay = (jnp.maximum(0.0, 0.78 * m_swim1a[amp_key] - m_swim1b[amp_key]) / 0.10) ** 2
    fwd_decay = (
        jnp.maximum(0.0, 0.78 * jnp.maximum(0.0, m_swim1a["fwd_bl_s"]) - m_swim1b["fwd_bl_s"]) / spec["spd_scale"]
    ) ** 2
    decay_pen = 3.5 * rms_decay + 3.5 * fwd_decay

    swim_loss = (
        0.45 * _sustained_window_loss(m_swim1a, 2.0, spec, include_spectral=False, scoring_mode=scoring_mode)
        + 0.75 * _sustained_window_loss(m_swim1b, 2.0, spec, include_spectral=False, scoring_mode=scoring_mode)
        + 0.55 * _sustained_window_loss(m_swim1, 4.0, spec, include_spectral=True, scoring_mode=scoring_mode)
        + 0.85 * _sustained_window_loss(m_swim2, 2.5, spec, include_spectral=True, scoring_mode=scoring_mode)
        + decay_pen
    )

    # ON-vs-OFF contrast reward encourages sensory gating even before full speed is reached
    off_max = jnp.maximum(jnp.maximum(m_rest0["max_rng"], m_stop["max_rng"]), m_nocue["max_rng"])
    on_min = jnp.minimum(m_swim1b[amp_key], m_swim2[amp_key])
    contrast_bonus = -10.0 * jnp.clip(on_min - off_max, -0.5, 0.5)

    prior_pen = 0.01 * 0.5 * jnp.sum(z * z)
    total = quiet_loss + swim_loss + contrast_bonus + prior_pen

    finite_ok = jnp.isfinite(total) & jnp.all(jnp.isfinite(ang_a)) & jnp.all(jnp.isfinite(ang_b))
    total = jnp.where(finite_ok, total, 1e5)

    def _active_ok(m, dur):
        lock_err = jnp.maximum(jnp.abs(m["head_cyc"] - m["mid_cyc"]), jnp.abs(m["mid_cyc"] - m["tail_cyc"]))
        return (
            (m[amp_key] >= spec["pass_min_rms"])
            & (m["min_cyc"] >= 0.75 * dur)
            & (m["head_cyc"] <= spec["max_cyc_hz"] * dur)
            & (m["tail_cyc"] <= spec["max_cyc_hz"] * dur)
            & (lock_err <= 0.65 * dur)
            & (m["max_rng"] <= 1.60)
            & (m["dom_freq"] >= 0.8)
            & (m["dom_freq"] <= 2.5)
            & (m["band_frac"] >= 0.35)
            & (m["fwd_bl_s"] >= spec["pass_fwd"])
        )

    passed = (
        finite_ok
        & (m_rest0["max_rng"] < 0.02)
        & (m_stop["max_rng"] < 0.02)
        & (m_nocue["max_rng"] < 0.02)
        & (m_swim1b[amp_key] >= spec["pass_min_rms"])
        & (m_swim1b["fwd_bl_s"] >= spec["pass_fwd"])
        & _active_ok(m_swim1, 4.0)
        & _active_ok(m_swim2, 2.5)
    )

    out = {
        "loss": total,
        "passed": passed.astype(jnp.float64),
        "quiet_loss": quiet_loss,
        "swim_loss": swim_loss,
        "decay_pen": decay_pen,
        "rest0_rng": m_rest0["max_rng"],
        "stop_rng": m_stop["max_rng"],
        "nocue_rng": m_nocue["max_rng"],
        "swim1a_rms": m_swim1a["min_reg_rms"],
        "swim1b_rms": m_swim1b["min_reg_rms"],
        "swim1a_brms": m_swim1a["min_reg_brms"],
        "swim1b_brms": m_swim1b["min_reg_brms"],
        "swim1b_fwd": m_swim1b["fwd_bl_s"],
        "swim1_rms": m_swim1["min_reg_rms"],
        "swim1_brms": m_swim1["min_reg_brms"],
        "swim1_cyc": m_swim1["min_cyc"],
        "swim1_wave": m_swim1["wave_multi"],
        "swim1_fwd": m_swim1["fwd_bl_s"],
        "swim1_freq": m_swim1["dom_freq"],
        "swim1_band": m_swim1["band_frac"],
        "swim1_dv": m_swim1["dv_ac"],
        "swim2_rms": m_swim2["min_reg_rms"],
        "swim2_brms": m_swim2["min_reg_brms"],
        "swim2_wave": m_swim2["wave_multi"],
        "swim2_fwd": m_swim2["fwd_bl_s"],
        "prior_pen": prior_pen,
    }
    return total, out


def main() -> None:
    import cma

    ap = argparse.ArgumentParser()
    ap.add_argument("--core-fit", default=None, help="Qualified H3.1 CORE fit JSON (inferred from --init-from if omitted)")
    ap.add_argument("--core-index", type=int, default=0)
    ap.add_argument("--init-from", default=None, help="Optional parent H1.2 checkpoint JSON to warm-start from")
    ap.add_argument("--medium", choices=("agar", "liquid"), required=True)
    ap.add_argument("--chemo-tonic-min", type=float, default=0.35)
    ap.add_argument("--scoring-mode", choices=("rms", "band_rms"), default="rms")
    ap.add_argument("--popsize", type=int, default=128)
    ap.add_argument("--gens", type=int, default=20000)
    ap.add_argument("--train-seconds", type=float, default=7200.0)
    ap.add_argument("--sigma0", type=float, default=0.85)
    ap.add_argument("--seed", type=int, default=61)
    ap.add_argument("--dt-s", type=float, default=0.004)
    ap.add_argument("--n-steps-a", type=int, default=4000)
    ap.add_argument("--n-steps-b", type=int, default=1250)
    ap.add_argument("--brain-substeps", type=int, default=20)
    ap.add_argument("--stride", type=int, default=5)
    ap.add_argument("--keep", type=int, default=50)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    os.makedirs(a.out, exist_ok=True)
    priors = circuit_priors()
    if a.init_from is not None:
        d_init = json.load(open(a.init_from))
        x0 = np.asarray(d_init["candidates"][0]["z"], dtype=np.float64)
        assert len(x0) == len(priors), f"init_from z dim {len(x0)} != {len(priors)}"
        core_fit = a.core_fit or d_init["core_fit"]
        core_index = int(d_init.get("core_index", a.core_index))
        init_label = f"warm({os.path.basename(a.init_from)})"
    else:
        assert a.core_fit is not None, "--core-fit required when --init-from is omitted"
        x0 = np.zeros(len(priors), dtype=np.float64)
        core_fit = a.core_fit
        core_index = a.core_index
        init_label = "fresh(z=0)"

    d_core = json.load(open(core_fit))
    sample = sample_from_fit(d_core, core_index)
    base_net, bridge_meta = build_h31_network_from_core_sample(sample, H31NetworkConfig())
    assets = build_worm_static_assets(base_net, medium=a.medium)
    world_a, world_b = make_tonic_h12_worlds()

    print(
        f"Tonic-RMS H1.2 trainer | init={init_label} | medium={a.medium} | scoring={a.scoring_mode} | "
        f"chemo_tonic_min={a.chemo_tonic_min:.2f} | device={jax.devices()[0]} | CORE={core_fit} | "
        f"63 circuit params | popsize={a.popsize} steps={a.n_steps_a}+{a.n_steps_b} train_s={a.train_seconds:.0f}",
        flush=True,
    )

    @jax.jit
    def eval_batch(z_batch: jnp.ndarray):
        return jax.vmap(
            lambda z: score_tonic_rms_h12_jax(
                z, assets, priors, world_a, world_b,
                medium=a.medium, chemo_tonic_min=a.chemo_tonic_min, scoring_mode=a.scoring_mode,
                dt_s=a.dt_s, n_steps_a=a.n_steps_a, n_steps_b=a.n_steps_b,
                brain_substeps=a.brain_substeps, stride=a.stride,
            )
        )(z_batch)

    t0 = time.time()
    probe = np.repeat(x0[None, :], a.popsize, axis=0)
    l0_b, m0_b = eval_batch(jnp.asarray(probe, dtype=jnp.float64))
    jax.block_until_ready(l0_b)
    base_keys = (
        ("loss", "rest0_rng", "stop_rng", "nocue_rng", "swim1a_brms", "swim1b_brms", "swim1_cyc", "swim1b_fwd", "swim2_fwd")
        if a.scoring_mode == "band_rms"
        else ("loss", "rest0_rng", "stop_rng", "nocue_rng", "swim1a_rms", "swim1b_rms", "swim1b_fwd", "swim2_fwd")
    )
    m0_disp = {k: round(float(np.asarray(m0_b[k])[0]), 4) for k in base_keys}
    print(f"JIT compiled in {time.time() - t0:.1f}s | {init_label} baseline: {m0_disp}", flush=True)

    rng = np.random.default_rng(a.seed)
    restarts = 0
    best_pool: list[tuple[float, list[float], dict[str, float]]] = [
        (float(np.asarray(l0_b)[0]), [float(v) for v in x0], {k: float(np.asarray(m0_b[k])[0]) for k in m0_b})
    ]
    out_path = os.path.join(a.out, f"tonic_rms_{a.medium}_seed{a.seed}.json")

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
        disp_keys = (
            (
                "loss", "passed", "rest0_rng", "stop_rng", "nocue_rng",
                "swim1a_brms", "swim1b_brms", "swim1_cyc", "swim1b_fwd",
                "swim1_wave", "swim1_freq", "swim1_band", "swim2_brms", "swim2_fwd",
            )
            if a.scoring_mode == "band_rms"
            else (
                "loss", "passed", "rest0_rng", "stop_rng", "nocue_rng",
                "swim1a_rms", "swim1b_rms", "swim1b_fwd", "swim1_wave",
                "swim1_freq", "swim1_band", "swim2_rms", "swim2_fwd",
            )
        )
        disp = {k: round(b_m[k], 4) for k in disp_keys}
        print(f"gen {g} (r{restarts}) best {b_loss:.2f} {disp} t {elapsed:.0f}s", flush=True)

        if g % 5 == 0 or g == a.gens - 1 or (a.train_seconds > 0 and elapsed >= a.train_seconds):
            payload = {
                "stage": "H3.1_tonic_rms_h12",
                "control_mode": "sensory",
                "medium": a.medium,
                "scoring_mode": a.scoring_mode,
                "chemo_tonic_min": a.chemo_tonic_min,
                "init_from": a.init_from,
                "core_fit": core_fit,
                "core_index": core_index,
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
