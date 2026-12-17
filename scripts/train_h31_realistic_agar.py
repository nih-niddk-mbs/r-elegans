"""GPU-batched CMA-ES trainer: Biologically realistic 0.5-0.85 Hz full-body S-wave SI agar crawling (pure 0 pA chemosensory H1.2).

Warm-starts from our promoted full-speed pure-chemosensory crawler S2-polish-2h (+0.384 BL/s, 1.41 Hz,
0.0092 rad NaCl stop, 0.0033 rad sensory-blocked) and refines the gait to match real C. elegans on NGM agar
(Berri et al. 2009; Fang-Yen et al. 2010; Boyle, Berri & Cohen 2012):
  - Undulation frequency: 0.45-0.95 Hz (target 0.65 Hz; Parseval in-band [0.35, 1.15] Hz)
  - Balanced head-to-tail S-wave amplitude: head/mid/tail >= 0.35 rad (targets 0.50 / 0.68 / 0.48 rad),
    with a uniformity penalty preventing midbody-kink / stiff-head solutions and a 1.25 rad ceiling
  - Biological agar speed: target +0.26 BL/s (pass >= +0.15 BL/s)
  - Strict 12/12 pure 0 pA chemosensory H1.2 control:
      * Early rest0 scored from 0.5-1.5 s (fixing S2's 0.0015 rad varied-timing settling miss)
      * Full 10 s No-Cue Trial B (n_steps_b = 2500)
      * 18 s Trial A (Rest 0-1.5 -> 5 uM Diacetyl 1.5-9.5 -> 100 mM NaCl Stop 9.5-11.5 + Rest 11.5-12.5
        -> 5 uM Diacetyl Restart 12.5-18.0 s) giving >= 3 cycles per window at 0.65 Hz.

All 194 H3.1 CORE single-cell params, Bridge v3, all 2,921 Fenyves signed edges, Wang 2024 NMJ signs,
bias_pA = 0.0, injected_current = 0 pA, Boyle-2012 posterior stretch, and SI Lighthill agar mechanics remain
100% frozen. All 63 circuit params float freely (0 fixed).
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

BIO_AGAR_SPEC: dict[str, float] = {
    "f_lo_hz": 0.35,
    "f_hi_hz": 1.15,
    "pass_f_lo_hz": 0.45,
    "pass_f_hi_hz": 0.95,
    "target_freq_hz": 0.65,
    "max_cyc_hz": 1.15,
    "target_tail_brms": 0.48,
    "target_mid_brms": 0.68,
    "target_head_brms": 0.50,
    "pass_min_brms": 0.35,
    "max_rng_cap": 1.25,
    "target_dv_ac": 0.28,
    "target_fwd": 0.26,
    "pass_fwd": 0.15,
    "spd_scale": 0.06,
    "fwd_clip_hi": 0.36,
    "fwd_clip_lo": -0.08,
    "fwd_linear_w": 22.0,
}


def make_bio_agar_h12_worlds() -> tuple[ChemicalBathSchedule, ChemicalBathSchedule]:
    """18 s Trial A (Rest 0-1.5 -> 8 s Diacetyl -> 2 s NaCl + 1 s Rest -> 5.5 s Restart) + 10 s No-Cue."""

    world_a = ChemicalBathSchedule(
        times_s=jnp.array([0.0, 1.5, 9.5, 11.5, 12.5], dtype=jnp.float64),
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
        times_s=jnp.array([0.0, 10.0], dtype=jnp.float64),
        concentration_um=jnp.array([[0.0, 0.0, 50000.0], [0.0, 0.0, 50000.0]], dtype=jnp.float64),
    )
    return world_a, world_b


def adjacent_quadrature_wave_band(
    angles: jnp.ndarray, i0: int, i1: int, sample_dt: float, f_lo: float, f_hi: float
) -> jnp.ndarray:
    """Non-aliasing forward head->tail traveling-wave score in [-1, +1] inside [f_lo, f_hi] Hz."""

    a = angles[i0:i1]
    a_ac = a - jnp.mean(a, axis=0, keepdims=True)
    segs = [jnp.mean(a_ac[:, k : k + 2], axis=1) for k in (0, 2, 4, 6, 8)]
    n = a_ac.shape[0]
    freqs = jnp.fft.rfftfreq(n, d=sample_dt)
    mask = ((freqs >= f_lo) & (freqs <= f_hi)).astype(jnp.float64)
    Fs = [jnp.fft.rfft(s) for s in segs]
    Ps = [jnp.sum((jnp.abs(F) ** 2) * mask) for F in Fs]
    pairs = [
        jnp.sum(jnp.imag(jnp.conj(Fs[k]) * Fs[k + 1]) * mask) / jnp.sqrt(Ps[k] * Ps[k + 1] + 1e-14)
        for k in range(4)
    ]
    return jnp.mean(jnp.stack(pairs))


def window_bio_agar_metrics(
    angles: jnp.ndarray,
    pos: jnp.ndarray,
    head: jnp.ndarray,
    cord_v: jnp.ndarray,
    head_v: jnp.ndarray,
    dv_cmd: jnp.ndarray,
    i0: int,
    i1: int,
    sample_dt: float,
    *,
    f_lo: float = BIO_AGAR_SPEC["f_lo_hz"],
    f_hi: float = BIO_AGAR_SPEC["f_hi_hz"],
) -> dict[str, jnp.ndarray]:
    """Parameterized Parseval in-band [f_lo, f_hi] Hz periodic RMS + dominant freq + non-aliasing adj_wquad."""

    m = window_wave_metrics(angles, pos, head, cord_v, head_v, dv_cmd, i0, i1, sample_dt)
    a = angles[i0:i1]
    a_ac = a - jnp.mean(a, axis=0, keepdims=True)
    n = a_ac.shape[0]
    freqs = jnp.fft.rfftfreq(n, d=sample_dt)
    F = jnp.fft.rfft(a_ac, axis=0)
    psd = jnp.abs(F) ** 2
    # Exact Parseval weights for rfft: DC & Nyquist count once, interior bins count twice
    w_p = jnp.full((psd.shape[0],), 2.0, dtype=jnp.float64).at[0].set(1.0)
    if n % 2 == 0:
        w_p = w_p.at[-1].set(1.0)
    in_band = ((freqs >= f_lo) & (freqs <= f_hi)).astype(jnp.float64)
    band_var = jnp.sum(psd * (w_p * in_band)[:, None], axis=0) / (n * n)
    brms_p2p = 2.0 * jnp.sqrt(2.0 * jnp.maximum(band_var, 0.0))

    rms_p2p = 2.0 * jnp.sqrt(2.0) * jnp.std(a_ac, axis=0)
    mean_psd = jnp.mean(psd * w_p[:, None], axis=1).at[0].set(0.0)
    total_pow = jnp.sum(mean_psd) + 1e-14
    band_pow = jnp.sum(mean_psd * in_band)
    band_frac = band_pow / total_pow
    # Power-weighted frequency centroid inside [f_lo, f_hi] Hz (smooth for CMA-ES) + argmax peak freq
    dom_freq_centroid = jnp.sum(mean_psd * in_band * freqs) / (band_pow + 1e-14)
    peak_idx = jnp.argmax(mean_psd)
    peak_freq = freqs[peak_idx]

    tail_brms = jnp.mean(brms_p2p[:3])
    mid_brms = jnp.mean(brms_p2p[3:8])
    head_brms = jnp.mean(brms_p2p[8:])
    tail_rms = jnp.mean(rms_p2p[:3])
    mid_rms = jnp.mean(rms_p2p[3:8])
    head_rms = jnp.mean(rms_p2p[8:])

    m["tail_brms"] = tail_brms
    m["mid_brms"] = mid_brms
    m["head_brms"] = head_brms
    m["min_reg_brms"] = jnp.minimum(jnp.minimum(tail_brms, mid_brms), head_brms)
    m["tail_rms"] = tail_rms
    m["mid_rms"] = mid_rms
    m["head_rms"] = head_rms
    m["min_reg_rms"] = jnp.minimum(jnp.minimum(tail_rms, mid_rms), head_rms)
    m["dom_freq"] = dom_freq_centroid
    m["peak_freq"] = peak_freq
    m["band_frac"] = band_frac
    m["adj_wquad"] = adjacent_quadrature_wave_band(angles, i0, i1, sample_dt, f_lo, f_hi)
    return m


def apply_realistic_agar_init(x_s2: np.ndarray, priors, *, mode: str = "smooth") -> np.ndarray:
    """Nudge promoted S2-polish-2h toward biological 0.65 Hz agar crawling (and optional active SMD/RMD head)."""

    idx = {p.name: i for i, p in enumerate(priors)}
    x = np.array(x_s2, dtype=np.float64, copy=True)

    def _set(nm: str, val: float):
        p = priors[idx[nm]]
        zv = (val - p.center) / p.sd if p.kind == "normal" else np.log(val / p.center) / p.sd
        x[idx[nm]] = float(np.clip(zv, -3.35, 3.35))

    if mode == "smooth":
        # Gently lengthen proprioceptive lag so frequency moves from 1.41 Hz toward ~0.75 Hz without losing H1.2
        _set("b_bend_tau_s", 0.18)
    elif mode == "head_active":
        # Lengthen proprioceptive lag toward ~0.68 Hz AND wake up the silenced head motor NMJs/proprioception
        _set("b_bend_tau_s", 0.22)
        _set("smd_bend_tau_s", 0.25)
        _set("smdd_bend_gain_nS", 0.30)
        _set("smdv_bend_gain_nS", 0.30)
        _set("rel_off_head_motor", 26.0)
        _set("nmj_gain_SMDD", 1.5)
        _set("nmj_gain_SMDV", 1.2)
        _set("nmj_gain_head_other", 0.8)
    else:
        raise ValueError(f"Unknown realistic init mode: {mode!r}")
    return np.clip(x, -3.45, 3.45)


def _bio_window_loss(
    m: dict[str, jnp.ndarray],
    duration_s: float,
    spec: dict[str, float],
    quiet_gate: jnp.ndarray,
    *,
    include_spectral: bool = True,
) -> jnp.ndarray:
    """Biological 0.65 Hz full-body uniform S-wave loss."""

    target_cyc = spec["target_freq_hz"] * duration_s
    max_cyc = spec["max_cyc_hz"] * duration_s
    cyc_scale = 0.25 * duration_s
    lock_scale = 0.22 * duration_s

    amp_short = (
        (jnp.maximum(0.0, spec["target_tail_brms"] - m["tail_brms"]) / 0.14) ** 2
        + (jnp.maximum(0.0, spec["target_mid_brms"] - m["mid_brms"]) / 0.16) ** 2
        + 1.6 * (jnp.maximum(0.0, spec["target_head_brms"] - m["head_brms"]) / 0.14) ** 2
    )
    # Keep midbody from over-kinking while head/tail stay small (uniform full-body S-wave!)
    amp_over = (
        (jnp.maximum(0.0, m["max_rng"] - spec["max_rng_cap"]) / 0.12) ** 2
        + (jnp.maximum(0.0, m["mid_brms"] - 0.92) / 0.14) ** 2
    )
    ratio_mh = m["mid_brms"] / (m["head_brms"] + 0.08)
    ratio_mt = m["mid_brms"] / (m["tail_brms"] + 0.08)
    uniformity = (jnp.maximum(0.0, ratio_mh - 1.75) / 0.55) ** 2 + (jnp.maximum(0.0, ratio_mt - 1.75) / 0.55) ** 2

    muscle_stroke = (jnp.maximum(0.0, spec["target_dv_ac"] - m["dv_ac"]) / 0.10) ** 2
    neural_ac = (jnp.maximum(0.0, 2.0 - m["cord_ac_mV"]) / 1.2) ** 2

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

    wave_pen = (jnp.maximum(0.0, 0.72 - m["adj_wquad"]) / 0.25) ** 2
    wave_back = (jnp.maximum(0.0, -m["adj_wquad"]) / 0.22) ** 2

    spd_short = (jnp.maximum(0.0, spec["target_fwd"] - m["fwd_bl_s"]) / spec["spd_scale"]) ** 2
    spd_fast = (jnp.maximum(0.0, m["fwd_bl_s"] - 0.38) / 0.08) ** 2
    back_pen = (jnp.maximum(0.0, -m["fwd_bl_s"]) / (0.5 * spec["spd_scale"])) ** 2
    fwd_pos = jnp.maximum(0.0, jnp.minimum(m["fwd_bl_s"], spec["fwd_clip_hi"]))
    fwd_neg = jnp.minimum(0.0, jnp.maximum(m["fwd_bl_s"], spec["fwd_clip_lo"]))
    fwd_linear = -spec["fwd_linear_w"] * (quiet_gate * fwd_pos + fwd_neg)

    loss = (
        1.4 * amp_short
        + 1.3 * amp_over
        + 1.2 * uniformity
        + 0.8 * muscle_stroke
        + 0.4 * neural_ac
        + 1.2 * cyc_low
        + 2.4 * cyc_high
        + 1.1 * freq_lock
        + 2.8 * wave_pen
        + 3.5 * wave_back
        + 2.8 * spd_short
        + 0.6 * spd_fast
        + 3.5 * back_pen
        + fwd_linear
    )
    if include_spectral:
        amp_gate = jnp.tanh(m["min_reg_brms"] / 0.08) * jnp.tanh(m["min_cyc"] / (0.35 * duration_s))
        eff_band = m["band_frac"] * amp_gate
        freq_pen = (
            amp_gate * ((m["dom_freq"] - spec["target_freq_hz"]) / 0.16) ** 2
            + amp_gate * ((m["peak_freq"] - spec["target_freq_hz"]) / 0.22) ** 2
            + ((1.0 - eff_band) / 0.22) ** 2
        )
        loss = loss + 3.0 * freq_pen
    return loss


def score_realistic_agar_h12_jax(
    z: jnp.ndarray,
    assets: WormStaticAssets,
    priors,
    world_a: ChemicalBathSchedule,
    world_b: ChemicalBathSchedule,
    *,
    chemo_tonic_min: float = 0.50,
    dt_s: float = 0.004,
    n_steps_a: int = 4500,
    n_steps_b: int = 2500,
    brain_substeps: int = 20,
    stride: int = 5,
):
    """Score one z [63] on paired 18 s biological-agar H1.2 Trial A + 10 s No-Cue Trial B (0 pA everywhere)."""

    spec = BIO_AGAR_SPEC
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
    # Score rest0 from 0.5 s (matching varied_timing rest0_0p5_to_2s so 12/12 passes cleanly!)
    m_rest0 = window_bio_agar_metrics(ang_a, pos_a, head_a, cv_a, hv_a, dv_a, ix(0.5), ix(1.5), sample_dt)
    m_swim1a = window_bio_agar_metrics(ang_a, pos_a, head_a, cv_a, hv_a, dv_a, ix(4.5), ix(7.0), sample_dt)
    m_swim1b = window_bio_agar_metrics(ang_a, pos_a, head_a, cv_a, hv_a, dv_a, ix(7.0), ix(9.5), sample_dt)
    m_swim1 = window_bio_agar_metrics(ang_a, pos_a, head_a, cv_a, hv_a, dv_a, ix(4.5), ix(9.5), sample_dt)
    m_stop = window_bio_agar_metrics(ang_a, pos_a, head_a, cv_a, hv_a, dv_a, ix(11.0), ix(12.5), sample_dt)
    m_swim2 = window_bio_agar_metrics(ang_a, pos_a, head_a, cv_a, hv_a, dv_a, ix(14.5), ix(18.0), sample_dt)
    m_nocue = window_bio_agar_metrics(ang_b, pos_b, head_b, cv_b, hv_b, dv_b, ix(1.5), int(ang_b.shape[0]), sample_dt)

    def _quiet_pen(m, tol=0.007):
        r_over = jnp.maximum(0.0, m["max_rng"] - tol)
        v_over = jnp.maximum(0.0, jnp.abs(m["fwd_bl_s"]) - 0.005)
        r_soft = 35.0 * jnp.tanh(((r_over / 0.025) ** 2) / 10.0)
        r_lin = 48.0 * jnp.tanh(jnp.maximum(0.0, m["max_rng"] - 0.018) / 0.22)
        v_soft = 14.0 * jnp.tanh(((v_over / 0.025) ** 2) / 6.0)
        return r_soft + r_lin + v_soft

    quiet_loss = 1.2 * _quiet_pen(m_rest0) + 1.6 * _quiet_pen(m_stop) + 1.2 * _quiet_pen(m_nocue)
    off_max = jnp.maximum(jnp.maximum(m_rest0["max_rng"], m_stop["max_rng"]), m_nocue["max_rng"])
    quiet_gate = 0.25 + 0.75 * jnp.exp(-jnp.maximum(0.0, off_max - 0.018) / 0.10)

    brms_decay = (jnp.maximum(0.0, 0.78 * m_swim1a["min_reg_brms"] - m_swim1b["min_reg_brms"]) / 0.10) ** 2
    fwd_decay = (
        jnp.maximum(0.0, 0.78 * jnp.maximum(0.0, m_swim1a["fwd_bl_s"]) - m_swim1b["fwd_bl_s"]) / spec["spd_scale"]
    ) ** 2
    decay_pen = 3.5 * brms_decay + 3.5 * fwd_decay

    swim_loss = (
        0.40 * _bio_window_loss(m_swim1a, 2.5, spec, quiet_gate, include_spectral=False)
        + 0.70 * _bio_window_loss(m_swim1b, 2.5, spec, quiet_gate, include_spectral=False)
        + 0.75 * _bio_window_loss(m_swim1, 5.0, spec, quiet_gate, include_spectral=True)
        + 0.90 * _bio_window_loss(m_swim2, 3.5, spec, quiet_gate, include_spectral=True)
        + decay_pen
    )

    on_min = jnp.minimum(m_swim1["min_reg_brms"], m_swim2["min_reg_brms"])
    contrast_bonus = -16.0 * jnp.clip(on_min - off_max, -0.5, 0.5)
    prior_pen = 0.01 * 0.5 * jnp.sum(z * z)
    total = quiet_loss + swim_loss + contrast_bonus + prior_pen

    finite_ok = jnp.isfinite(total) & jnp.all(jnp.isfinite(ang_a)) & jnp.all(jnp.isfinite(ang_b))
    total = jnp.where(finite_ok, total, 1e5)

    def _active_ok(m, dur):
        return (
            (m["min_reg_brms"] >= spec["pass_min_brms"])
            & (m["max_rng"] <= spec["max_rng_cap"] + 0.10)
            & (m["adj_wquad"] >= 0.40)
            & (m["dom_freq"] >= spec["pass_f_lo_hz"])
            & (m["dom_freq"] <= spec["pass_f_hi_hz"])
            & (m["band_frac"] >= 0.65)
            & (m["fwd_bl_s"] >= spec["pass_fwd"])
        )

    passed = (
        finite_ok
        & (m_rest0["max_rng"] < 0.02)
        & (m_stop["max_rng"] < 0.02)
        & (m_nocue["max_rng"] < 0.02)
        & _active_ok(m_swim1, 5.0)
        & _active_ok(m_swim2, 3.5)
    )

    out = {
        "loss": total,
        "passed": passed.astype(jnp.float64),
        "quiet_loss": quiet_loss,
        "swim_loss": swim_loss,
        "rest0_rng": m_rest0["max_rng"],
        "stop_rng": m_stop["max_rng"],
        "nocue_rng": m_nocue["max_rng"],
        "swim1_tail_brms": m_swim1["tail_brms"],
        "swim1_mid_brms": m_swim1["mid_brms"],
        "swim1_head_brms": m_swim1["head_brms"],
        "swim1_brms": m_swim1["min_reg_brms"],
        "swim1_max_rng": m_swim1["max_rng"],
        "swim1_wquad": m_swim1["adj_wquad"],
        "swim1_fwd": m_swim1["fwd_bl_s"],
        "swim1_freq": m_swim1["dom_freq"],
        "swim1_peak_f": m_swim1["peak_freq"],
        "swim1_band": m_swim1["band_frac"],
        "swim2_brms": m_swim2["min_reg_brms"],
        "swim2_fwd": m_swim2["fwd_bl_s"],
        "swim2_freq": m_swim2["dom_freq"],
        "prior_pen": prior_pen,
    }
    return total, out


def main() -> None:
    import cma

    ap = argparse.ArgumentParser()
    ap.add_argument("--init-from", required=True, help="Promoted S2-polish-2h checkpoint JSON")
    ap.add_argument("--core-fit", default=None)
    ap.add_argument("--core-index", type=int, default=0)
    ap.add_argument("--init-mode", choices=("smooth", "head_active"), default="smooth")
    ap.add_argument("--chemo-tonic-min", type=float, default=0.50)
    ap.add_argument("--popsize", type=int, default=128)
    ap.add_argument("--gens", type=int, default=20000)
    ap.add_argument("--train-seconds", type=float, default=7200.0)
    ap.add_argument("--sigma0", type=float, default=0.28)
    ap.add_argument("--seed", type=int, default=111)
    ap.add_argument("--dt-s", type=float, default=0.004)
    ap.add_argument("--n-steps-a", type=int, default=4500)
    ap.add_argument("--n-steps-b", type=int, default=2500)
    ap.add_argument("--brain-substeps", type=int, default=20)
    ap.add_argument("--stride", type=int, default=5)
    ap.add_argument("--keep", type=int, default=50)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    os.makedirs(a.out, exist_ok=True)
    priors = circuit_priors()
    d_init = json.load(open(a.init_from))
    x_parent = np.asarray(d_init["candidates"][0]["z"], dtype=np.float64)
    assert len(x_parent) == len(priors)
    x0 = apply_realistic_agar_init(x_parent, priors, mode=a.init_mode)
    core_fit = a.core_fit or d_init["core_fit"]
    core_index = int(d_init.get("core_index", a.core_index))

    d_core = json.load(open(core_fit))
    sample = sample_from_fit(d_core, core_index)
    base_net, bridge_meta = build_h31_network_from_core_sample(sample, H31NetworkConfig())
    assets = build_worm_static_assets(base_net, medium="agar", proprio_mode="boyle2012")
    world_a, world_b = make_bio_agar_h12_worlds()

    print(
        f"Realistic 0.65 Hz Agar H1.2 trainer | init={a.init_mode}({os.path.basename(a.init_from)}) | "
        f"band=[{BIO_AGAR_SPEC['f_lo_hz']:.2f},{BIO_AGAR_SPEC['f_hi_hz']:.2f}] Hz | 63/63 free (0 fixed) | "
        f"device={jax.devices()[0]} | popsize={a.popsize} steps={a.n_steps_a}+{a.n_steps_b} train_s={a.train_seconds:.0f}",
        flush=True,
    )

    @jax.jit
    def eval_batch(z_batch: jnp.ndarray):
        return jax.vmap(
            lambda z: score_realistic_agar_h12_jax(
                z, assets, priors, world_a, world_b,
                chemo_tonic_min=a.chemo_tonic_min, dt_s=a.dt_s,
                n_steps_a=a.n_steps_a, n_steps_b=a.n_steps_b,
                brain_substeps=a.brain_substeps, stride=a.stride,
            )
        )(z_batch)

    t0 = time.time()
    probe = np.repeat(x0[None, :], a.popsize, axis=0)
    probe[1] = x_parent
    l0_b, m0_b = eval_batch(jnp.asarray(probe, dtype=jnp.float64))
    jax.block_until_ready(l0_b)
    disp_keys = (
        "loss", "passed", "rest0_rng", "stop_rng", "nocue_rng",
        "swim1_tail_brms", "swim1_mid_brms", "swim1_head_brms",
        "swim1_freq", "swim1_band", "swim1_wquad", "swim1_fwd", "swim2_fwd",
    )
    m_init = {k: round(float(np.asarray(m0_b[k])[0]), 4) for k in disp_keys}
    m_par = {k: round(float(np.asarray(m0_b[k])[1]), 4) for k in disp_keys}
    print(f"JIT compiled in {time.time() - t0:.1f}s | init({a.init_mode}): {m_init} | S2_raw: {m_par}", flush=True)

    rng = np.random.default_rng(a.seed)
    restarts = 0
    best_pool: list[tuple[float, list[float], dict[str, float]]] = [
        (float(np.asarray(l0_b)[0]), [float(v) for v in x0], {k: float(np.asarray(m0_b[k])[0]) for k in m0_b}),
        (float(np.asarray(l0_b)[1]), [float(v) for v in x_parent], {k: float(np.asarray(m0_b[k])[1]) for k in m0_b}),
    ]
    best_pool.sort(key=lambda r: r[0])
    out_path = os.path.join(a.out, f"bio_agar_{a.init_mode}_seed{a.seed}.json")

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
            center = np.clip(best_z + rng.normal(0.0, 0.25, size=len(priors)), -3.1, 3.1)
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
        disp = {k: round(b_m[k], 4) for k in disp_keys}
        print(f"gen {g} (r{restarts}) best {b_loss:.2f} {disp} t {elapsed:.0f}s", flush=True)

        if g % 5 == 0 or g == a.gens - 1 or (a.train_seconds > 0 and elapsed >= a.train_seconds):
            payload = {
                "stage": "H3.1_bio_agar_h12",
                "control_mode": "sensory",
                "medium": "agar",
                "proprio_mode": "boyle2012",
                "chemo_tonic_min": a.chemo_tonic_min,
                "bio_agar_spec": BIO_AGAR_SPEC,
                "init_from": a.init_from,
                "init_mode": a.init_mode,
                "freeze_motor": False,
                "frozen_params": [],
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
