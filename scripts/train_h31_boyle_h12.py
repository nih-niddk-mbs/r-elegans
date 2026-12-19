"""GPU-batched CMA-ES trainer: Boyle-2012 sign-fixed posterior-stretch H1.2 agar crawling (command & sensory).

Uses the two local physics breakthroughs verified on the 100% frozen 302-neuron H3.1 CORE brain:
  1. Sign-fixed dorsal curvature (dorsal_curv = -joint_angles / ds, matching muscle_body_step where
     dorsal=1, ventral=0 bends joint_angles negative).
  2. Non-overlapping Boyle, Berri & Cohen (2012) posterior-shifted DB/VB stretch receptive fields
     (centers - 0.16 BL, width 0.06 BL), eliminating the 80% positive self-latch overlap and immediately
     unlocking +0.17 to +0.27 BL/s, 99%-pure 1.27 Hz sinusoidal forward agar crawling with OFF = 0.0002 rad
     before a single generation of CMA-ES!
  3. Adjacent-segment non-aliasing quadrature forward wave (adj_wave_quad in [-1, +1] inside [0.8, 2.5] Hz)
     + exact Parseval in-band [0.8, 2.5] Hz periodic RMS + late sustained sub-windows + balanced quiet/stop gate.

Supports two control modes on the identical 16 s Trial A + 5 s No-Cue Trial B protocol:
  - ``command``: AVBL/R = 20 pA + PVCL/R = 20 pA ON (1.5-8.5 s, 11.5-16.0 s), 0 pA OFF (0-1.5 s, 8.5-11.5 s, No-Cue).
  - ``sensory``: 0 pA injected everywhere; pure chemosensory bath (5 uM diacetyl ON, 100 mM NaCl Stop, neutral rest/No-Cue)
                 with chemo_tonic_min = 0.50 (sustained Liu 2018 AWA plateau).

All 194 H3.1 CORE single-cell params, Bridge v3, 2,921 Fenyves signed edges, Wang 2024 NMJ signs,
bias_pA = 0.0, and SI Lighthill agar body mechanics remain 100% frozen. Only the 63 circuit params float.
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
from train_h31_swim_stage1b import make_neutral_world, save_atomic
from train_h31_tonic_rms_h12 import MEDIUM_SPECS, make_tonic_h12_worlds, window_rms_wave_metrics


def adjacent_quadrature_wave_fwd(angles: jnp.ndarray, i0: int, i1: int, sample_dt: float) -> jnp.ndarray:
    """Non-aliasing forward head->tail traveling-wave score in [-1, +1] across 4 adjacent segment pairs.

    Spacing is ~0.18 BL per pair, so wavelengths from 0.5 to 2.0 waves/BL produce phase lags in
    [0.18*pi, 0.72*pi] (sin(phi) in [+0.54, +1.00], never crossing pi or aliasing backward waves).
    """

    a = angles[i0:i1]
    a_ac = a - jnp.mean(a, axis=0, keepdims=True)
    segs = [jnp.mean(a_ac[:, k : k + 2], axis=1) for k in (0, 2, 4, 6, 8)]  # 0=tail .. 4=head
    n = a_ac.shape[0]
    freqs = jnp.fft.rfftfreq(n, d=sample_dt)
    mask = ((freqs >= 0.8) & (freqs <= 2.5)).astype(jnp.float64)
    Fs = [jnp.fft.rfft(s) for s in segs]
    Ps = [jnp.sum((jnp.abs(F) ** 2) * mask) for F in Fs]
    pairs = []
    for k in range(4):
        # Forward wave: anterior segs[k+1] leads posterior segs[k] => Im(conj(Fk) * F_{k+1}) > 0
        s = jnp.sum(jnp.imag(jnp.conj(Fs[k]) * Fs[k + 1]) * mask) / jnp.sqrt(Ps[k] * Ps[k + 1] + 1e-14)
        pairs.append(s)
    return jnp.mean(jnp.stack(pairs))


def window_boyle_metrics(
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
    """Parseval in-band [0.8, 2.5] Hz periodic RMS + non-aliasing adjacent-segment quadrature wave."""

    m = window_rms_wave_metrics(angles, pos, head, cord_v, head_v, dv_cmd, i0, i1, sample_dt)
    m["adj_wquad"] = adjacent_quadrature_wave_fwd(angles, i0, i1, sample_dt)
    return m


UPSTREAM_CHEMO_ROUTING_PARAMS: tuple[str, ...] = (
    "chem_global",
    "chem_sens_to_inter",
    "chem_inter_to_cmd",
    "chem_inter_to_head",
    "chem_cmd_mutual",
    "chem_head_to_cord",
    "chem_AVB_to_B",
    "chem_B_to_D",
    "chem_D_to_B",
    "gap_sens_inter",
    "gap_cmd_mutual",
    "rel_off_sensory",
    "rel_off_inter",
    "rel_off_AVB",
    "rel_off_AVA_RIM",
    "chemical_gain_nS",
    "chemo_tonic_logit",
)


def transplant_upstream_sensory_z(x_motor: np.ndarray, x_upstream: np.ndarray, priors) -> np.ndarray:
    """Transplant a proven zero-latch upstream sensory circuit (e.g. R2-head_active, 0.0034 rad NaCl stop)
    onto a command-gated motor CPG (e.g. M8-liquid-swim-4h, 0.0000 rad stop), compensating upstream chem/gap
    blocks for the global chem_global/gap_global ratio so BOTH halves keep their exact effective conductances!
    """

    idx = {p.name: i for i, p in enumerate(priors)}
    xm = np.array(x_motor, dtype=np.float64, copy=True)
    xu = np.asarray(x_upstream, dtype=np.float64)
    c_delta = float(xu[idx["chem_global"]] - xm[idx["chem_global"]])
    g_delta = float(xu[idx["gap_global"]] - xm[idx["gap_global"]])

    for nm in (
        "rel_off_sensory", "rel_off_inter", "rel_off_AVB", "rel_off_AVA_RIM",
        "chemical_gain_nS", "chemo_tonic_logit",
    ):
        xm[idx[nm]] = float(xu[idx[nm]])
    for nm in ("chem_sens_to_inter", "chem_inter_to_cmd", "chem_inter_to_head", "chem_cmd_mutual"):
        xm[idx[nm]] = float(np.clip(xu[idx[nm]] + c_delta, -3.35, 3.35))
    for nm in ("gap_sens_inter", "gap_cmd_mutual"):
        xm[idx[nm]] = float(np.clip(xu[idx[nm]] + g_delta, -3.35, 3.35))
    return np.clip(xm, -3.45, 3.45)


def apply_chemo_bridge_init(x_parent: np.ndarray, priors) -> np.ndarray:
    """Apply the locally-verified zero-latch feedforward sensory-to-command bridge onto a command-gated parent.

    Sets low gap_sens_inter (-1.5) and high rel_off_sensory (+1.5 = +24 mV) + low chem_global (-1.0) +
    high rel_off_AVA_RIM (+3.3) so 5 uM diacetyl drives AVB/DB01/VB01 (+39/+25/+20 mV) while 100 mM NaCl
    and neutral rest return cleanly to -71.5 mV with zero interneuron/sensory latch, compensating the
    downstream cord chemical blocks (chem_B_to_D, chem_D_to_B, chem_AVB_to_B, chem_head_to_cord) for the
    chem_global shift so the parent's motor CPG starts intact at generation 0.
    """

    idx = {p.name: i for i, p in enumerate(priors)}
    x = np.array(x_parent, dtype=np.float64, copy=True)
    old_cg = float(x[idx["chem_global"]])
    new_cg = -1.0
    delta_cg = old_cg - new_cg

    # Compensate downstream cord chemical blocks for the chem_global shift so motor CPG conductances stay intact
    for nm in ("chem_B_to_D", "chem_D_to_B", "chem_AVB_to_B", "chem_head_to_cord"):
        x[idx[nm]] = float(np.clip(x[idx[nm]] + delta_cg, -3.3, 3.3))

    # Zero-latch feedforward AWA -> RIF/ADA/AIZ -> AVB routing (verified locally on H3.1 CORE network)
    z_overrides = {
        "chem_global": new_cg,
        "chem_sens_to_inter": 3.3,
        "chem_inter_to_cmd": 3.3,
        "chem_cmd_mutual": -2.8,
        "gap_sens_inter": -1.5,
        "rel_off_sensory": 1.5,
        "rel_off_inter": -1.5,
        "rel_off_AVA_RIM": 3.3,
        "chemical_gain_nS": 2.5,
        "chemo_tonic_logit": 1.0,
    }
    for nm, zv in z_overrides.items():
        x[idx[nm]] = float(zv)
    return np.clip(x, -3.45, 3.45)


def make_boyle_init_z(priors, *, control_mode: str = "command", medium: str = "agar") -> np.ndarray:
    """Physically principled Boyle-2012 initialization right at the agar (+0.17 BL/s) or liquid (2.2 Hz, +0.043 BL/s) Hopf boundary."""

    idx = {p.name: i for i, p in enumerate(priors)}
    ov = {
        "chem_global": 0.4,
        "gap_global": 0.5,
        "gap_AVB_B": 15.0,
        "gap_B_B": 0.08,
        "chem_B_to_D": 5.0,
        "chem_D_to_B": 5.0,
        "chem_inter_to_cmd": 6.0,
        "rel_off_head_motor": 24.0,
        "rel_off_DB": 20.0,
        "rel_off_VB": 20.0,
        "rel_off_DD": 20.0,
        "rel_off_VD": 20.0,
        "release_slope_mV": 4.0,
        "smdd_bend_gain_nS": 0.15,
        "smdv_bend_gain_nS": 0.15,
        "b_bend_gain_DB_nS": 0.65,
        "b_bend_gain_VB_nS": 0.65,
        "b_bend_tau_s": 0.04,
        "nmj_gain_DB": 10.0,
        "nmj_gain_VB": 4.2,
        "nmj_gain_DD": 6.0,
        "nmj_gain_VD": 3.4,
        "nmj_release_offset_head_mV": 25.0,
        "nmj_release_offset_cord_mV": 20.0,
        "muscle_threshold_D": 0.0,
        "muscle_threshold_V": 0.0,
        "muscle_slope": 0.10,
    }
    if medium == "liquid":
        # Locally-verified SI liquid swimming operating point (24,543x lower drag than agar -> stronger B-stretch + longer tau -> ~2.0 Hz)
        ov.update({
            "b_bend_gain_DB_nS": 1.80,
            "b_bend_gain_VB_nS": 1.80,
            "b_bend_tau_s": 0.13,
            "nmj_gain_DB": 16.0,
            "nmj_gain_VB": 7.5,
            "nmj_gain_DD": 10.0,
            "nmj_gain_VD": 6.0,
            "nmj_release_offset_cord_mV": 24.0,
            "rel_off_DB": 24.0,
            "rel_off_VB": 24.0,
            "release_slope_mV": 2.5,
        })
    if control_mode == "sensory":
        # Strong sensory-to-interneuron-to-command drive while keeping rest thresholds unshunted (18 mV)
        ov.update({
            "chemical_gain_nS": 2.0,
            "chemo_tonic_logit": 0.5,
            "chem_sens_to_inter": 4.0,
            "chem_inter_to_cmd": 8.0,
            "chem_inter_to_head": 3.0,
            "b_bend_gain_DB_nS": 0.70,
            "b_bend_gain_VB_nS": 0.70,
        })
    z = np.zeros(len(priors), dtype=np.float64)
    for k, v in ov.items():
        p = priors[idx[k]]
        z[idx[k]] = (v - p.center) / p.sd if p.kind == "normal" else np.log(v / p.center) / p.sd
    return np.clip(z, -3.2, 3.2)


def make_avb_pvc_h12_schedules(
    assets: WormStaticAssets,
    *,
    avb_pA: float = 20.0,
    pvc_pA: float = 20.0,
    n_chunks_a: int = 800,
    n_chunks_b: int = 250,
    sample_dt: float = 0.02,
    varied: bool = False,
) -> tuple[jnp.ndarray, jnp.ndarray]:
    """Command schedule on AVBL/R + PVCL/R matching the exact H1.2 Start -> Sustain -> Stop/Rest -> Restart timings."""

    drive = jnp.zeros((302,), dtype=jnp.float64).at[assets.avb_indices].set(avb_pA).at[assets.pvc_indices].set(pvc_pA)
    t_a = jnp.arange(n_chunks_a, dtype=jnp.float64) * sample_dt
    if n_chunks_a * sample_dt <= 17.0:
        # 16 s compact training horizon: ON 1.5-8.5 s and 11.5-16.0 s
        on_mask = (((t_a >= 1.5) & (t_a < 8.5)) | (t_a >= 11.5)).astype(jnp.float64)[:, None]
    elif not varied:
        # Full 24 s nominal H1.2: ON 3.0-11.0 s and 16.0-24.0 s
        on_mask = (((t_a >= 3.0) & (t_a < 11.0)) | (t_a >= 16.0)).astype(jnp.float64)[:, None]
    else:
        # Unseen 24 s varied timing: ON 2.0-8.5 s and 14.0-24.0 s
        on_mask = (((t_a >= 2.0) & (t_a < 8.5)) | (t_a >= 14.0)).astype(jnp.float64)[:, None]
    sched_a = on_mask * drive[None, :]
    sched_b = jnp.zeros((n_chunks_b, 302), dtype=jnp.float64)
    return sched_a, sched_b


def _boyle_window_loss(
    m: dict[str, jnp.ndarray],
    duration_s: float,
    spec: dict[str, float],
    quiet_gate: jnp.ndarray,
    *,
    include_spectral: bool = True,
    head_boost: bool = False,
) -> jnp.ndarray:
    """Parseval in-band RMS + adjacent-segment forward wave + quiet-gated propulsion loss."""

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
    back_pen = (jnp.maximum(0.0, -m["fwd_bl_s"]) / (0.5 * spec["spd_scale"])) ** 2
    fwd_pos = jnp.maximum(0.0, jnp.minimum(m["fwd_bl_s"], spec["fwd_clip_hi"]))
    fwd_neg = jnp.minimum(0.0, jnp.maximum(m["fwd_bl_s"], spec["fwd_clip_lo"]))
    fwd_linear = -spec["fwd_linear_w"] * (quiet_gate * fwd_pos + fwd_neg)

    loss = (
        1.1 * amp_short
        + amp_over
        + 0.9 * muscle_stroke
        + 0.4 * neural_ac
        + 1.3 * cyc_low
        + 2.0 * cyc_high
        + 1.1 * freq_lock
        + 2.8 * wave_pen
        + 3.5 * wave_back
        + 3.2 * spd_short
        + 3.5 * back_pen
        + fwd_linear
    )
    if include_spectral:
        amp_gate = jnp.tanh(m["min_reg_brms"] / 0.08) * jnp.tanh(m["min_cyc"] / (0.4 * duration_s))
        eff_band = m["band_frac"] * amp_gate
        freq_pen = amp_gate * ((m["dom_freq"] - spec["target_freq_hz"]) / 0.45) ** 2 + ((1.0 - eff_band) / 0.26) ** 2
        loss = loss + 1.5 * freq_pen
    if head_boost:
        loss = loss + 14.0 * (jnp.maximum(0.0, 0.30 - m["head_brms"]) / 0.10) ** 2
    return loss


def score_boyle_h12_jax(
    z: jnp.ndarray,
    assets: WormStaticAssets,
    priors,
    world_a: ChemicalBathSchedule,
    world_b: ChemicalBathSchedule,
    sched_a: jnp.ndarray | None,
    sched_b: jnp.ndarray | None,
    *,
    medium: str = "agar",
    chemo_tonic_min: float = 0.50,
    head_boost: bool = False,
    dt_s: float = 0.004,
    n_steps_a: int = 4000,
    n_steps_b: int = 1250,
    brain_substeps: int = 20,
    stride: int = 5,
):
    """Score one z [63] on paired 16 s H1.2 Trial A + 5 s No-Cue Trial B using Boyle-2012 posterior stretch."""

    spec = MEDIUM_SPECS[medium]
    vals = decode_circuit_z(z, priors)
    ang_a, pos_a, head_a, cv_a, hv_a, dv_a = rollout_h31_worm(
        vals, assets, world_a, dt_s=dt_s, n_steps=n_steps_a, brain_substeps=brain_substeps,
        injected_schedule_pA=sched_a, stride=stride, return_diagnostics=True, chemo_tonic_min=chemo_tonic_min,
    )
    ang_b, pos_b, head_b, cv_b, hv_b, dv_b = rollout_h31_worm(
        vals, assets, world_b, dt_s=dt_s, n_steps=n_steps_b, brain_substeps=brain_substeps,
        injected_schedule_pA=sched_b, stride=stride, return_diagnostics=True, chemo_tonic_min=chemo_tonic_min,
    )

    sample_dt = dt_s * stride
    ix = lambda s: int(round(s / sample_dt))
    m_rest0 = window_boyle_metrics(ang_a, pos_a, head_a, cv_a, hv_a, dv_a, ix(0.6), ix(1.5), sample_dt)
    m_swim1a = window_boyle_metrics(ang_a, pos_a, head_a, cv_a, hv_a, dv_a, ix(4.5), ix(6.5), sample_dt)
    m_swim1b = window_boyle_metrics(ang_a, pos_a, head_a, cv_a, hv_a, dv_a, ix(6.5), ix(8.5), sample_dt)
    m_swim1 = window_boyle_metrics(ang_a, pos_a, head_a, cv_a, hv_a, dv_a, ix(4.5), ix(8.5), sample_dt)
    m_stop = window_boyle_metrics(ang_a, pos_a, head_a, cv_a, hv_a, dv_a, ix(10.0), ix(11.5), sample_dt)
    m_swim2 = window_boyle_metrics(ang_a, pos_a, head_a, cv_a, hv_a, dv_a, ix(13.5), ix(16.0), sample_dt)
    m_nocue = window_boyle_metrics(ang_b, pos_b, head_b, cv_b, hv_b, dv_b, ix(1.5), int(ang_b.shape[0]), sample_dt)

    # Balanced quiet/stop penalty: strong enough (~180 total ceiling, ~80 on stop alone) that autonomous
    # always-ON oscillators cannot win, while keeping z_boyle_init well below the motionless basin!
    def _quiet_pen(m, tol=0.008):
        r_over = jnp.maximum(0.0, m["max_rng"] - tol)
        v_over = jnp.maximum(0.0, jnp.abs(m["fwd_bl_s"]) - 0.006)
        r_soft = 32.0 * jnp.tanh(((r_over / 0.03) ** 2) / 10.0)
        r_lin = 45.0 * jnp.tanh(jnp.maximum(0.0, m["max_rng"] - 0.02) / 0.25)
        v_soft = 14.0 * jnp.tanh(((v_over / 0.025) ** 2) / 6.0)
        return r_soft + r_lin + v_soft

    quiet_loss = 0.8 * _quiet_pen(m_rest0) + 1.5 * _quiet_pen(m_stop) + 1.0 * _quiet_pen(m_nocue)
    off_max = jnp.maximum(jnp.maximum(m_rest0["max_rng"], m_stop["max_rng"]), m_nocue["max_rng"])
    # Retain 0.25 baseline speed credit while eliminating hysteresis, ramping to 1.00 when off_max < 0.02
    quiet_gate = 0.25 + 0.75 * jnp.exp(-jnp.maximum(0.0, off_max - 0.02) / 0.12)

    brms_decay = (jnp.maximum(0.0, 0.78 * m_swim1a["min_reg_brms"] - m_swim1b["min_reg_brms"]) / 0.10) ** 2
    fwd_decay = (
        jnp.maximum(0.0, 0.78 * jnp.maximum(0.0, m_swim1a["fwd_bl_s"]) - m_swim1b["fwd_bl_s"]) / spec["spd_scale"]
    ) ** 2
    decay_pen = 3.5 * brms_decay + 3.5 * fwd_decay

    swim_loss = (
        0.45 * _boyle_window_loss(m_swim1a, 2.0, spec, quiet_gate, include_spectral=False, head_boost=head_boost)
        + 0.75 * _boyle_window_loss(m_swim1b, 2.0, spec, quiet_gate, include_spectral=False, head_boost=head_boost)
        + 0.55 * _boyle_window_loss(m_swim1, 4.0, spec, quiet_gate, include_spectral=True, head_boost=head_boost)
        + 0.85 * _boyle_window_loss(m_swim2, 2.5, spec, quiet_gate, include_spectral=True, head_boost=head_boost)
        + decay_pen
    )

    on_min = jnp.minimum(m_swim1b["min_reg_brms"], m_swim2["min_reg_brms"])
    contrast_bonus = -16.0 * jnp.clip(on_min - off_max, -0.5, 0.5)
    prior_pen = 0.01 * 0.5 * jnp.sum(z * z)
    total = quiet_loss + swim_loss + contrast_bonus + prior_pen

    finite_ok = jnp.isfinite(total) & jnp.all(jnp.isfinite(ang_a)) & jnp.all(jnp.isfinite(ang_b))
    total = jnp.where(finite_ok, total, 1e5)

    def _active_ok(m, dur):
        lock_err = jnp.maximum(jnp.abs(m["head_cyc"] - m["mid_cyc"]), jnp.abs(m["mid_cyc"] - m["tail_cyc"]))
        return (
            (m["min_reg_brms"] >= spec["pass_min_rms"])
            & (m["min_cyc"] >= 0.75 * dur)
            & (m["head_cyc"] <= spec["max_cyc_hz"] * dur)
            & (m["tail_cyc"] <= spec["max_cyc_hz"] * dur)
            & (lock_err <= 0.65 * dur)
            & (m["max_rng"] <= 1.60)
            & (m["adj_wquad"] >= 0.40)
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
        & (m_swim1b["min_reg_brms"] >= spec["pass_min_rms"])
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
        "swim1a_brms": m_swim1a["min_reg_brms"],
        "swim1b_brms": m_swim1b["min_reg_brms"],
        "swim1b_fwd": m_swim1b["fwd_bl_s"],
        "swim1_brms": m_swim1["min_reg_brms"],
        "swim1_cyc": m_swim1["min_cyc"],
        "swim1_wquad": m_swim1["adj_wquad"],
        "swim1_fwd": m_swim1["fwd_bl_s"],
        "swim1_freq": m_swim1["dom_freq"],
        "swim1_band": m_swim1["band_frac"],
        "swim1_cord_ac": m_swim1["cord_ac_mV"],
        "swim1_head_ac": m_swim1["head_ac_mV"],
        "swim2_brms": m_swim2["min_reg_brms"],
        "swim2_fwd": m_swim2["fwd_bl_s"],
        "prior_pen": prior_pen,
    }
    return total, out


def main() -> None:
    import cma

    ap = argparse.ArgumentParser()
    ap.add_argument("--core-fit", default=None, help="Qualified H3.1 CORE fit JSON (inferred from --init-from if omitted)")
    ap.add_argument("--core-index", type=int, default=0)
    ap.add_argument("--init-from", default=None, help="Optional Boyle-2012 parent checkpoint JSON to warm-start from")
    ap.add_argument(
        "--init-mode",
        choices=("default", "chemo_bridge", "chemo_bridge_head", "upstream_transplant"),
        default="default",
        help="Initialization strategy when warm-starting from a parent checkpoint",
    )
    ap.add_argument(
        "--upstream-from",
        default=None,
        help="Proven pure-chemosensory parent (e.g. R2-head_active) for --init-mode upstream_transplant",
    )
    ap.add_argument(
        "--freeze-motor",
        action="store_true",
        help="Freeze the 46 motor-CPG/proprioception/NMJ/muscle params at x0 and float only the 17 upstream chemo-routing params",
    )
    ap.add_argument("--control-mode", choices=("command", "sensory"), required=True)
    ap.add_argument("--medium", choices=("agar", "liquid"), default="agar")
    ap.add_argument("--avb-pA", type=float, default=20.0)
    ap.add_argument("--pvc-pA", type=float, default=20.0)
    ap.add_argument("--chemo-tonic-min", type=float, default=0.50)
    ap.add_argument("--head-boost", action="store_true", help="Add strong head_brms >= 0.30 rad term for 12/12 liquid head polish")
    ap.add_argument("--popsize", type=int, default=128)
    ap.add_argument("--gens", type=int, default=20000)
    ap.add_argument("--train-seconds", type=float, default=14400.0)
    ap.add_argument("--sigma0", type=float, default=0.65)
    ap.add_argument("--seed", type=int, default=91)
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
        assert len(x0) == len(priors)
        core_fit = a.core_fit or d_init["core_fit"]
        core_index = int(d_init.get("core_index", a.core_index))
        if a.init_mode == "upstream_transplant":
            assert a.upstream_from is not None, "--init-mode upstream_transplant requires --upstream-from"
            d_up = json.load(open(a.upstream_from))
            x_up = np.asarray(d_up["candidates"][0]["z"][: len(priors)], dtype=np.float64)
            x0 = transplant_upstream_sensory_z(x0, x_up, priors)
            init_label = f"transplant({os.path.basename(a.init_from)}<-{os.path.basename(a.upstream_from)})"
        elif a.init_mode in ("chemo_bridge", "chemo_bridge_head"):
            x0 = apply_chemo_bridge_init(x0, priors)
            if a.init_mode == "chemo_bridge_head":
                # Also wake up active SMDD/SMDV head sweep (for liquid swimmer M8 whose SMD gain dropped to 0.037 nS)
                idx = {p.name: i for i, p in enumerate(priors)}
                for nm, val in (
                    ("smdd_bend_gain_nS", 0.60),
                    ("smdv_bend_gain_nS", 0.60),
                    ("smd_bend_tau_s", 0.08),
                    ("nmj_gain_SMDD", 2.8),
                    ("nmj_gain_SMDV", 1.6),
                    ("rel_off_head_motor", 16.0),
                    ("nmj_release_offset_head_mV", 16.0),
                    ("chem_inter_to_head", 3.5),
                    ("chem_AVB_to_head", 2.5),
                ):
                    p = priors[idx[nm]]
                    zv = (val - p.center) / p.sd if p.kind == "normal" else np.log(val / p.center) / p.sd
                    x0[idx[nm]] = float(np.clip(zv, -3.3, 3.3))
            init_label = f"{a.init_mode}({os.path.basename(a.init_from)})"
        else:
            # When transitioning from command -> sensory, nudge sensory routing gains into active regime
            if a.control_mode == "sensory" and d_init.get("control_mode") == "command":
                idx = {p.name: i for i, p in enumerate(priors)}
                for nm, target in (
                    ("chemical_gain_nS", 2.0),
                    ("chemo_tonic_logit", 0.5),
                    ("chem_sens_to_inter", 4.0),
                    ("chem_inter_to_cmd", 8.0),
                ):
                    p = priors[idx[nm]]
                    x0[idx[nm]] = float(np.clip((target - p.center) / p.sd if p.kind == "normal" else np.log(target / p.center) / p.sd, -3.2, 3.2))
            init_label = f"warm({os.path.basename(a.init_from)})"
    else:
        assert a.core_fit is not None
        x0 = make_boyle_init_z(priors, control_mode=a.control_mode, medium=a.medium)
        core_fit = a.core_fit
        core_index = a.core_index
        init_label = f"boyle_init({a.control_mode})"

    d_core = json.load(open(core_fit))
    sample = sample_from_fit(d_core, core_index)
    base_net, bridge_meta = build_h31_network_from_core_sample(sample, H31NetworkConfig())
    assets = build_worm_static_assets(base_net, medium=a.medium, proprio_mode="boyle2012")
    sample_dt = a.dt_s * a.stride

    if a.control_mode == "command":
        world_a = world_b = make_neutral_world()
        sched_a, sched_b = make_avb_pvc_h12_schedules(
            assets, avb_pA=a.avb_pA, pvc_pA=a.pvc_pA,
            n_chunks_a=a.n_steps_a // a.stride, n_chunks_b=a.n_steps_b // a.stride, sample_dt=sample_dt,
        )
    else:
        world_a, world_b = make_tonic_h12_worlds()
        sched_a = sched_b = None

    if a.freeze_motor:
        p_idx_map = {p.name: i for i, p in enumerate(priors)}
        active_idx = np.array([p_idx_map[nm] for nm in UPSTREAM_CHEMO_ROUTING_PARAMS], dtype=np.int32)
        frozen_names = [p.name for i, p in enumerate(priors) if i not in set(active_idx.tolist())]
        freeze_reason = (
            "H3.1 evidenced freeze: 46 downstream motor-CPG/proprioception/NMJ/muscle parameters held at "
            "qualified 11/11 H1.2 parent G0A-cmd-agar (+0.44 BL/s, 0.011 rad stop, 0.0067 rad 21s no-cue); "
            "unfreezing all 63 params during command->sensory transition (G0B) destroyed stopping into an autonomous oscillator."
        )
    else:
        active_idx = np.arange(len(priors), dtype=np.int32)
        frozen_names = []
        freeze_reason = None

    print(
        f"Boyle-2012 H1.2 trainer | mode={a.control_mode} | init={init_label} | medium={a.medium} | "
        f"proprio=boyle2012 | chemo_tonic_min={a.chemo_tonic_min:.2f} | "
        f"free={len(active_idx)}/{len(priors)} (frozen={len(frozen_names)}) | device={jax.devices()[0]} | "
        f"popsize={a.popsize} steps={a.n_steps_a}+{a.n_steps_b} train_s={a.train_seconds:.0f}",
        flush=True,
    )

    @jax.jit
    def eval_batch(z_batch: jnp.ndarray):
        return jax.vmap(
            lambda z: score_boyle_h12_jax(
                z, assets, priors, world_a, world_b, sched_a, sched_b,
                medium=a.medium, chemo_tonic_min=a.chemo_tonic_min, head_boost=a.head_boost,
                dt_s=a.dt_s, n_steps_a=a.n_steps_a, n_steps_b=a.n_steps_b,
                brain_substeps=a.brain_substeps, stride=a.stride,
            )
        )(z_batch)

    t0 = time.time()
    probe = np.repeat(x0[None, :], a.popsize, axis=0)
    l0_b, m0_b = eval_batch(jnp.asarray(probe, dtype=jnp.float64))
    jax.block_until_ready(l0_b)
    m0_disp = {
        k: round(float(np.asarray(m0_b[k])[0]), 4)
        for k in ("loss", "rest0_rng", "stop_rng", "nocue_rng", "swim1b_brms", "swim1_cyc", "swim1_wquad", "swim1b_fwd", "swim2_fwd")
    }
    print(f"JIT compiled in {time.time() - t0:.1f}s | {init_label} baseline: {m0_disp}", flush=True)

    rng = np.random.default_rng(a.seed)
    restarts = 0
    best_pool: list[tuple[float, list[float], dict[str, float]]] = [
        (float(np.asarray(l0_b)[0]), [float(v) for v in x0], {k: float(np.asarray(m0_b[k])[0]) for k in m0_b})
    ]
    out_path = os.path.join(a.out, f"boyle_{a.control_mode}_{a.medium}_seed{a.seed}.json")

    def _embed(sub_batch: list[np.ndarray]) -> np.ndarray:
        full = np.repeat(x0[None, :], len(sub_batch), axis=0)
        full[:, active_idx] = np.asarray(sub_batch, dtype=np.float64)
        return full

    def _new_es(center_sub, sigma, s_idx):
        return cma.CMAEvolutionStrategy(
            center_sub,
            sigma,
            {
                "popsize": a.popsize,
                "seed": a.seed + 10007 * s_idx,
                "bounds": [-3.5, 3.5],
                "verb_disp": 0,
                "verb_log": 0,
            },
        )

    es = _new_es(x0[active_idx], a.sigma0, 0)
    gens_done = 0

    for g in range(a.gens):
        if es.stop():
            restarts += 1
            best_z = np.asarray(best_pool[0][1], dtype=np.float64)
            center_sub = np.clip(best_z[active_idx] + rng.normal(0.0, 0.35, size=len(active_idx)), -3.0, 3.0)
            es = _new_es(center_sub, a.sigma0, restarts)
            print(f"gen {g}: CMA-ES warm restart #{restarts}", flush=True)

        xs_sub = es.ask()
        xs_full = _embed(xs_sub)
        losses_j, metrics_j = eval_batch(jnp.asarray(xs_full, dtype=jnp.float64))
        losses = [float(v) for v in np.asarray(losses_j)]
        metrics_np = {k: np.asarray(v) for k, v in metrics_j.items()}
        es.tell(xs_sub, losses)
        gens_done = g + 1

        for i, (z, loss) in enumerate(zip(xs_full, losses)):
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
                "swim1b_brms", "swim1_cyc", "swim1_wquad", "swim1b_fwd",
                "swim1_freq", "swim1_band", "swim2_brms", "swim2_fwd",
            )
        }
        print(f"gen {g} (r{restarts}) best {b_loss:.2f} {disp} t {elapsed:.0f}s", flush=True)

        if g % 5 == 0 or g == a.gens - 1 or (a.train_seconds > 0 and elapsed >= a.train_seconds):
            payload = {
                "stage": "H3.1_boyle2012_h12",
                "control_mode": a.control_mode,
                "medium": a.medium,
                "proprio_mode": "boyle2012",
                "avb_pA": a.avb_pA,
                "pvc_pA": a.pvc_pA,
                "chemo_tonic_min": a.chemo_tonic_min,
                "head_boost": bool(a.head_boost),
                "init_from": a.init_from,
                "init_mode": a.init_mode,
                "freeze_motor": bool(a.freeze_motor),
                "free_params": [priors[int(i)].name for i in active_idx],
                "frozen_params": frozen_names,
                "freeze_reason": freeze_reason,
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
