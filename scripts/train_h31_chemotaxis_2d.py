"""GPU-batched CMA-ES trainer: Pure 0 pA 2D Spatial Chemotaxis & Bilateral Weathervane Steering (CHE-02 + MOV-03).

Warm-starts from our qualified 0.80 Hz pure-chemosensory SI agar crawler R2-head_active (bio_agar_head_active_seed112.json)
and places it in paired 2D Gaussian diacetyl plumes (ChemicalWorld, sampled causally at the swinging anterior nose tip
via sensory_head_position in embodied_sensory.py):
  - LEFT  plume: peak 4.0 uM at (+1.8 mm, +1.4 mm), width 1.6 mm -> must curve LEFT  (+y) toward peak.
  - RIGHT plume: peak 4.0 uM at (+1.8 mm, -1.4 mm), width 1.6 mm -> must curve RIGHT (-y) toward peak.
  - FLAT  control: uniform 1.5 uM diacetyl bath (zero spatial gradient) -> must crawl forward & STRAIGHT.

Biophysical mechanism (Iino & Yoshida 2009; Izquierdo & Lockery 2010):
  - No artificial bearing/distance ever enters the brain; only scalar nose-tip C(x_head, y_head) drives AWA
    with phasic dC/dt = receptor - adapted (tau_rec=0.1s, tau_adapt=2.0s tuned to 0.80 Hz head sweeps) plus
    sustained tonic plateau (chemo_tonic_min=0.15).
  - Phase-locked dC/dt through real Cook 2019 / Fenyves 2020 AWA -> AIY/AIZ -> RIA -> SMDD/SMDV & RMDD/RMDV
    synapses amplifies whichever dorsal/ventral head motor neuron is active during upswings toward the peak.

All 194 H3.1 CORE single-cell params, Bridge v3, all 2,921 Fenyves signed edges, Wang 2024 NMJ signs,
bias_pA = 0.0, injected_current = 0 pA, and SI Lighthill agar mechanics remain 100% frozen. All 63 circuit params float.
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
    circuit_priors_chemotaxis,
    circuit_priors_chemotaxis_awc,
    decode_circuit_z,
    rollout_h31_worm,
)
from r_elegans.brain.conductance_network_h31 import H31NetworkConfig, build_h31_network_from_core_sample
from train_h31_realistic_agar import window_bio_agar_metrics
from train_h31_swim_stage1b import save_atomic


def make_2d_diacetyl_plume(
    x_mm: float,
    y_mm: float,
    *,
    peak_um: float = 4.0,
    width_mm: float = 1.6,
    onset_s: float = 0.2,
) -> ChemicalWorld:
    """2D SI Gaussian diacetyl plume (channel 0 = AWA); NaCl held at 50 mM neutral background."""

    return ChemicalWorld(
        source_position_m=jnp.array([[x_mm * 1e-3, y_mm * 1e-3], [0.0, 0.0], [0.0, 0.0]], dtype=jnp.float64),
        width_m=jnp.array([width_mm * 1e-3, 1.0, 1.0], dtype=jnp.float64),
        background_um=jnp.array([0.0, 0.0, 50000.0], dtype=jnp.float64),
        peak_um=jnp.array([peak_um, 0.0, 0.0], dtype=jnp.float64),
        onset_s=jnp.array([onset_s, 1e6, 1e6], dtype=jnp.float64),
        washout_s=jnp.array([1e6, 2e6, 2e6], dtype=jnp.float64),
    )


def make_2d_plume(
    x_mm: float,
    y_mm: float,
    *,
    peak_um: float = 4.0,
    width_mm: float = 1.6,
    onset_s: float = 0.2,
    plume_mode: str = "diacetyl",
    carrier_diacetyl_um: float = 2.5,
    awc_pre_adapted: bool = False,
) -> ChemicalWorld:
    """2D SI Gaussian odor plume: either channel-0 diacetyl (AWA) or channel-1 benzaldehyde (AWC) over uniform AWA carrier.

    Connectome basis (Cook 2019 / Hendricks 2012): AWA has zero direct synapses onto RIA, whereas AWC has direct
    excitatory AWCL->RIAL (0.086 nS) + AWCR->RIAL (0.061 nS) plus double-inhibitory AWC -| AIY -| RIA disinhibition
    and bidirectional signed dC/dt conductance (E=-80 mV upswing, E=0 mV downswing). When `awc_pre_adapted=True`,
    channel-1 benzaldehyde starts at t=0.0 s (plate-adapted, zero step transient) so head sweeps produce pure
    zero-mean +/- dC_bz/dt oscillations from t=0.5 s onward while NO-ODOR remains 0 uM.
    """

    if plume_mode == "diacetyl":
        return make_2d_diacetyl_plume(x_mm, y_mm, peak_um=peak_um, width_mm=width_mm, onset_s=onset_s)
    if plume_mode == "awc_benzaldehyde":
        on_awa = onset_s if carrier_diacetyl_um > 0.0 else 1e6
        on_awc = (0.0 if awc_pre_adapted else onset_s) if peak_um > 0.0 else 1e6
        return ChemicalWorld(
            source_position_m=jnp.array([[0.0, 0.0], [x_mm * 1e-3, y_mm * 1e-3], [0.0, 0.0]], dtype=jnp.float64),
            width_m=jnp.array([1.0, width_mm * 1e-3, 1.0], dtype=jnp.float64),
            background_um=jnp.array([0.0, 0.0, 50000.0], dtype=jnp.float64),
            peak_um=jnp.array([carrier_diacetyl_um, peak_um, 0.0], dtype=jnp.float64),
            onset_s=jnp.array([on_awa, on_awc, 1e6], dtype=jnp.float64),
            washout_s=jnp.array([1e6, 1e6, 2e6], dtype=jnp.float64),
        )
    raise ValueError(f"Unknown plume_mode: {plume_mode!r}")


def make_chemotaxis_worlds(
    x_mm: float = 1.8,
    y_mm: float = 1.4,
    peak_um: float = 4.0,
    width_mm: float = 1.6,
    *,
    plume_mode: str = "diacetyl",
    awc_pre_adapted: bool = False,
) -> tuple[ChemicalWorld, ChemicalWorld, ChemicalWorld, ChemicalWorld]:
    """Paired LEFT (+y), RIGHT (-y), zero-gradient FLAT uniform bath, and NO-ODOR quiet control worlds."""

    w_left = make_2d_plume(x_mm, +y_mm, peak_um=peak_um, width_mm=width_mm, plume_mode=plume_mode, awc_pre_adapted=awc_pre_adapted)
    w_right = make_2d_plume(x_mm, -y_mm, peak_um=peak_um, width_mm=width_mm, plume_mode=plume_mode, awc_pre_adapted=awc_pre_adapted)
    w_flat = make_2d_plume(0.0, 0.0, peak_um=1.5, width_mm=1000.0, plume_mode=plume_mode, awc_pre_adapted=awc_pre_adapted)
    w_zero = make_2d_plume(0.0, 0.0, peak_um=0.0, width_mm=1000.0, plume_mode=plume_mode, carrier_diacetyl_um=0.0, awc_pre_adapted=awc_pre_adapted)
    return w_left, w_right, w_flat, w_zero


AWC_RIA_STEERING_PARAMS: tuple[str, ...] = (
    "ria_steer_gain_nS",
    "ria_tau_s",
    "ria_gate_slope",
    "awc_phasic_gain_nS",
    "rel_off_AWC_mV",
    "rel_off_head_motor",
    "nmj_release_offset_head_mV",
    "nmj_gain_SMDD",
    "nmj_gain_SMDV",
    "nmj_gain_RMDD",
    "nmj_gain_RMDV",
)

AWC_RIA_STEERING_SMOOTH_PARAMS: tuple[str, ...] = AWC_RIA_STEERING_PARAMS + (
    "muscle_slope",
    "release_slope_mV",
)


def apply_chemo_steer_init(
    z_parent: np.ndarray, priors, *, enable_ria: bool = False, enable_awc: bool = False, plume_mode: str = "diacetyl"
) -> np.ndarray:
    """Keep R2-head_active's 0.80 Hz crawling CPG intact while initializing AWC OFF-cell + RIA nrD/nrV steering.

    When `enable_awc=True`, ALL 63 R2-head_active crawling parameters (including chemo_tonic_logit for the uniform
    AWA diacetyl carrier!) stay 100% verbatim so R2's 0.80 Hz / +0.227 BL/s / 0.404 rad head-sweeping crawl and
    0.004 rad NO-ODOR silence survive gen 0 untouched, while the 5 new AWC+RIA params initialize at the locally-
    verified +0.50 mm gen-0 lateral separation operating point.
    """

    idx = {p.name: i for i, p in enumerate(priors)}
    z = np.zeros(len(priors), dtype=np.float64)
    n_copy = min(len(z_parent), len(priors))
    z[:n_copy] = np.asarray(z_parent[:n_copy], dtype=np.float64)
    if not enable_awc:
        # Legacy diacetyl-plume init: unlock phasic dC/dt on channel 0 and inter->head coupling
        z[idx["chemo_tonic_logit"]] = min(float(z[idx["chemo_tonic_logit"]]), -0.8)
        z[idx["chem_inter_to_head"]] = max(float(z[idx["chem_inter_to_head"]]), 1.2)
    if enable_ria and "ria_steer_gain_nS" in idx:
        z[idx["ria_steer_gain_nS"]] = -2.0 if enable_awc else 1.0  # -5.0 nS locally verified +0.50 mm gen-0 lat_sep
        z[idx["ria_tau_s"]] = -1.0  # ~0.36 s: fast adaptation past DC onset while passing 0.80 Hz head sweeps
        z[idx["ria_gate_slope"]] = 0.0
    if enable_awc and "awc_phasic_gain_nS" in idx:
        z[idx["awc_phasic_gain_nS"]] = 0.77  # ~12.0 nS -> strong AWC->RIA contrast on +/-0.05 dC_bz/dt sweeps
        z[idx["rel_off_AWC_mV"]] = -0.40     # +8.0 mV above V_rest -> quiet at NO-ODOR, active on down-gradient sweeps
    return np.clip(z, -3.45, 3.45)


def score_chemotaxis_2d_jax(
    z: jnp.ndarray,
    assets: WormStaticAssets,
    priors,
    w_left: ChemicalWorld,
    w_right: ChemicalWorld,
    w_flat: ChemicalWorld,
    w_zero: ChemicalWorld | None = None,
    *,
    src_x_mm: float = 1.8,
    src_y_mm: float = 1.4,
    chemo_tonic_min: float = 0.15,
    enable_ria_compartments: bool = False,
    enable_awc_steering: bool = False,
    smooth_penalty: bool = False,
    steer_priority: bool = False,
    sym_balance: bool = False,
    include_far_plumes: bool = False,
    plume_mode: str = "diacetyl",
    peak_um: float = 4.0,
    dt_s: float = 0.004,
    n_steps: int = 3750,
    n_steps_zero: int = 1500,
    brain_substeps: int = 20,
    stride: int = 5,
):
    """Score one z [63, 66, or 68] on paired LEFT (+y), RIGHT (-y), FLAT, and optional NO-ODOR 2D arenas (0 pA injected)."""

    vals = decode_circuit_z(z, priors)
    sample_dt = dt_s * stride

    def _roll(w, n_st=n_steps):
        return rollout_h31_worm(
            vals, assets, w, dt_s=dt_s, n_steps=n_st, brain_substeps=brain_substeps,
            enable_ria_compartments=enable_ria_compartments,
            enable_awc_steering=enable_awc_steering,
            stride=stride, return_diagnostics=True, chemo_tonic_min=chemo_tonic_min,
        )

    a_l, p_l, h_l, c_l, hv_l, dv_l = _roll(w_left)
    a_r, p_r, h_r, c_r, hv_r, dv_r = _roll(w_right)
    a_f, p_f, h_f, c_f, hv_f, dv_f = _roll(w_flat)

    # Quiet no-odor control (prevents autonomous crawling cheat under zero_chemical)
    if w_zero is not None:
        a_z, p_z, h_z, c_z, hv_z, dv_z = _roll(w_zero, n_st=n_steps_zero)
        m_z = window_bio_agar_metrics(
            a_z, p_z, h_z, c_z, hv_z, dv_z, int(round(1.0 / sample_dt)), int(a_z.shape[0]), sample_dt, f_lo=0.35, f_hi=1.40
        )
        zero_rng = m_z["max_rng"]
        r_over = jnp.maximum(0.0, zero_rng - 0.008)
        zero_loss = (
            45.0 * jnp.tanh(((r_over / 0.03) ** 2) / 10.0)
            + 65.0 * jnp.tanh(jnp.maximum(0.0, zero_rng - 0.02) / 0.25)
        )
        quiet_gate = 0.25 + 0.75 * jnp.exp(-jnp.maximum(0.0, zero_rng - 0.02) / 0.12)
    else:
        zero_rng = jnp.asarray(0.0, dtype=jnp.float64)
        zero_loss = jnp.asarray(0.0, dtype=jnp.float64)
        quiet_gate = jnp.asarray(1.0, dtype=jnp.float64)

    # Positions in mm (body length = 1.0 mm)
    pm_l = p_l * 1e3
    pm_r = p_r * 1e3
    pm_f = p_f * 1e3
    tgt_l = jnp.array([src_x_mm, +src_y_mm], dtype=jnp.float64)
    tgt_r = jnp.array([src_x_mm, -src_y_mm], dtype=jnp.float64)
    dist0 = jnp.sqrt(src_x_mm ** 2 + src_y_mm ** 2)

    d_l = jnp.sqrt(jnp.sum((pm_l - tgt_l[None, :]) ** 2, axis=1) + 1e-12)
    d_r = jnp.sqrt(jnp.sum((pm_r - tgt_r[None, :]) ** 2, axis=1) + 1e-12)

    # End, best (closest approach), and time-averaged chemotaxis indices in (-inf, 1]
    ci_end_l = (dist0 - d_l[-1]) / dist0
    ci_end_r = (dist0 - d_r[-1]) / dist0
    ci_best_l = (dist0 - jnp.min(d_l)) / dist0
    ci_best_r = (dist0 - jnp.min(d_r)) / dist0
    ci_mean_l = (dist0 - jnp.mean(d_l[int(round(3.0 / sample_dt)) :])) / dist0
    ci_mean_r = (dist0 - jnp.mean(d_r[int(round(3.0 / sample_dt)) :])) / dist0

    # Signed lateral steering toward each target (mm): positive = steered toward peak!
    lat_l = pm_l[-1, 1]
    lat_r = -pm_r[-1, 1]
    lat_sep = pm_l[-1, 1] - pm_r[-1, 1]  # bilateral separation in mm
    lat_min = jnp.minimum(lat_l, lat_r)
    ci_min = jnp.minimum(ci_end_l, ci_end_r)
    ci_best_min = jnp.minimum(ci_best_l, ci_best_r)

    # Mid-trajectory heading turn toward left (+sin h) vs right (-sin h)
    i_m0 = int(round(3.0 / sample_dt))
    i_m1 = int(round(11.0 / sample_dt))
    hd_l = jnp.mean(jnp.sin(h_l[i_m0:i_m1] - h_l[0]))
    hd_r = -jnp.mean(jnp.sin(h_r[i_m0:i_m1] - h_r[0]))
    hd_min = jnp.minimum(hd_l, hd_r)

    # FLAT uniform-bath control: must crawl forward and STRAIGHT (prevents hard-coded turning bias!)
    flat_x = pm_f[-1, 0]
    flat_abs_y = jnp.abs(pm_f[-1, 1])
    flat_abs_h = jnp.abs(h_f[-1] - h_f[0])
    flat_max_abs_y = jnp.max(jnp.abs(pm_f[:, 1]))

    # Biological gait quality on FLAT (3.0 s .. end)
    m_f = window_bio_agar_metrics(a_f, p_f, h_f, c_f, hv_f, dv_f, i_m0, int(a_f.shape[0]), sample_dt, f_lo=0.35, f_hi=1.40)

    # Smooth bilateral chemotaxis objective (equal + worst-side bottleneck so BOTH left & right must steer!)
    dist_loss = (
        22.0 * (jnp.maximum(0.0, 0.85 - ci_end_l) ** 2 + jnp.maximum(0.0, 0.85 - ci_end_r) ** 2)
        + 26.0 * jnp.maximum(0.0, 0.80 - ci_min) ** 2
        + 14.0 * (jnp.maximum(0.0, 0.85 - ci_best_l) ** 2 + jnp.maximum(0.0, 0.85 - ci_best_r) ** 2)
        + 12.0 * jnp.maximum(0.0, 0.80 - ci_best_min) ** 2
        - 18.0 * (ci_mean_l + ci_mean_r)
    )
    if steer_priority:
        # Dominant bilateral lateral steering reward + realistic 0.25 rad head_brms floor (prevents C5 gait_loss
        # override where shutting off AWC to raise flat_head_brms 0.26 -> 0.31 outweighed early lateral separation)
        steer_loss = (
            30.0 * (jnp.maximum(0.0, 1.1 - lat_l) ** 2 + jnp.maximum(0.0, 1.1 - lat_r) ** 2)
            + 42.0 * jnp.maximum(0.0, 1.0 - lat_min) ** 2
            - 42.0 * quiet_gate * jnp.minimum(lat_sep, 3.6)
            - 28.0 * quiet_gate * (hd_l + hd_r)
            - 24.0 * quiet_gate * hd_min
            + 6.0 * (jnp.maximum(0.0, 1.5 - pm_l[-1, 0]) / 0.5) ** 2
            + 6.0 * (jnp.maximum(0.0, 1.5 - pm_r[-1, 0]) / 0.5) ** 2
        )
        head_floor = 0.25
        head_w = 10.0
    else:
        steer_loss = (
            18.0 * (jnp.maximum(0.0, 1.0 - lat_l) ** 2 + jnp.maximum(0.0, 1.0 - lat_r) ** 2)
            + 24.0 * jnp.maximum(0.0, 0.90 - lat_min) ** 2
            - 16.0 * quiet_gate * jnp.minimum(lat_sep, 3.2)
            - 14.0 * quiet_gate * (hd_l + hd_r)
            - 12.0 * quiet_gate * hd_min
        )
        head_floor = 0.38
        head_w = 22.0
    if sym_balance:
        # Eliminate residual FLAT drift (C12: y=-0.22 mm RIGHT) and boost weaker-side bilateral symmetry
        flat_loss = (
            38.0 * (jnp.maximum(0.0, flat_abs_y - 0.08) / 0.25) ** 2
            + 20.0 * (jnp.maximum(0.0, flat_max_abs_y - 0.16) / 0.30) ** 2
            + 20.0 * (jnp.maximum(0.0, flat_abs_h - 0.12) / 0.25) ** 2
            + 12.0 * (jnp.maximum(0.0, 1.8 - flat_x) / 0.6) ** 2
        )
        steer_loss = steer_loss + 32.0 * jnp.maximum(0.0, 0.55 - lat_min) ** 2
    else:
        flat_loss = (
            16.0 * (jnp.maximum(0.0, flat_abs_y - 0.15) / 0.35) ** 2
            + 10.0 * (jnp.maximum(0.0, flat_max_abs_y - 0.25) / 0.40) ** 2
            + 10.0 * (jnp.maximum(0.0, flat_abs_h - 0.20) / 0.35) ** 2
            + 12.0 * (jnp.maximum(0.0, 1.8 - flat_x) / 0.6) ** 2
        )
    gait_loss = (
        8.0 * (jnp.maximum(0.0, 0.45 - m_f["adj_wquad"]) / 0.25) ** 2
        + 6.0 * (jnp.maximum(0.0, 0.25 - m_f["min_reg_brms"]) / 0.12) ** 2
        + head_w * (jnp.maximum(0.0, head_floor - m_f["head_brms"]) / 0.14) ** 2
        + 6.0 * (jnp.maximum(0.0, m_f["max_rng"] - 1.35) / 0.15) ** 2
        + 5.0 * (jnp.maximum(0.0, 0.55 - m_f["band_frac"]) / 0.25) ** 2
    )
    prior_pen = 0.01 * 0.5 * jnp.sum(z * z)
    if smooth_penalty:
        # Prevent razor-sharp stiffness on muscle_slope, release_slope_mV (C10 pinned at 1.67 mV, z=-3.50),
        # nmj_gain_VD (C10 pinned at 0.083, z=-3.48), and ria_gate_slope that degrades repro_diff & dt/2 convergence
        smooth_pen = (
            10.0 * (jnp.maximum(0.0, 0.14 - vals[62]) / 0.04) ** 2
            + 12.0 * (jnp.maximum(0.0, 2.2 - vals[37]) / 0.5) ** 2
            + 6.0 * (jnp.maximum(0.0, 0.20 - vals[56]) / 0.08) ** 2
        )
        if enable_ria_compartments and vals.shape[0] >= 66:
            smooth_pen = smooth_pen + 6.0 * (jnp.maximum(0.0, vals[65] - 7.0) / 2.5) ** 2
    else:
        smooth_pen = jnp.asarray(0.0, dtype=jnp.float64)
    if include_far_plumes:
        # Prevent unseen FAR_LEFT/FAR_RIGHT stall (CHV2_s1 FAR_RIGHT stalled at max_rng=0.006 rad)
        w_fl = make_2d_plume(2.6, +2.0, peak_um=peak_um, width_mm=2.0, plume_mode=plume_mode, awc_pre_adapted=enable_awc_steering)
        w_fr = make_2d_plume(2.6, -2.0, peak_um=peak_um, width_mm=2.0, plume_mode=plume_mode, awc_pre_adapted=enable_awc_steering)
        _, p_fl, _, _, _, _ = _roll(w_fl)
        _, p_fr, _, _, _, _ = _roll(w_fr)
        pm_fl, pm_fr = p_fl * 1e3, p_fr * 1e3
        tgt_fl = jnp.array([2.6, +2.0], dtype=jnp.float64)
        tgt_fr = jnp.array([2.6, -2.0], dtype=jnp.float64)
        d0_far = jnp.sqrt(2.6 ** 2 + 2.0 ** 2)
        ci_fl = (d0_far - jnp.min(jnp.sqrt(jnp.sum((pm_fl - tgt_fl[None, :]) ** 2, axis=1) + 1e-12))) / d0_far
        ci_fr = (d0_far - jnp.min(jnp.sqrt(jnp.sum((pm_fr - tgt_fr[None, :]) ** 2, axis=1) + 1e-12))) / d0_far
        far_sep = pm_fl[-1, 1] - pm_fr[-1, 1]
        far_loss = (
            28.0 * (jnp.maximum(0.0, 0.50 - ci_fl) ** 2 + jnp.maximum(0.0, 0.50 - ci_fr) ** 2)
            + 20.0 * jnp.maximum(0.0, 0.90 - far_sep) ** 2
            + 12.0 * (jnp.maximum(0.0, 1.5 - pm_fl[-1, 0]) / 0.5) ** 2
            + 12.0 * (jnp.maximum(0.0, 1.5 - pm_fr[-1, 0]) / 0.5) ** 2
        )
    else:
        far_loss = jnp.asarray(0.0, dtype=jnp.float64)
    total = zero_loss + dist_loss + steer_loss + flat_loss + gait_loss + prior_pen + smooth_pen + far_loss

    finite_ok = (
        jnp.isfinite(total)
        & jnp.all(jnp.isfinite(pm_l))
        & jnp.all(jnp.isfinite(pm_r))
        & jnp.all(jnp.isfinite(pm_f))
    )
    total = jnp.where(finite_ok, total, 1e5)

    passed = (
        finite_ok
        & (zero_rng < 0.03)
        & (ci_end_l >= 0.45)
        & (ci_end_r >= 0.45)
        & (lat_l >= 0.45)
        & (lat_r >= 0.45)
        & (flat_abs_y <= 0.40)
        & (flat_x >= 1.50)
        & (m_f["adj_wquad"] >= 0.35)
    )

    out = {
        "loss": total,
        "passed": passed.astype(jnp.float64),
        "zero_rng": zero_rng,
        "ci_L": ci_end_l,
        "ci_R": ci_end_r,
        "ci_best_L": ci_best_l,
        "ci_best_R": ci_best_r,
        "lat_L_mm": lat_l,
        "lat_R_mm": lat_r,
        "lat_sep_mm": lat_sep,
        "hd_L": hd_l,
        "hd_R": hd_r,
        "flat_x_mm": flat_x,
        "flat_y_mm": pm_f[-1, 1],
        "flat_h_rad": h_f[-1] - h_f[0],
        "flat_freq": m_f["dom_freq"],
        "flat_wquad": m_f["adj_wquad"],
        "flat_brms": m_f["min_reg_brms"],
        "flat_head_brms": m_f["head_brms"],
        "prior_pen": prior_pen,
    }
    return total, out


def main() -> None:
    import cma

    ap = argparse.ArgumentParser()
    ap.add_argument("--init-from", required=True, help="Qualified pure-chemosensory agar crawler (e.g. R2-head_active)")
    ap.add_argument("--init-mode", choices=("exact", "chemo_steer"), default="chemo_steer")
    ap.add_argument("--ria-compartments", action="store_true", help="Enable opt-in Hendricks 2012 RIA nrD/nrV compartments (66 free params)")
    ap.add_argument("--awc-steering", action="store_true", help="Enable opt-in Chalasani 2007 AWC OFF-cell steering (independent awc_phasic_gain_nS & rel_off_AWC_mV, plate-adapted t=0; 68 free params)")
    ap.add_argument("--freeze-crawl", action="store_true", help="Stage 1: freeze 57 crawling/AWA/cord params at R2/C4 and optimize ONLY the 11 AWC/RIA/head steering params")
    ap.add_argument("--freeze-crawl-smooth", action="store_true", help="Polish stage: freeze 55 crawling/AWA/cord params and optimize 13 params (11 AWC/RIA/head + muscle_slope + release_slope_mV) to remove stiffness")
    ap.add_argument("--steer-priority", action="store_true", help="Reweight objective so lateral steering dominates gait_loss (head_brms floor 0.25 rad, 2.5x steer reward)")
    ap.add_argument("--sym-balance", action="store_true", help="Stronger FLAT centering (eliminates -0.22 mm drift) and weaker-side bilateral symmetry reward")
    ap.add_argument("--include-far-plumes", action="store_true", help="Include FAR_LEFT/FAR_RIGHT (2.6, +/-2.0 mm, w=2.0 mm) 15 s rollouts in training loss")
    ap.add_argument("--plume-mode", choices=("diacetyl", "awc_benzaldehyde"), default="diacetyl", help="diacetyl=channel-0 AWA plume; awc_benzaldehyde=channel-1 AWC benzaldehyde plume over uniform AWA carrier")
    ap.add_argument("--core-fit", default=None)
    ap.add_argument("--core-index", type=int, default=0)
    ap.add_argument("--src-x-mm", type=float, default=1.8)
    ap.add_argument("--src-y-mm", type=float, default=1.4)
    ap.add_argument("--peak-um", type=float, default=4.0)
    ap.add_argument("--width-mm", type=float, default=1.6)
    ap.add_argument("--chemo-tonic-min", type=float, default=0.15)
    ap.add_argument("--popsize", type=int, default=128)
    ap.add_argument("--gens", type=int, default=20000)
    ap.add_argument("--train-seconds", type=float, default=10800.0)
    ap.add_argument("--sigma0", type=float, default=0.45)
    ap.add_argument("--seed", type=int, default=142)
    ap.add_argument("--dt-s", type=float, default=0.004)
    ap.add_argument("--n-steps", type=int, default=3750)
    ap.add_argument("--n-steps-zero", type=int, default=1500)
    ap.add_argument("--brain-substeps", type=int, default=20)
    ap.add_argument("--stride", type=int, default=5)
    ap.add_argument("--keep", type=int, default=50)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    os.makedirs(a.out, exist_ok=True)
    if a.awc_steering:
        assert a.ria_compartments, "--awc-steering requires --ria-compartments"
        priors = circuit_priors_chemotaxis_awc()
    else:
        priors = circuit_priors_chemotaxis() if a.ria_compartments else circuit_priors()
    d_init = json.load(open(a.init_from))
    z_parent = np.asarray(d_init["candidates"][0]["z"], dtype=np.float64)
    x0 = (
        apply_chemo_steer_init(
            z_parent, priors, enable_ria=a.ria_compartments, enable_awc=a.awc_steering, plume_mode=a.plume_mode
        )
        if a.init_mode == "chemo_steer"
        else np.pad(z_parent[: min(len(z_parent), len(priors))], (0, max(0, len(priors) - len(z_parent))))
    )
    core_fit = a.core_fit or d_init["core_fit"]
    core_index = int(d_init.get("core_index", a.core_index))
    smooth_pen = a.plume_mode == "awc_benzaldehyde"

    assert not (a.freeze_crawl and a.freeze_crawl_smooth), "choose at most one of --freeze-crawl / --freeze-crawl-smooth"
    if a.freeze_crawl:
        assert a.awc_steering, "--freeze-crawl requires --awc-steering"
        active_idx = [i for i, p in enumerate(priors) if p.name in AWC_RIA_STEERING_PARAMS]
        frozen_names = [p.name for p in priors if p.name not in AWC_RIA_STEERING_PARAMS]
        free_names = [priors[i].name for i in active_idx]
        freeze_reason = (
            "Stage 1 pure lateral steering wakeup: 57 R2/C4 crawling/AWA/cord params held verbatim so "
            "0.80 Hz / +0.227 BL/s / 0.404 rad head sweep and 0.004 rad NO-ODOR cannot collapse or cheat by braking, "
            "while 11 AWC/RIA/head steering params float freely; followed immediately by Stage 2 full 68/68 unfreeze (0 fixed)."
        )
    elif a.freeze_crawl_smooth:
        assert a.awc_steering, "--freeze-crawl-smooth requires --awc-steering"
        active_idx = [i for i, p in enumerate(priors) if p.name in AWC_RIA_STEERING_SMOOTH_PARAMS]
        frozen_names = [p.name for p in priors if p.name not in AWC_RIA_STEERING_SMOOTH_PARAMS]
        free_names = [priors[i].name for i in active_idx]
        freeze_reason = (
            "Short stiffness-removal polish on C6-steer-11d: 55 R2/C6 crawling/AWA/cord params held verbatim while "
            "11 AWC/RIA/head steering params plus muscle_slope (frozen at 0.0615, z=-2.95) and release_slope_mV "
            "(1.70 mV) float gently to eliminate repro_diff/dt2 stiffness; followed immediately by full 68/68 unfreeze (0 fixed)."
        )
    else:
        active_idx = list(range(len(priors)))
        frozen_names = []
        free_names = [p.name for p in priors]
        freeze_reason = None

    d_core = json.load(open(core_fit))
    sample = sample_from_fit(d_core, core_index)
    base_net, bridge_meta = build_h31_network_from_core_sample(sample, H31NetworkConfig())
    assets = build_worm_static_assets(base_net, medium="agar", proprio_mode="boyle2012")
    w_left, w_right, w_flat, w_zero = make_chemotaxis_worlds(
        a.src_x_mm, a.src_y_mm, a.peak_um, a.width_mm, plume_mode=a.plume_mode, awc_pre_adapted=a.awc_steering
    )

    print(
        f"2D Spatial Chemotaxis trainer (0 pA) | plume_mode={a.plume_mode} | ria={a.ria_compartments} awc={a.awc_steering} | "
        f"init={a.init_mode}({os.path.basename(a.init_from)}) | "
        f"plume=(+{a.src_x_mm},+/-{a.src_y_mm})mm peak={a.peak_um}uM w={a.width_mm}mm | tonic_min={a.chemo_tonic_min} | "
        f"{len(active_idx)}/{len(priors)} free ({len(frozen_names)} frozen) | device={jax.devices()[0]} | popsize={a.popsize} steps=3x{a.n_steps}+{a.n_steps_zero} train_s={a.train_seconds:.0f}",
        flush=True,
    )

    @jax.jit
    def eval_batch(z_batch: jnp.ndarray):
        return jax.vmap(
            lambda z: score_chemotaxis_2d_jax(
                z, assets, priors, w_left, w_right, w_flat, w_zero,
                src_x_mm=a.src_x_mm, src_y_mm=a.src_y_mm,
                chemo_tonic_min=a.chemo_tonic_min,
                enable_ria_compartments=a.ria_compartments,
                enable_awc_steering=a.awc_steering,
                smooth_penalty=smooth_pen,
                steer_priority=a.steer_priority,
                sym_balance=a.sym_balance,
                include_far_plumes=a.include_far_plumes,
                plume_mode=a.plume_mode,
                peak_um=a.peak_um,
                dt_s=a.dt_s, n_steps=a.n_steps, n_steps_zero=a.n_steps_zero,
                brain_substeps=a.brain_substeps, stride=a.stride,
            )
        )(z_batch)

    t0 = time.time()
    probe = np.repeat(x0[None, :], a.popsize, axis=0)
    l0_b, m0_b = eval_batch(jnp.asarray(probe, dtype=jnp.float64))
    jax.block_until_ready(l0_b)
    disp_keys = (
        "loss", "passed", "zero_rng", "ci_L", "ci_R", "lat_L_mm", "lat_R_mm", "lat_sep_mm",
        "hd_L", "hd_R", "flat_x_mm", "flat_y_mm", "flat_head_brms", "flat_freq",
    )
    m0_disp = {k: round(float(np.asarray(m0_b[k])[0]), 4) for k in disp_keys}
    print(f"JIT compiled in {time.time() - t0:.1f}s | init baseline: {m0_disp}", flush=True)

    rng = np.random.default_rng(a.seed)
    restarts = 0
    best_pool: list[tuple[float, list[float], dict[str, float]]] = [
        (float(np.asarray(l0_b)[0]), [float(v) for v in x0], {k: float(np.asarray(m0_b[k])[0]) for k in m0_b})
    ]
    out_path = os.path.join(a.out, f"chemotaxis_2d_seed{a.seed}.json")

    def _embed(xs_sub):
        if len(active_idx) == len(priors):
            return np.asarray(xs_sub, dtype=np.float64)
        full = np.repeat(x0[None, :], len(xs_sub), axis=0)
        full[:, active_idx] = np.asarray(xs_sub, dtype=np.float64)
        return full

    def _new_es(center_sub, sigma, s_idx):
        return cma.CMAEvolutionStrategy(
            center_sub, sigma,
            {"popsize": a.popsize, "seed": a.seed + 10007 * s_idx, "bounds": [-3.5, 3.5], "verb_disp": 0, "verb_log": 0},
        )

    es = _new_es(x0[active_idx], a.sigma0, 0)
    gens_done = 0

    for g in range(a.gens):
        if es.stop():
            restarts += 1
            best_z = np.asarray(best_pool[0][1], dtype=np.float64)
            center = np.clip(best_z[active_idx] + rng.normal(0.0, 0.30, size=len(active_idx)), -3.0, 3.0)
            es = _new_es(center, a.sigma0, restarts)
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
        disp = {k: round(b_m[k], 4) for k in disp_keys}
        print(f"gen {g} (r{restarts}) best {b_loss:.2f} {disp} t {elapsed:.0f}s", flush=True)

        if g % 5 == 0 or g == a.gens - 1 or (a.train_seconds > 0 and elapsed >= a.train_seconds):
            payload = {
                "stage": "H3.1_chemotaxis_2d",
                "control_mode": "sensory",
                "medium": "agar",
                "proprio_mode": "boyle2012",
                "plume_mode": a.plume_mode,
                "smooth_penalty": bool(smooth_pen),
                "steer_priority": bool(a.steer_priority),
                "sym_balance": bool(a.sym_balance),
                "include_far_plumes": bool(a.include_far_plumes),
                "enable_ria_compartments": bool(a.ria_compartments),
                "enable_awc_steering": bool(a.awc_steering),
                "freeze_crawl": bool(a.freeze_crawl),
                "freeze_crawl_smooth": bool(a.freeze_crawl_smooth),
                "free_params": free_names,
                "frozen_params": frozen_names,
                "freeze_reason": freeze_reason,
                "chemo_tonic_min": a.chemo_tonic_min,
                "init_from": a.init_from,
                "init_mode": a.init_mode,
                "arena": {
                    "src_x_mm": a.src_x_mm,
                    "src_y_mm": a.src_y_mm,
                    "peak_um": a.peak_um,
                    "width_mm": a.width_mm,
                },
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
