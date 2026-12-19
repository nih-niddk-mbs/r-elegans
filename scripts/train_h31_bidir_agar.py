"""GPU-batched CMA-ES trainer: Unified Bi-Directional Forward (MOV-01) + Stop + Backward Reversal (MOV-02) Worm.

Uses the exact anatomical mirror symmetry of the C. elegans ventral nerve cord (White 1986; Boyle 2012):
  - Forward crawling (AVB + PVC command):  DB01..07 / VB01..11 with posterior-shifted stretch (centers - 0.16 BL)
    -> head-to-tail traveling wave (adj_wquad >= +0.40, fwd >= +0.15 BL/s).
  - Backward reversal (AVA command):       DA01..09 / VA01..12 with anterior-shifted stretch (centers + 0.16 BL)
    -> tail-to-head traveling wave (adj_wquad <= -0.40, fwd <= -0.15 BL/s).
  - Quiet rest / stop (0 pA command):      dead silent (< 0.02 rad) before, between, and during 8-24 s No-Cue.

All 194 H3.1 CORE single-cell params, Bridge v3, all 2,921 Fenyves signed edges, Wang 2024 NMJ signs,
bias_pA = 0.0, and SI Lighthill agar mechanics remain 100% frozen. All 67 circuit params float freely (0 fixed).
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
    circuit_priors_bidir,
    decode_circuit_z,
    rollout_h31_worm,
)
from r_elegans.brain.conductance_network_h31 import H31NetworkConfig, build_h31_network_from_core_sample
from train_h31_boyle_h12 import make_boyle_init_z
from train_h31_realistic_agar import window_bio_agar_metrics
from train_h31_swim_stage1b import make_neutral_world, save_atomic

BIDIR_SPEC: dict[str, float] = {
    "f_lo_hz": 0.40,
    "f_hi_hz": 1.80,
    "pass_f_lo_hz": 0.45,
    "pass_f_hi_hz": 1.75,
    "target_freq_hz": 0.90,
    "max_cyc_hz": 2.00,
    "target_tail_brms": 0.42,
    "target_mid_brms": 0.62,
    "target_head_brms": 0.42,
    "pass_min_brms": 0.25,
    "max_rng_cap": 1.45,
    "target_fwd": 0.28,
    "pass_fwd": 0.15,
    "spd_scale": 0.07,
    "fwd_clip_hi": 0.45,
    "fwd_clip_lo": -0.10,
    "fwd_linear_w": 26.0,
}


ORTHOGONAL_FWD_B_PARAMS: tuple[str, ...] = (
    "chem_AVB_to_B",
    "chem_B_to_D",
    "chem_D_to_B",
    "chem_B_to_B",
    "gap_AVB_B",
    "gap_B_B",
    "rel_off_AVB",
    "rel_off_DB",
    "rel_off_VB",
    "b_bend_gain_DB_nS",
    "b_bend_gain_VB_nS",
    "b_bend_tau_s",
    "nmj_gain_DB",
    "nmj_gain_VB",
)

ORTHOGONAL_REV_A_PARAMS: tuple[str, ...] = (
    "chem_AVA_to_A",
    "chem_A_to_D",
    "chem_D_to_A",
    "gap_AVA_A",
    "gap_A_A",
    "rel_off_AVA_RIM",
    "rel_off_cord_A",
    "nmj_gain_A",
    "nmj_gain_VA_scale",
    "a_bend_gain_DA_nS",
    "a_bend_gain_VA_nS",
    "a_bend_tau_s",
)

UPSTREAM_REV_ROUTING_PARAMS: tuple[str, ...] = (
    "chem_sens_to_inter",
    "chem_inter_to_cmd",
    "chem_inter_to_head",
    "chem_cmd_mutual",
    "gap_sens_inter",
    "gap_cmd_mutual",
    "rel_off_sensory",
    "rel_off_inter",
    "rel_off_AVA_RIM",
    "chemical_gain_nS",
    "chemo_tonic_logit",
)


def make_nacl_escape_worlds(protocol: str = "rev_train_16s") -> tuple[ChemicalBathSchedule, ChemicalBathSchedule]:
    """Pure 0 pA high-NaCl osmotic aversive escape worlds (50 mM neutral rest/stop/no-cue vs 250 mM NaCl -> ASEL -> AIB -> AVA)."""

    neutral = [0.0, 0.0, 50000.0]
    aversive = [0.0, 0.0, 250000.0]
    if protocol == "rev_train_16s":
        times = [0.0, 1.5, 8.5, 11.5]
    elif protocol == "rev_val_24s":
        times = [0.0, 3.0, 11.0, 16.0]
    elif protocol == "rev_varied_24s":
        times = [0.0, 2.0, 8.5, 14.0]
    else:
        raise ValueError(f"Unknown NaCl escape protocol: {protocol!r}")
    wa = ChemicalBathSchedule(
        times_s=jnp.asarray(times, dtype=jnp.float64),
        concentration_um=jnp.asarray([neutral, aversive, neutral, aversive], dtype=jnp.float64),
    )
    wb = ChemicalBathSchedule(
        times_s=jnp.asarray([0.0, 1.0], dtype=jnp.float64),
        concentration_um=jnp.asarray([neutral, neutral], dtype=jnp.float64),
    )
    return wa, wb


def rev_chemo_bridge_z(priors_67, z_rev_67: np.ndarray) -> np.ndarray:
    """Keep a qualified 67-D backward motor CPG (e.g. B2-decoupled-polish) intact while waking ASEL -> AIB -> AVA."""

    idx = {p.name: i for i, p in enumerate(priors_67)}
    z = np.asarray(z_rev_67, dtype=np.float64).copy()

    def _set(nm: str, val: float):
        p = priors_67[idx[nm]]
        zv = (val - p.center) / p.sd if p.kind == "normal" else np.log(val / p.center) / p.sd
        z[idx[nm]] = float(np.clip(zv, -3.35, 3.35))

    for nm, val in (
        ("chemical_gain_nS", 3.5),
        ("chemo_tonic_logit", 1.0),
        ("chem_sens_to_inter", 12.0),
        ("chem_inter_to_cmd", 12.0),
        ("rel_off_sensory", 16.0),
        ("rel_off_inter", 16.0),
        ("rel_off_AVA_RIM", 24.0),
    ):
        _set(nm, val)
    return np.clip(z, -3.45, 3.45)


def wake_fwd_b_on_rev_z(
    priors_67, z_rev_67: np.ndarray, *, gap_global_min_z: float = -0.60, decouple_avb_gap: bool = False
) -> np.ndarray:
    """Preserve a qualified 67-D reversing parent while waking orthogonal B-class forward params.

    When `decouple_avb_gap=True`, `gap_global` and ALL 6 non-B gap blocks stay 100% untouched (preserving U1's
    -0.247 BL/s reversal and all unmasked cord gap isolation verbatim), while `gap_AVB_B` independently drives
    AVB<->DB/VB at 14x and sub-threshold `b_bend_gain=0.70 nS` stays silent during AVA reversal.
    """

    idx = {p.name: i for i, p in enumerate(priors_67)}
    z = np.asarray(z_rev_67, dtype=np.float64).copy()

    def _set(nm: str, val: float):
        p = priors_67[idx[nm]]
        zv = (val - p.center) / p.sd if p.kind == "normal" else np.log(val / p.center) / p.sd
        z[idx[nm]] = float(np.clip(zv, -3.35, 3.35))

    if not decouple_avb_gap:
        g_old = float(z[idx["gap_global"]])
        g_new = max(g_old, gap_global_min_z)
        delta_g = g_new - g_old
        if delta_g > 0.0:
            z[idx["gap_global"]] = g_new
            for nm in ("gap_sens_inter", "gap_cmd_mutual", "gap_AVA_A", "gap_A_A", "gap_RMD_RMD", "gap_SMD_SMD"):
                z[idx[nm]] = float(np.clip(z[idx[nm]] - delta_g, -3.45, 3.45))

    for nm, val in (
        ("gap_AVB_B", 14.0 if decouple_avb_gap else 20.0),
        ("gap_B_B", 0.08),
        ("chem_AVB_to_B", 4.0 if decouple_avb_gap else 5.0),
        ("chem_B_to_D", 4.0 if decouple_avb_gap else 5.0),
        ("chem_D_to_B", 4.0 if decouple_avb_gap else 5.0),
        ("chem_B_to_B", 0.20),
        ("rel_off_AVB", 20.0 if decouple_avb_gap else 18.0),
        ("rel_off_DB", 20.0),
        ("rel_off_VB", 20.0),
        ("b_bend_gain_DB_nS", 0.70 if decouple_avb_gap else 0.90),
        ("b_bend_gain_VB_nS", 0.70 if decouple_avb_gap else 0.90),
        ("b_bend_tau_s", 0.04),
        ("nmj_gain_DB", 5.0 if decouple_avb_gap else 10.0),
        ("nmj_gain_VB", 2.5 if decouple_avb_gap else 4.5),
    ):
        _set(nm, val)
    return np.clip(z, -3.45, 3.45)


def splice_fwd_onto_rev_z(priors_67, z_rev_67: np.ndarray, z_fwd_63: np.ndarray) -> np.ndarray:
    """Splice qualified forward B-class params (G0A) onto qualified backward A-class params (M2B) with global-gain compensation."""

    idx = {p.name: i for i, p in enumerate(priors_67)}
    zr = np.asarray(z_rev_67, dtype=np.float64)
    zf = np.asarray(z_fwd_63[:63], dtype=np.float64)
    z = zr.copy()

    # Meet halfway on gap_global so neither gap_AVB_B (high) nor gap_AVA_A (low) saturates its +/-3.3 z-bound
    g_old_r = float(zr[idx["gap_global"]])
    g_old_f = float(zf[idx["gap_global"]])
    g_mid = 0.5 * (g_old_r + g_old_f)
    z[idx["gap_global"]] = g_mid

    # Compensate retained A-class gap blocks for the gap_global shift (preserving exact M2B effective gap conductances!)
    for nm in ("gap_AVA_A", "gap_A_A"):
        z[idx[nm]] = float(np.clip(zr[idx[nm]] + (g_old_r - g_mid), -3.35, 3.35))

    # Splice G0A B-class forward params directly and compensate its chem/gap blocks for M2B's chem_global & g_mid
    c_delta = float(zf[idx["chem_global"]] - zr[idx["chem_global"]])
    g_delta = float(g_old_f - g_mid)
    for nm in (
        "rel_off_AVB", "rel_off_DB", "rel_off_VB",
        "b_bend_gain_DB_nS", "b_bend_gain_VB_nS", "b_bend_tau_s",
        "nmj_gain_DB", "nmj_gain_VB",
    ):
        z[idx[nm]] = float(zf[idx[nm]])
    for nm in ("chem_AVB_to_B", "chem_B_to_D", "chem_D_to_B", "chem_B_to_B"):
        z[idx[nm]] = float(np.clip(zf[idx[nm]] + c_delta, -3.35, 3.35))
    for nm in ("gap_AVB_B", "gap_B_B"):
        z[idx[nm]] = float(np.clip(zf[idx[nm]] + g_delta, -3.35, 3.35))
    return np.clip(z, -3.45, 3.45)


def make_bidir_init_z(priors_67, parent_z: np.ndarray | None = None, *, mode: str = "bidir") -> np.ndarray:
    """Build 67-D init for either pure MOV-02 reversal (`rev_only`) or unified `bidir` (from fresh, 63-D fwd, or 67-D rev)."""

    idx = {p.name: i for i, p in enumerate(priors_67)}
    z = np.zeros(len(priors_67), dtype=np.float64)

    def _set(nm: str, val: float):
        p = priors_67[idx[nm]]
        zv = (val - p.center) / p.sd if p.kind == "normal" else np.log(val / p.center) / p.sd
        z[idx[nm]] = float(np.clip(zv, -3.3, 3.3))

    if parent_z is not None and len(parent_z) == len(priors_67):
        # Warm-start unified bidir directly from a 67-D Stage 0A reversing parent: keep ALL A-class params intact,
        # and activate orthogonal AVB -> DB/VB Boyle posterior stretch for forward crawling!
        z[:] = np.asarray(parent_z, dtype=np.float64)
        if mode == "bidir":
            for nm, val in (
                ("gap_AVB_B", 16.0),
                ("chem_AVB_to_B", 3.5),
                ("chem_B_to_D", 5.0),
                ("chem_D_to_B", 5.0),
                ("gap_B_B", 0.08),
                ("rel_off_AVB", 20.0),
                ("rel_off_DB", 20.0),
                ("rel_off_VB", 20.0),
                ("b_bend_gain_DB_nS", 0.75),
                ("b_bend_gain_VB_nS", 0.75),
                ("b_bend_tau_s", 0.04),
                ("nmj_gain_DB", 10.0),
                ("nmj_gain_VB", 4.2),
            ):
                _set(nm, val)
        return np.clip(z, -3.45, 3.45)

    if parent_z is not None:
        z[:63] = np.asarray(parent_z[:63], dtype=np.float64)
    else:
        z[:63] = make_boyle_init_z(priors_67[:63], control_mode="command", medium="agar")

    # Exact Boyle-2012 mirror for A-class backward CPG: AVA rests at -30.3 mV vs DA/VA -63.3 mV in CORE-seed1,
    # so gap_AVA_A MUST be low (0.05) to prevent 0 pA rest leak, while chemical chem_AVA_to_A (12.0) with
    # rel_off_AVA_RIM = +24 mV gives 0 release at rest and 100% drive under AVA = +20 pA!
    _set("gap_AVA_A", 0.05)
    _set("chem_AVA_to_A", 12.0)
    _set("chem_A_to_D", 6.0)
    _set("chem_D_to_A", 6.0)
    _set("gap_A_A", 0.08)
    _set("rel_off_AVA_RIM", 24.0)
    _set("rel_off_cord_A", 20.0)
    _set("nmj_gain_A", 7.5)
    _set("nmj_gain_VA_scale", 0.55)
    _set("a_bend_gain_DA_nS", 0.80)
    _set("a_bend_gain_VA_nS", 0.80)
    _set("a_bend_tau_s", 0.04)
    if mode == "bidir" and parent_z is None:
        _set("gap_AVB_B", 16.0)
        _set("chem_AVB_to_B", 3.5)
    return np.clip(z, -3.45, 3.45)


def make_bidir_schedules(
    assets: WormStaticAssets,
    *,
    avb_pA: float = 30.0,
    pvc_pA: float = 0.0,
    ava_pA: float = 20.0,
    n_chunks_a: int = 1100,
    n_chunks_b: int = 400,
    sample_dt: float = 0.02,
    protocol: str = "train_22s",
) -> tuple[jnp.ndarray, jnp.ndarray]:
    """Build [n_chunks, 302] command schedules for pure MOV-02 reversal (`rev_*`) or unified bi-directional crawling."""

    fwd_vec = jnp.zeros((302,), dtype=jnp.float64).at[assets.avb_indices].set(avb_pA).at[assets.pvc_indices].set(pvc_pA)
    rev_vec = jnp.zeros((302,), dtype=jnp.float64).at[assets.ava_indices].set(ava_pA)
    t_a = jnp.arange(n_chunks_a, dtype=jnp.float64) * sample_dt

    if protocol == "rev_train_16s":
        # Pure MOV-02 H1.2: 0-1.5 Rest | 1.5-8.5 Rev1 | 8.5-11.5 Stop | 11.5-16.0 Rev2
        fwd_m = jnp.zeros((n_chunks_a, 1), dtype=jnp.float64)
        rev_m = (((t_a >= 1.5) & (t_a < 8.5)) | (t_a >= 11.5)).astype(jnp.float64)[:, None]
    elif protocol == "rev_val_24s":
        # Pure MOV-02 24s H1.2: 0-3.0 Rest | 3.0-11.0 Rev1 | 11.0-16.0 Stop | 16.0-24.0 Rev2
        fwd_m = jnp.zeros((n_chunks_a, 1), dtype=jnp.float64)
        rev_m = (((t_a >= 3.0) & (t_a < 11.0)) | (t_a >= 16.0)).astype(jnp.float64)[:, None]
    elif protocol == "rev_varied_24s":
        # Unseen timing: 0-2.0 Rest | 2.0-8.5 Rev1 | 8.5-14.0 Stop | 14.0-24.0 Rev2
        fwd_m = jnp.zeros((n_chunks_a, 1), dtype=jnp.float64)
        rev_m = (((t_a >= 2.0) & (t_a < 8.5)) | (t_a >= 14.0)).astype(jnp.float64)[:, None]
    elif protocol == "train_22s":
        # 0-1.5 Rest | 1.5-7.5 Fwd | 7.5-10.0 Stop | 10.0-16.0 Rev | 16.0-18.0 Stop2 | 18.0-22.0 Fwd2
        fwd_m = (((t_a >= 1.5) & (t_a < 7.5)) | (t_a >= 18.0)).astype(jnp.float64)[:, None]
        rev_m = ((t_a >= 10.0) & (t_a < 16.0)).astype(jnp.float64)[:, None]
    elif protocol == "val_30s":
        # 0-3.0 Rest | 3.0-10.0 Fwd | 10.0-13.5 Stop1 | 13.5-20.5 Rev | 20.5-24.0 Stop2 | 24.0-30.0 Fwd2
        fwd_m = (((t_a >= 3.0) & (t_a < 10.0)) | (t_a >= 24.0)).astype(jnp.float64)[:, None]
        rev_m = ((t_a >= 13.5) & (t_a < 20.5)).astype(jnp.float64)[:, None]
    elif protocol == "varied_30s":
        # Unseen timing: 0-2.0 Rest | 2.0-8.0 Fwd | 8.0-11.5 Stop1 | 11.5-18.0 Rev | 18.0-21.5 Stop2 | 21.5-30.0 Fwd2
        fwd_m = (((t_a >= 2.0) & (t_a < 8.0)) | (t_a >= 21.5)).astype(jnp.float64)[:, None]
        rev_m = ((t_a >= 11.5) & (t_a < 18.0)).astype(jnp.float64)[:, None]
    else:
        raise ValueError(f"Unknown protocol: {protocol!r}")

    sched_a = fwd_m * fwd_vec[None, :] + rev_m * rev_vec[None, :]
    sched_b = jnp.zeros((n_chunks_b, 302), dtype=jnp.float64)
    return sched_a, sched_b


def _dir_window_loss(
    m: dict[str, jnp.ndarray],
    duration_s: float,
    direction: float,  # +1.0 forward, -1.0 backward
    spec: dict[str, float],
    quiet_gate: jnp.ndarray,
) -> jnp.ndarray:
    """Score either forward (+1) or backward (-1) crawling in one unified window loss."""

    signed_spd = direction * m["fwd_bl_s"]
    signed_wq = direction * m["adj_wquad"]

    amp_short = (
        (jnp.maximum(0.0, spec["target_tail_brms"] - m["tail_brms"]) / 0.16) ** 2
        + (jnp.maximum(0.0, spec["target_mid_brms"] - m["mid_brms"]) / 0.18) ** 2
        + (jnp.maximum(0.0, spec["target_head_brms"] - m["head_brms"]) / 0.16) ** 2
    )
    amp_over = (jnp.maximum(0.0, m["max_rng"] - spec["max_rng_cap"]) / 0.14) ** 2
    wave_pen = (jnp.maximum(0.0, 0.70 - signed_wq) / 0.25) ** 2
    wave_wrong = (jnp.maximum(0.0, -signed_wq) / 0.20) ** 2

    spd_short = (jnp.maximum(0.0, spec["target_fwd"] - signed_spd) / spec["spd_scale"]) ** 2
    wrong_dir = (jnp.maximum(0.0, -signed_spd) / (0.5 * spec["spd_scale"])) ** 2
    spd_pos = jnp.maximum(0.0, jnp.minimum(signed_spd, spec["fwd_clip_hi"]))
    spd_neg = jnp.minimum(0.0, jnp.maximum(signed_spd, spec["fwd_clip_lo"]))
    spd_linear = -spec["fwd_linear_w"] * (quiet_gate * spd_pos + spd_neg)

    amp_gate = jnp.tanh(m["min_reg_brms"] / 0.08) * jnp.tanh(m["min_cyc"] / (0.35 * duration_s))
    eff_band = m["band_frac"] * amp_gate
    freq_pen = (
        amp_gate * ((m["dom_freq"] - spec["target_freq_hz"]) / 0.35) ** 2
        + ((1.0 - eff_band) / 0.25) ** 2
    )
    return (
        1.2 * amp_short
        + 1.1 * amp_over
        + 2.8 * wave_pen
        + 3.5 * wave_wrong
        + 3.0 * spd_short
        + 3.5 * wrong_dir
        + spd_linear
        + 1.8 * freq_pen
    )


def score_bidir_agar_jax(
    z: jnp.ndarray,
    assets: WormStaticAssets,
    priors_67,
    world_n,
    sched_a: jnp.ndarray,
    sched_b: jnp.ndarray,
    *,
    decouple_avb_gap: bool = False,
    dt_s: float = 0.004,
    n_steps_a: int = 5500,
    n_steps_b: int = 2000,
    brain_substeps: int = 20,
    stride: int = 5,
):
    """Score one z [67] on 22 s Rest->Fwd->Stop1->Rev->Stop2->Fwd2 + 8 s No-Cue."""

    spec = BIDIR_SPEC
    f_lo, f_hi = spec["f_lo_hz"], spec["f_hi_hz"]
    vals = decode_circuit_z(z, priors_67)
    ang_a, pos_a, head_a, cv_a, hv_a, dv_a = rollout_h31_worm(
        vals, assets, world_n, dt_s=dt_s, n_steps=n_steps_a, brain_substeps=brain_substeps,
        injected_schedule_pA=sched_a, enable_a_proprio=True, decouple_avb_gap=decouple_avb_gap,
        stride=stride, return_diagnostics=True,
    )
    ang_b, pos_b, head_b, cv_b, hv_b, dv_b = rollout_h31_worm(
        vals, assets, world_n, dt_s=dt_s, n_steps=n_steps_b, brain_substeps=brain_substeps,
        injected_schedule_pA=sched_b, enable_a_proprio=True, decouple_avb_gap=decouple_avb_gap,
        stride=stride, return_diagnostics=True,
    )

    sample_dt = dt_s * stride
    ix = lambda s: int(round(s / sample_dt))
    wm = lambda a, p, h, c, hv, d, s0, s1: window_bio_agar_metrics(
        a, p, h, c, hv, d, ix(s0), ix(s1), sample_dt, f_lo=f_lo, f_hi=f_hi
    )

    m_rest0 = wm(ang_a, pos_a, head_a, cv_a, hv_a, dv_a, 0.5, 1.5)
    m_fwd1 = wm(ang_a, pos_a, head_a, cv_a, hv_a, dv_a, 3.5, 7.5)
    m_stop1 = wm(ang_a, pos_a, head_a, cv_a, hv_a, dv_a, 8.8, 10.0)
    m_rev = wm(ang_a, pos_a, head_a, cv_a, hv_a, dv_a, 12.0, 16.0)
    m_stop2 = wm(ang_a, pos_a, head_a, cv_a, hv_a, dv_a, 17.0, 18.0)
    m_fwd2 = wm(ang_a, pos_a, head_a, cv_a, hv_a, dv_a, 19.2, 22.0)
    m_nocue = window_bio_agar_metrics(
        ang_b, pos_b, head_b, cv_b, hv_b, dv_b, ix(1.5), int(ang_b.shape[0]), sample_dt, f_lo=f_lo, f_hi=f_hi
    )

    def _qpen(m, tol=0.008):
        r_over = jnp.maximum(0.0, m["max_rng"] - tol)
        v_over = jnp.maximum(0.0, jnp.abs(m["fwd_bl_s"]) - 0.006)
        return (
            32.0 * jnp.tanh(((r_over / 0.03) ** 2) / 10.0)
            + 45.0 * jnp.tanh(jnp.maximum(0.0, m["max_rng"] - 0.02) / 0.25)
            + 14.0 * jnp.tanh(((v_over / 0.025) ** 2) / 6.0)
        )

    quiet_loss = 0.8 * _qpen(m_rest0) + 1.1 * _qpen(m_stop1) + 1.1 * _qpen(m_stop2) + 1.0 * _qpen(m_nocue)
    off_max = jnp.maximum(
        jnp.maximum(m_rest0["max_rng"], m_nocue["max_rng"]),
        jnp.maximum(m_stop1["max_rng"], m_stop2["max_rng"]),
    )
    quiet_gate = 0.25 + 0.75 * jnp.exp(-jnp.maximum(0.0, off_max - 0.02) / 0.12)

    # Balanced weights + anti-collapse worst-direction bottleneck so CMA-ES cannot drop REV to chase FWD
    worst_spd = jnp.minimum(jnp.minimum(m_fwd1["fwd_bl_s"], -m_rev["fwd_bl_s"]), m_fwd2["fwd_bl_s"])
    worst_brms = jnp.minimum(jnp.minimum(m_fwd1["min_reg_brms"], m_rev["min_reg_brms"]), m_fwd2["min_reg_brms"])
    worst_wq = jnp.minimum(jnp.minimum(m_fwd1["adj_wquad"], -m_rev["adj_wquad"]), m_fwd2["adj_wquad"])
    bottleneck_pen = (
        6.0 * (jnp.maximum(0.0, spec["target_fwd"] - worst_spd) / spec["spd_scale"]) ** 2
        + 4.0 * (jnp.maximum(0.0, 0.30 - worst_brms) / 0.12) ** 2
        + 4.0 * (jnp.maximum(0.0, 0.60 - worst_wq) / 0.25) ** 2
        - 35.0 * quiet_gate * jnp.maximum(0.0, jnp.minimum(worst_spd, spec["fwd_clip_hi"]))
    )
    active_loss = (
        0.80 * _dir_window_loss(m_fwd1, 4.0, +1.0, spec, quiet_gate)
        + 1.45 * _dir_window_loss(m_rev, 4.0, -1.0, spec, quiet_gate)
        + 0.65 * _dir_window_loss(m_fwd2, 2.8, +1.0, spec, quiet_gate)
        + bottleneck_pen
    )
    prior_pen = 0.01 * 0.5 * jnp.sum(z * z)
    total = quiet_loss + active_loss + prior_pen
    finite_ok = jnp.isfinite(total) & jnp.all(jnp.isfinite(ang_a)) & jnp.all(jnp.isfinite(ang_b))
    total = jnp.where(finite_ok, total, 1e5)

    def _dir_ok(m, direction):
        return (
            (m["min_reg_brms"] >= spec["pass_min_brms"])
            & (direction * m["adj_wquad"] >= 0.40)
            & (direction * m["fwd_bl_s"] >= spec["pass_fwd"])
            & (m["dom_freq"] >= spec["pass_f_lo_hz"])
            & (m["dom_freq"] <= spec["pass_f_hi_hz"])
            & (m["band_frac"] >= 0.45)
        )

    passed = (
        finite_ok
        & (m_rest0["max_rng"] < 0.02)
        & (m_stop1["max_rng"] < 0.02)
        & (m_stop2["max_rng"] < 0.02)
        & (m_nocue["max_rng"] < 0.02)
        & _dir_ok(m_fwd1, +1.0)
        & _dir_ok(m_rev, -1.0)
        & _dir_ok(m_fwd2, +1.0)
    )

    out = {
        "loss": total,
        "passed": passed.astype(jnp.float64),
        "rest0_rng": m_rest0["max_rng"],
        "stop1_rng": m_stop1["max_rng"],
        "stop2_rng": m_stop2["max_rng"],
        "nocue_rng": m_nocue["max_rng"],
        "fwd1_brms": m_fwd1["min_reg_brms"],
        "fwd1_wquad": m_fwd1["adj_wquad"],
        "fwd1_fwd": m_fwd1["fwd_bl_s"],
        "fwd1_freq": m_fwd1["dom_freq"],
        "rev_brms": m_rev["min_reg_brms"],
        "rev_wquad": m_rev["adj_wquad"],
        "rev_fwd": m_rev["fwd_bl_s"],
        "rev_freq": m_rev["dom_freq"],
        "rev_band": m_rev["band_frac"],
        "fwd2_brms": m_fwd2["min_reg_brms"],
        "fwd2_fwd": m_fwd2["fwd_bl_s"],
        "prior_pen": prior_pen,
    }
    return total, out


def score_rev_only_agar_jax(
    z: jnp.ndarray,
    assets: WormStaticAssets,
    priors_67,
    world_n,
    sched_a: jnp.ndarray | None,
    sched_b: jnp.ndarray | None,
    *,
    world_b=None,
    chemo_tonic_min: float = 0.0,
    decouple_avb_gap: bool = False,
    dt_s: float = 0.004,
    n_steps_a: int = 4000,
    n_steps_b: int = 2500,
    brain_substeps: int = 20,
    stride: int = 5,
):
    """Score one z [67] on pure MOV-02 backward H1.2 (command or 0 pA high-NaCl aversive escape): 16 s Trial A + 10 s No-Cue."""

    spec = BIDIR_SPEC
    f_lo, f_hi = spec["f_lo_hz"], spec["f_hi_hz"]
    vals = decode_circuit_z(z, priors_67)
    wb = world_n if world_b is None else world_b
    ang_a, pos_a, head_a, cv_a, hv_a, dv_a = rollout_h31_worm(
        vals, assets, world_n, dt_s=dt_s, n_steps=n_steps_a, brain_substeps=brain_substeps,
        injected_schedule_pA=sched_a, enable_a_proprio=True, decouple_avb_gap=decouple_avb_gap,
        chemo_tonic_min=chemo_tonic_min, stride=stride, return_diagnostics=True,
    )
    ang_b, pos_b, head_b, cv_b, hv_b, dv_b = rollout_h31_worm(
        vals, assets, wb, dt_s=dt_s, n_steps=n_steps_b, brain_substeps=brain_substeps,
        injected_schedule_pA=sched_b, enable_a_proprio=True, decouple_avb_gap=decouple_avb_gap,
        chemo_tonic_min=chemo_tonic_min, stride=stride, return_diagnostics=True,
    )

    sample_dt = dt_s * stride
    ix = lambda s: int(round(s / sample_dt))
    wm = lambda a, p, h, c, hv, d, s0, s1: window_bio_agar_metrics(
        a, p, h, c, hv, d, ix(s0), ix(s1), sample_dt, f_lo=f_lo, f_hi=f_hi
    )

    m_rest0 = wm(ang_a, pos_a, head_a, cv_a, hv_a, dv_a, 0.5, 1.5)
    m_rev1a = wm(ang_a, pos_a, head_a, cv_a, hv_a, dv_a, 2.5, 5.5)
    m_rev1b = wm(ang_a, pos_a, head_a, cv_a, hv_a, dv_a, 5.5, 8.5)
    m_stop = wm(ang_a, pos_a, head_a, cv_a, hv_a, dv_a, 9.8, 11.5)
    m_rev2 = wm(ang_a, pos_a, head_a, cv_a, hv_a, dv_a, 12.8, 16.0)
    m_nocue = window_bio_agar_metrics(
        ang_b, pos_b, head_b, cv_b, hv_b, dv_b, ix(1.5), int(ang_b.shape[0]), sample_dt, f_lo=f_lo, f_hi=f_hi
    )

    def _qpen(m, tol=0.008):
        r_over = jnp.maximum(0.0, m["max_rng"] - tol)
        v_over = jnp.maximum(0.0, jnp.abs(m["fwd_bl_s"]) - 0.006)
        return (
            35.0 * jnp.tanh(((r_over / 0.03) ** 2) / 10.0)
            + 50.0 * jnp.tanh(jnp.maximum(0.0, m["max_rng"] - 0.02) / 0.25)
            + 16.0 * jnp.tanh(((v_over / 0.025) ** 2) / 6.0)
        )

    quiet_loss = 1.0 * _qpen(m_rest0) + 1.3 * _qpen(m_stop) + 1.3 * _qpen(m_nocue)
    off_max = jnp.maximum(jnp.maximum(m_rest0["max_rng"], m_stop["max_rng"]), m_nocue["max_rng"])
    quiet_gate = 0.25 + 0.75 * jnp.exp(-jnp.maximum(0.0, off_max - 0.02) / 0.12)

    active_loss = (
        0.55 * _dir_window_loss(m_rev1a, 3.0, -1.0, spec, quiet_gate)
        + 1.30 * _dir_window_loss(m_rev1b, 3.0, -1.0, spec, quiet_gate)
        + 1.15 * _dir_window_loss(m_rev2, 3.2, -1.0, spec, quiet_gate)
    )
    prior_pen = 0.01 * 0.5 * jnp.sum(z * z)
    total = quiet_loss + active_loss + prior_pen
    finite_ok = jnp.isfinite(total) & jnp.all(jnp.isfinite(ang_a)) & jnp.all(jnp.isfinite(ang_b))
    total = jnp.where(finite_ok, total, 1e5)

    def _rev_ok(m):
        return (
            (m["min_reg_brms"] >= spec["pass_min_brms"])
            & (m["adj_wquad"] <= -0.40)
            & (m["fwd_bl_s"] <= -spec["pass_fwd"])
            & (m["dom_freq"] >= spec["pass_f_lo_hz"])
            & (m["dom_freq"] <= spec["pass_f_hi_hz"])
            & (m["band_frac"] >= 0.45)
        )

    passed = (
        finite_ok
        & (m_rest0["max_rng"] < 0.02)
        & (m_stop["max_rng"] < 0.02)
        & (m_nocue["max_rng"] < 0.02)
        & _rev_ok(m_rev1b)
        & _rev_ok(m_rev2)
    )

    out = {
        "loss": total,
        "passed": passed.astype(jnp.float64),
        "rest0_rng": m_rest0["max_rng"],
        "stop_rng": m_stop["max_rng"],
        "nocue_rng": m_nocue["max_rng"],
        "rev1_brms": m_rev1b["min_reg_brms"],
        "rev1_wquad": m_rev1b["adj_wquad"],
        "rev1_fwd": m_rev1b["fwd_bl_s"],
        "rev1_freq": m_rev1b["dom_freq"],
        "rev1_band": m_rev1b["band_frac"],
        "rev2_brms": m_rev2["min_reg_brms"],
        "rev2_fwd": m_rev2["fwd_bl_s"],
        "prior_pen": prior_pen,
    }
    return total, out


def main() -> None:
    import cma

    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=("bidir", "rev_only", "rev_sensory"), default="bidir")
    ap.add_argument("--core-fit", default=None)
    ap.add_argument("--core-index", type=int, default=0)
    ap.add_argument("--init-from", default=None, help="Optional qualified 63-D forward or 67-D rev_only/bidir parent")
    ap.add_argument("--init-mode", choices=("default", "exact", "wake_fwd_b", "rev_chemo_bridge"), default="default", help="default=make_bidir_init_z, exact=copy 67-D parent verbatim, wake_fwd_b=preserve rev + wake 14 B-class fwd params, rev_chemo_bridge=preserve B2 rev CPG + wake ASEL->AIB->AVA")
    ap.add_argument("--freeze-rev", action="store_true", help="Freeze 53 rev/shared params and optimize only the 14 orthogonal AVB/B-class forward params (Stage 0A)")
    ap.add_argument("--freeze-fwd", action="store_true", help="Freeze 55 fwd/shared params at G0A and optimize only the 12 orthogonal AVA/A-class backward params (Stage 0A)")
    ap.add_argument("--freeze-motor", action="store_true", help="Freeze 56 motor/A-class params at B2 and optimize only the 11 upstream ASEL->AIB->AVA routing params (rev_sensory Stage 1)")
    ap.add_argument("--decouple-avb-gap", action="store_true", help="Decouple AVB<->DB/VB gap block from gap_global so low gap_global preserves AVA reversal without capping AVB drive")
    ap.add_argument("--chemo-tonic-min", type=float, default=None, help="Minimum tonic chemosensory fraction (default 0.50 for rev_sensory, 0.0 otherwise)")
    ap.add_argument("--splice-fwd-from", default=None, help="Optional 63-D forward parent (e.g. G0A) whose B-class circuit is spliced onto --init-from (M2B)")
    ap.add_argument("--avb-pA", type=float, default=30.0)
    ap.add_argument("--pvc-pA", type=float, default=0.0)
    ap.add_argument("--ava-pA", type=float, default=20.0)
    ap.add_argument("--popsize", type=int, default=128)
    ap.add_argument("--gens", type=int, default=20000)
    ap.add_argument("--train-seconds", type=float, default=14400.0)
    ap.add_argument("--sigma0", type=float, default=0.60)
    ap.add_argument("--seed", type=int, default=121)
    ap.add_argument("--dt-s", type=float, default=0.004)
    ap.add_argument("--n-steps-a", type=int, default=None)
    ap.add_argument("--n-steps-b", type=int, default=None)
    ap.add_argument("--brain-substeps", type=int, default=20)
    ap.add_argument("--stride", type=int, default=5)
    ap.add_argument("--keep", type=int, default=50)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    is_rev = a.mode in ("rev_only", "rev_sensory")
    n_steps_a = a.n_steps_a if a.n_steps_a is not None else (4000 if is_rev else 5500)
    n_steps_b = a.n_steps_b if a.n_steps_b is not None else (2500 if is_rev else 2000)
    chemo_tonic_min = a.chemo_tonic_min if a.chemo_tonic_min is not None else (0.50 if a.mode == "rev_sensory" else 0.0)

    os.makedirs(a.out, exist_ok=True)
    priors = circuit_priors_bidir()
    parent_z = None
    if a.init_from is not None:
        d_init = json.load(open(a.init_from))
        parent_z = np.asarray(d_init["candidates"][0]["z"], dtype=np.float64)
        core_fit = a.core_fit or d_init["core_fit"]
        core_index = int(d_init.get("core_index", a.core_index))
        init_label = f"{a.mode}_from({os.path.basename(a.init_from)})"
    else:
        assert a.core_fit is not None
        core_fit = a.core_fit
        core_index = a.core_index
        init_label = f"{a.mode}_fresh"

    if a.splice_fwd_from is not None:
        assert parent_z is not None and len(parent_z) == len(priors), "--splice-fwd-from requires a 67-D --init-from rev parent"
        d_fwd = json.load(open(a.splice_fwd_from))
        z_fwd = np.asarray(d_fwd["candidates"][0]["z"][:63], dtype=np.float64)
        x0 = splice_fwd_onto_rev_z(priors, parent_z, z_fwd)
        init_label = f"splice({os.path.basename(a.init_from)}+{os.path.basename(a.splice_fwd_from)})"
    elif a.init_mode == "exact":
        assert parent_z is not None and len(parent_z) == len(priors), "--init-mode exact requires a 67-D --init-from parent"
        x0 = np.clip(parent_z.copy(), -3.45, 3.45)
        init_label = f"exact({os.path.basename(a.init_from)})"
    elif a.init_mode == "wake_fwd_b":
        assert parent_z is not None and len(parent_z) == len(priors), "--init-mode wake_fwd_b requires a 67-D --init-from rev parent"
        x0 = wake_fwd_b_on_rev_z(priors, parent_z, decouple_avb_gap=a.decouple_avb_gap)
        init_label = f"wake_fwd_b({os.path.basename(a.init_from)})"
    elif a.init_mode == "rev_chemo_bridge":
        assert parent_z is not None and len(parent_z) == len(priors), "--init-mode rev_chemo_bridge requires a 67-D --init-from rev parent"
        x0 = rev_chemo_bridge_z(priors, parent_z)
        init_label = f"rev_chemo_bridge({os.path.basename(a.init_from)})"
    else:
        x0 = make_bidir_init_z(priors, parent_z=parent_z, mode=a.mode)

    assert sum([bool(a.freeze_rev), bool(a.freeze_fwd), bool(a.freeze_motor)]) <= 1, "at most one --freeze-* flag allowed"
    if a.freeze_rev:
        assert a.mode == "bidir", "--freeze-rev is only for mode=bidir"
        active_idx = [i for i, p in enumerate(priors) if p.name in ORTHOGONAL_FWD_B_PARAMS]
        frozen_names = [p.name for p in priors if p.name not in ORTHOGONAL_FWD_B_PARAMS]
        free_names = [priors[i].name for i in active_idx]
        freeze_reason = (
            "Stage 0A orthogonal AVB/B-class forward wakeup: 53 A-class/D-class/head/muscle/global params held at "
            "qualified reversing parent while 14 orthogonal AVB/DB/VB forward params float freely; followed immediately "
            "by Stage 0B full 67/67 unfreeze (0 fixed)."
        )
    elif a.freeze_fwd:
        assert a.mode == "bidir", "--freeze-fwd is only for mode=bidir"
        active_idx = [i for i, p in enumerate(priors) if p.name in ORTHOGONAL_REV_A_PARAMS]
        frozen_names = [p.name for p in priors if p.name not in ORTHOGONAL_REV_A_PARAMS]
        free_names = [priors[i].name for i in active_idx]
        freeze_reason = (
            "Stage 0A orthogonal AVA/A-class backward wakeup: 55 forward/D-class/head/muscle/global params held at "
            "qualified 11/11 G0A-cmd-agar (+0.44 BL/s forward, 0.011 stop, sub-threshold DB/VB at AVB=0) while 12 "
            "orthogonal AVA/DA/VA backward params float freely; followed immediately by Stage 0B full 67/67 unfreeze (0 fixed)."
        )
    elif a.freeze_motor:
        assert a.mode == "rev_sensory", "--freeze-motor is only for mode=rev_sensory"
        active_idx = [i for i, p in enumerate(priors) if p.name in UPSTREAM_REV_ROUTING_PARAMS]
        frozen_names = [p.name for p in priors if p.name not in UPSTREAM_REV_ROUTING_PARAMS]
        free_names = [priors[i].name for i in active_idx]
        freeze_reason = (
            "Stage 1 pure 0 pA high-NaCl aversive escape upstream routing: 56 motor/A-class/D-class/muscle/global params "
            "held verbatim at promoted -0.270 BL/s B2-decoupled-polish while 11 upstream ASEL->AIB->AVA sensory-to-command "
            "params float freely; followed immediately by Stage 2 full 67/67 unfreeze (0 fixed)."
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
    sample_dt = a.dt_s * a.stride
    if a.mode == "rev_sensory":
        world_a, world_b = make_nacl_escape_worlds("rev_train_16s")
        sched_a = sched_b = None
    else:
        world_a = world_b = make_neutral_world()
        proto = "rev_train_16s" if a.mode == "rev_only" else "train_22s"
        sched_a, sched_b = make_bidir_schedules(
            assets, avb_pA=a.avb_pA, pvc_pA=a.pvc_pA, ava_pA=a.ava_pA,
            n_chunks_a=n_steps_a // a.stride, n_chunks_b=n_steps_b // a.stride,
            sample_dt=sample_dt, protocol=proto,
        )

    drive_str = f"0 pA NaCl(50/250mM) tonic_min={chemo_tonic_min}" if a.mode == "rev_sensory" else f"AVB={a.avb_pA} PVC={a.pvc_pA} AVA={a.ava_pA} pA"
    print(
        f"MOV-02 Agar trainer | mode={a.mode} | init={init_label} | decouple_avb_gap={a.decouple_avb_gap} | {drive_str} | "
        f"{len(active_idx)}/{len(priors)} free ({len(frozen_names)} frozen) | device={jax.devices()[0]} | popsize={a.popsize} steps={n_steps_a}+{n_steps_b} train_s={a.train_seconds:.0f}",
        flush=True,
    )

    if is_rev:
        @jax.jit
        def eval_batch(z_batch: jnp.ndarray):
            return jax.vmap(
                lambda z: score_rev_only_agar_jax(
                    z, assets, priors, world_a, sched_a, sched_b,
                    world_b=world_b, chemo_tonic_min=chemo_tonic_min,
                    decouple_avb_gap=a.decouple_avb_gap,
                    dt_s=a.dt_s, n_steps_a=n_steps_a, n_steps_b=n_steps_b,
                    brain_substeps=a.brain_substeps, stride=a.stride,
                )
            )(z_batch)
    else:
        @jax.jit
        def eval_batch(z_batch: jnp.ndarray):
            return jax.vmap(
                lambda z: score_bidir_agar_jax(
                    z, assets, priors, world_a, sched_a, sched_b,
                    decouple_avb_gap=a.decouple_avb_gap,
                    dt_s=a.dt_s, n_steps_a=n_steps_a, n_steps_b=n_steps_b,
                    brain_substeps=a.brain_substeps, stride=a.stride,
                )
            )(z_batch)

    t0 = time.time()
    probe = np.repeat(x0[None, :], a.popsize, axis=0)
    l0_b, m0_b = eval_batch(jnp.asarray(probe, dtype=jnp.float64))
    jax.block_until_ready(l0_b)
    disp_keys = (
        ("loss", "passed", "rest0_rng", "stop_rng", "nocue_rng", "rev1_brms", "rev1_wquad", "rev1_fwd", "rev1_freq", "rev1_band", "rev2_fwd")
        if is_rev
        else ("loss", "passed", "rest0_rng", "stop1_rng", "stop2_rng", "nocue_rng", "fwd1_fwd", "fwd1_wquad", "rev_fwd", "rev_wquad", "rev_brms", "rev_freq", "fwd2_fwd")
    )
    m0_disp = {k: round(float(np.asarray(m0_b[k])[0]), 4) for k in disp_keys}
    print(f"JIT compiled in {time.time() - t0:.1f}s | {init_label} baseline: {m0_disp}", flush=True)

    rng = np.random.default_rng(a.seed)
    restarts = 0
    best_pool: list[tuple[float, list[float], dict[str, float]]] = [
        (float(np.asarray(l0_b)[0]), [float(v) for v in x0], {k: float(np.asarray(m0_b[k])[0]) for k in m0_b})
    ]
    out_prefix = "rev_sensory_agar" if a.mode == "rev_sensory" else ("rev_only_agar" if a.mode == "rev_only" else "bidir_agar")
    out_path = os.path.join(a.out, f"{out_prefix}_seed{a.seed}.json")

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
            center = np.clip(best_z[active_idx] + rng.normal(0.0, 0.35, size=len(active_idx)), -3.0, 3.0)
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
                "stage": f"H3.1_{out_prefix}",
                "mode": a.mode,
                "control_mode": "rev_sensory_nacl" if a.mode == "rev_sensory" else ("rev_command" if a.mode == "rev_only" else "bidir_command"),
                "medium": "agar",
                "proprio_mode": "boyle2012",
                "enable_a_proprio": True,
                "decouple_avb_gap": bool(a.decouple_avb_gap),
                "chemo_tonic_min": chemo_tonic_min,
                "avb_pA": 0.0 if a.mode == "rev_sensory" else a.avb_pA,
                "pvc_pA": 0.0 if a.mode == "rev_sensory" else a.pvc_pA,
                "ava_pA": 0.0 if a.mode == "rev_sensory" else a.ava_pA,
                "init_from": a.init_from,
                "init_mode": a.init_mode,
                "freeze_rev": bool(a.freeze_rev),
                "freeze_fwd": bool(a.freeze_fwd),
                "freeze_motor": bool(a.freeze_motor),
                "free_params": free_names,
                "frozen_params": frozen_names,
                "freeze_reason": freeze_reason,
                "core_fit": core_fit,
                "core_index": core_index,
                "bridge_meta": bridge_meta,
                "config": {
                    "dt_s": a.dt_s,
                    "train_n_steps_a": n_steps_a,
                    "train_n_steps_b": n_steps_b,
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
