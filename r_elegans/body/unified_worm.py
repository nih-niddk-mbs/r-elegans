"""Single Unified H3.1 C. elegans Worm combining all 5 validated skill circuits via neuromodulatory state switching.

Architecture (ONE frozen CORE-seed1 302-neuron brain, ONE SI body, ONE checkpoint):
  - Base state (Foraging & 2D Chemotaxis):  C12-chemo-polish  (68-D, AWA + AWC->RIA, 0 pA)
  - Escape modulator m_esc(t)  [tyramine/octopamine-like]:
      Triggered causally by sensed high NaCl (>120 mM at the nose tip -> ASEL).
      Smoothly blends circuit gains toward E2-escape-polish (-0.332 BL/s tail-to-head reversal).
  - Omega modulator m_omega(t) [post-reversal / RIV-coupled reorientation]:
      Triggered causally on the falling edge of an escape bout (canonical Gray 2005 sequence:
      hit barrier -> reverse -> omega turn -> crawl away in new heading) or direct RIVL/R depolarization.
      Smoothly blends circuit gains toward O4-omega-tight (+129 deg reorientation).
  - Swim modulator m_swim(t)   [dopamine-like medium sensing, Vidal-Gadea 2011]:
      Triggered causally by physical medium (agar=0, liquid=1).
      Smoothly blends circuit gains toward L3-liq-head-polish (1.75 Hz SI water swimming).

All 194 H3.1 CORE single-cell params, Bridge v3, 2,921 Fenyves signed edges, Wang 2024 NMJ signs,
bias_pA = 0.0, and SI Lighthill body mechanics remain 100% frozen. No task oracle enters the worm.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from r_elegans.body.actuation import MuscleBodyState, initialize_muscle_body, muscle_body_step
from r_elegans.body.embodied_sensory import (
    EmbodiedSensoryConfig,
    EmbodiedSensoryState,
    initial_embodied_sensory_state,
    transduce_sensory_signals,
)
from r_elegans.body.h31_worm import (
    WormStaticAssets,
    apply_circuit_params,
    circuit_priors_unified,
    decode_circuit_z,
)
from r_elegans.body.neuromuscular import project_muscles_to_joints
from r_elegans.brain.conductance_network_h31 import (
    H31NetworkConfig,
    H31NetworkState,
    advance_h31_network,
    initial_h31_network_state,
)
from r_elegans.model import load_builtin_model

Array = jax.Array


@dataclass(frozen=True)
class NeuromodConfig:
    """Continuous, causally-driven neuromodulatory state-switching kinetics (no oracle labels)."""

    nacl_thr_um: float = 150000.0
    nacl_slope_um: float = 10000.0
    tau_esc_on_s: float = 0.12
    tau_esc_off_s: float = 0.45
    tau_omega_on_s: float = 0.12
    tau_omega_off_s: float = 0.65
    omega_hold_s: float = 2.0
    omega_riv_drive_pA: float = 20.0
    medium_is_liquid: float = 0.0  # 0.0 = agar, 1.0 = liquid (dopamine PDE/CEP/ADE viscosity switch)
    enable_post_escape_omega: bool = True
    # Tier-1 sensory thresholds (zero artificial task labels; pure sensory transduction)
    thermo_thr_C: float = 0.8
    thermo_slope_C: float = 0.12
    co2_thr_pct: float = 2.5
    co2_slope_pct: float = 0.35
    o2_thr_pct: float = 26.0
    o2_slope_pct: float = 0.6
    sensory_gain_pA: float = 25.0


class Tier1World(NamedTuple):
    """Optional piecewise-constant Tier-1 sensory world (thermotaxis, aerotaxis, mechanosensory touch).

    - Thermal gradient: T(y) = thermo_pref_C + thermo_grad_C_per_mm_y * y_mm  (AFDL/R)
    - Gas schedule:     co2_pct (BAGL/R), o2_pct (URXL/R)
    - Touch schedule:   touch_ant (ALML/ALMR/AVM -> reversal), touch_post (PLML/PLMR/PVM -> fwd escape)
    """

    times_s: Array
    co2_pct: Array
    o2_pct: Array
    touch_ant: Array
    touch_post: Array
    thermo_pref_C: float = 20.0
    thermo_grad_C_per_mm_y: float = 0.0


def tier1_neuron_indices() -> dict[str, Array]:
    """Exact 302-neuron indices for all Tier-1 sensory modalities."""

    ids = list(load_builtin_model().neuron_ids)
    return {
        "AFD": jnp.asarray([ids.index("AFDL"), ids.index("AFDR")], dtype=jnp.int32),
        "BAG": jnp.asarray([ids.index("BAGL"), ids.index("BAGR")], dtype=jnp.int32),
        "URX": jnp.asarray([ids.index("URXL"), ids.index("URXR")], dtype=jnp.int32),
        "ALM_AVM": jnp.asarray([ids.index("ALML"), ids.index("ALMR"), ids.index("AVM")], dtype=jnp.int32),
        "PLM_PVM": jnp.asarray([ids.index("PLML"), ids.index("PLMR"), ids.index("PVM")], dtype=jnp.int32),
        "PVM": jnp.asarray([ids.index("PVM")], dtype=jnp.int32),
    }


class Tier2Config(NamedTuple):
    """Optional Tier-2 internal-state & physiological modules inside the same UnifiedNeuromodWorm.

    - Dwelling/Roaming (NSML/R serotonin): slows forward drive on food (area-restricted search vs roaming).
    - Sleep/Lethargus (RIS/ALA GABA/FLP-11): global quiescence suppressing locomotion & pharyngeal pumping.
    - Defecation Motor Program (AVL/DVB): periodic pBoc -> aBoc -> Exp intestinal pacemaker.
    - Feeding / Pharyngeal Pumping (MCL/R, M3L/R): ~4.2 Hz food-driven pumping suppressed during sleep.
    """

    food_present: float = 0.0        # [0, 1] bacterial lawn density
    sleep_drive: float = 0.0         # [0, 1] stress/fatigue sleep pressure
    dwell_speed_scale: float = 0.45  # slowing factor on food (Sawin 2000)
    tau_dwell_s: float = 0.8
    tau_sleep_s: float = 0.4
    dmp_enabled: bool = False
    dmp_period_s: float = 45.0       # canonical ~45 s C. elegans defecation cycle
    dmp_exp_width_s: float = 1.2     # AVL/DVB expulsion burst width
    feeding_enabled: bool = False
    pump_hz_on_food: float = 4.2     # canonical ~4 Hz on-food pharyngeal pumping
    internal_gain_pA: float = 20.0


def tier2_neuron_indices() -> dict[str, Array]:
    """Exact 302-neuron indices for all Tier-2 internal-state & physiological neurons."""

    ids = list(load_builtin_model().neuron_ids)
    return {
        "NSM": jnp.asarray([ids.index("NSML"), ids.index("NSMR")], dtype=jnp.int32),
        "RIS_ALA": jnp.asarray([ids.index("RIS"), ids.index("ALA")], dtype=jnp.int32),
        "AVL_DVB": jnp.asarray([ids.index("AVL"), ids.index("DVB")], dtype=jnp.int32),
        "MC": jnp.asarray([ids.index("MCL"), ids.index("MCR")], dtype=jnp.int32),
        "M3": jnp.asarray([ids.index("M3L"), ids.index("M3R")], dtype=jnp.int32),
    }


class Tier3Config(NamedTuple):
    """Optional Tier-3 plasticity & associative learning inside the same UnifiedNeuromodWorm.

    - Sensory Adaptation / Habituation: prolonged aversive stimulus builds slow m_adapt that attenuates escape drive.
    - Associative Learning (valence flip): pairing an attractive CS cue (diacetyl/odor) with an aversive US
      (starvation/shock) builds m_assoc, flipping the worm from attraction (forage) to avoidance (escape + omega).
    """

    adapt_enabled: bool = False
    adapt_strength: float = 0.85     # max attenuation of escape drive when fully habituated
    tau_adapt_s: float = 3.0
    tau_deadapt_s: float = 8.0
    assoc_enabled: bool = False
    assoc_cs_present: float = 0.0    # [0, 1] conditioned odor/salt cue strength
    assoc_us_aversive: float = 0.0   # [0, 1] aversive US pairing during conditioning window
    assoc_cond_end_s: float = 0.0    # end of conditioning window (s)
    assoc_test_start_s: float = 0.0  # start of recall test window (s)
    tau_assoc_learn_s: float = 2.0
    tau_assoc_forget_s: float = 30.0


def _sample_tier1(t_s: Array, t1: Tier1World) -> tuple[Array, Array, Array, Array]:
    idx = jnp.clip(jnp.searchsorted(t1.times_s, t_s, side="right") - 1, 0, t1.times_s.shape[0] - 1)
    return t1.co2_pct[idx], t1.o2_pct[idx], t1.touch_ant[idx], t1.touch_post[idx]


class UnifiedWormParams(NamedTuple):
    """Unified 72-D z-space prototypes for all 5 skills inside ONE worm."""

    z_forage: Array   # (72,) from C12-chemo-polish (68-D -> 72-D, includes R2 forward crawl + AWC->RIA chemotaxis)
    z_escape: Array   # (72,) from E2-escape-polish (67-D -> 72-D, A-class params mapped 63..66 -> 68..71)
    z_omega: Array    # (72,) from O4-omega-tight   (63-D -> 72-D)
    z_swim: Array     # (72,) from L3-liq-head-polish (63-D -> 72-D)


class UnifiedWormState(NamedTuple):
    brain: H31NetworkState
    body: MuscleBodyState
    sens: EmbodiedSensoryState
    curv_prev: Array       # (11,) B-class filtered curvature
    a_curv_prev: Array     # (11,) A-class filtered curvature (independent lag a_tau_s, exact match to h31_worm.py)
    head_prev: Array       # ()
    ria_slow: Array        # ()
    m_esc: Array           # () in [0, 1]
    m_omega: Array         # () in [0, 1]
    esc_was_active: Array  # () in [0, 1] hysteresis for falling-edge omega trigger
    omega_timer_s: Array   # () remaining post-escape omega turn window
    m_dwell: Array         # () serotonin dwelling state in [0, 1]
    m_sleep: Array         # () RIS/ALA sleep state in [0, 1]
    dmp_phase: Array       # () intestinal DMP pacemaker phase in [0, 1)
    pump_phase: Array      # () 1-D pharynx pumping phase in [0, 1)
    m_adapt: Array         # () sensory adaptation / habituation trace in [0, 1]
    m_assoc: Array         # () associative aversion memory trace in [0, 1]


def _embed_skill_z(z_raw: np.ndarray) -> np.ndarray:
    """Embed a 63-D (R2/L3/O4), 67-D (E2), or 68-D (C12) skill vector into the unified 72-D layout."""

    z = np.asarray(z_raw, dtype=np.float64)
    out = np.zeros((72,), dtype=np.float64)
    if z.shape[0] == 72:
        out[:] = z
    elif z.shape[0] == 68:
        out[:68] = z
    elif z.shape[0] == 67:
        out[:63] = z[:63]
        out[68:72] = z[63:67]  # A-class params live at indices 68..71 in the 72-D unified space
    elif z.shape[0] == 63:
        out[:63] = z[:63]
    else:
        raise ValueError(f"Unsupported skill z length: {z.shape[0]} (expected 63, 67, 68, or 72)")
    return out


def build_unified_params_from_z(
    z_forage: np.ndarray,
    z_escape: np.ndarray,
    z_omega: np.ndarray,
    z_swim: np.ndarray,
) -> UnifiedWormParams:
    return UnifiedWormParams(
        z_forage=jnp.asarray(_embed_skill_z(z_forage), dtype=jnp.float64),
        z_escape=jnp.asarray(_embed_skill_z(z_escape), dtype=jnp.float64),
        z_omega=jnp.asarray(_embed_skill_z(z_omega), dtype=jnp.float64),
        z_swim=jnp.asarray(_embed_skill_z(z_swim), dtype=jnp.float64),
    )


def load_unified_params_from_checkpoints(
    forage_json: str,
    escape_json: str,
    omega_json: str,
    swim_json: str,
) -> UnifiedWormParams:
    """Load the unified single-worm parameter bundle from our 4 validated skill checkpoints."""

    def _z(path: str) -> np.ndarray:
        return np.asarray(json.load(open(path))["candidates"][0]["z"], dtype=np.float64)

    return build_unified_params_from_z(_z(forage_json), _z(escape_json), _z(omega_json), _z(swim_json))


def save_unified_checkpoint(
    out_path: str,
    params: UnifiedWormParams,
    neuromod: NeuromodConfig,
    core_fit: str,
    sources: dict[str, str],
) -> None:
    """Save ONE single unified worm checkpoint file (replaces parallel per-skill files)."""

    payload = {
        "schema": "h31_unified_neuromod_worm_v1",
        "core_fit": core_fit,
        "sources": sources,
        "neuromod": neuromod.__dict__,
        "priors": [p.__dict__ for p in circuit_priors_unified()],
        "params": {
            "z_forage": [float(v) for v in np.asarray(params.z_forage)],
            "z_escape": [float(v) for v in np.asarray(params.z_escape)],
            "z_omega": [float(v) for v in np.asarray(params.z_omega)],
            "z_swim": [float(v) for v in np.asarray(params.z_swim)],
        },
    }
    with open(out_path, "w") as f:
        json.dump(payload, f, indent=2)


def riv_neuron_indices() -> Array:
    ids = list(load_builtin_model().neuron_ids)
    return jnp.asarray([ids.index("RIVL"), ids.index("RIVR")], dtype=jnp.int32)


def rollout_unified_worm(
    uparams: UnifiedWormParams,
    assets: WormStaticAssets,
    world,
    *,
    neuromod: NeuromodConfig = NeuromodConfig(),
    dt_s: float = 0.004,
    n_steps: int = 3750,
    brain_substeps: int = 20,
    config: H31NetworkConfig = H31NetworkConfig(),
    stride: int = 5,
    chemo_tonic_min: float = 0.50,
    hold_voltage: bool = False,
    zero_chemical: bool = False,
    ablate_escape: bool = False,
    ablate_omega: bool = False,
    ablate_swim: bool = False,
    tier1_world: Tier1World | None = None,
    ablate_thermo: bool = False,
    ablate_aero: bool = False,
    ablate_touch: bool = False,
    tier2_config: Tier2Config | None = None,
    ablate_dwelling: bool = False,
    ablate_sleep: bool = False,
    ablate_dmp: bool = False,
    ablate_feeding: bool = False,
    tier3_config: Tier3Config | None = None,
    ablate_adaptation: bool = False,
    ablate_learning: bool = False,
):
    """Simulate ONE unified neuromodulated worm end-to-end and return trajectories + modulator traces.

    Returns dict of strided arrays: angles, pos, head, m_esc, m_omega, m_swim (+ Tier-2 & Tier-3 traces).
    """

    priors = circuit_priors_unified()
    riv_idx = riv_neuron_indices()
    t1_idx = tier1_neuron_indices()
    t2_idx = tier2_neuron_indices()
    t2 = tier2_config if tier2_config is not None else Tier2Config()
    t3 = tier3_config if tier3_config is not None else Tier3Config()
    t1_w = tier1_world if tier1_world is not None else Tier1World(
        times_s=jnp.array([0.0], dtype=jnp.float64),
        co2_pct=jnp.array([0.0], dtype=jnp.float64),
        o2_pct=jnp.array([21.0], dtype=jnp.float64),
        touch_ant=jnp.array([0.0], dtype=jnp.float64),
        touch_post=jnp.array([0.0], dtype=jnp.float64),
        thermo_pref_C=20.0,
        thermo_grad_C_per_mm_y=0.0,
    )
    s_cfg = EmbodiedSensoryConfig(chemical_gain_nS=1.0, b_bend_gain_nS=0.0, dva_gain_nS=1.0, smdd_gain_nS=0.0)
    m_swim_const = jnp.asarray(0.0 if ablate_swim else neuromod.medium_is_liquid, dtype=jnp.float64)

    # Precompute initial network state using the base foraging circuit
    vals_init = decode_circuit_z(uparams.z_forage, priors)
    net0, _, _, _, _, _ = apply_circuit_params(
        vals_init, assets, decouple_avb_gap=False, enable_awc_steering=True
    )
    brain0 = initial_h31_network_state(net0, config)
    body0 = initialize_muscle_body(12)
    j_idx = jnp.arange(11, dtype=jnp.float64)
    body0 = body0._replace(joint_angles=0.05 * jnp.sin(2.0 * math.pi * j_idx / 11.0))
    sens0 = initial_embodied_sensory_state(body0, assets.body_params, world, s_cfg)
    curv0 = assets.proprio_curv_sign * body0.joint_angles / assets.body_params.mechanics.segment_length
    head0 = assets.sensory_maps.head_weights @ curv0 / s_cfg.curvature_reference_per_m
    ria_slow0 = jnp.mean(brain0.voltage_mV[assets.ria_indices])
    state0 = UnifiedWormState(
        brain=brain0,
        body=body0,
        sens=sens0,
        curv_prev=curv0,
        a_curv_prev=curv0,
        head_prev=head0,
        ria_slow=ria_slow0,
        m_esc=jnp.asarray(0.0, dtype=jnp.float64),
        m_omega=jnp.asarray(0.0, dtype=jnp.float64),
        esc_was_active=jnp.asarray(0.0, dtype=jnp.float64),
        omega_timer_s=jnp.asarray(0.0, dtype=jnp.float64),
        m_dwell=jnp.asarray(0.0, dtype=jnp.float64),
        m_sleep=jnp.asarray(0.0, dtype=jnp.float64),
        dmp_phase=jnp.asarray(0.0, dtype=jnp.float64),
        pump_phase=jnp.asarray(0.0, dtype=jnp.float64),
        m_adapt=jnp.asarray(0.0, dtype=jnp.float64),
        m_assoc=jnp.asarray(0.0, dtype=jnp.float64),
    )

    n_chunks = n_steps // stride
    occ0 = sens0.receptor
    a_esc_on = -jnp.expm1(-dt_s / neuromod.tau_esc_on_s)
    a_esc_off = -jnp.expm1(-dt_s / neuromod.tau_esc_off_s)
    a_om_on = -jnp.expm1(-dt_s / neuromod.tau_omega_on_s)
    a_om_off = -jnp.expm1(-dt_s / neuromod.tau_omega_off_s)
    a_dwell = -jnp.expm1(-dt_s / t2.tau_dwell_s)
    a_sleep = -jnp.expm1(-dt_s / t2.tau_sleep_s)
    a_adapt_on = -jnp.expm1(-dt_s / max(t3.tau_adapt_s, 1e-3))
    a_adapt_off = -jnp.expm1(-dt_s / max(t3.tau_deadapt_s, 1e-3))
    a_assoc_on = -jnp.expm1(-dt_s / max(t3.tau_assoc_learn_s, 1e-3))
    a_assoc_off = -jnp.expm1(-dt_s / max(t3.tau_assoc_forget_s, 1e-3))

    def _step(st: UnifiedWormState, _):
        # 1. Determine current sensory-driven neuromodulator state from last sensed NaCl + Tier-1 senses
        c_nacl_prev = jnp.where(zero_chemical, 50000.0, st.sens.receptor[2] * 50000.0 / jnp.maximum(1.0 - st.sens.receptor[2], 1e-6))
        esc_nacl = jnp.where(zero_chemical, 0.0, jax.nn.sigmoid((c_nacl_prev - neuromod.nacl_thr_um) / neuromod.nacl_slope_um))

        # Tier-1 sensory sampling (strictly causal from nose position & physical world schedules)
        co2_p, o2_p, t_ant, t_post = _sample_tier1(st.body.time, t1_w)
        y_mm = st.body.position[1] * 1e3
        t_dev_C = jnp.abs(t1_w.thermo_grad_C_per_mm_y * y_mm)
        esc_thermo = jnp.where(
            ablate_thermo | (t1_w.thermo_grad_C_per_mm_y == 0.0),
            0.0,
            jax.nn.sigmoid((t_dev_C - neuromod.thermo_thr_C) / neuromod.thermo_slope_C),
        )
        esc_co2 = jax.nn.sigmoid((co2_p - neuromod.co2_thr_pct) / neuromod.co2_slope_pct)
        esc_o2 = jax.nn.sigmoid((o2_p - neuromod.o2_thr_pct) / neuromod.o2_slope_pct)
        esc_aero = jnp.where(ablate_aero, 0.0, jnp.maximum(esc_co2, esc_o2))
        t_ant_eff = jnp.where(ablate_touch, 0.0, t_ant)
        t_post_eff = jnp.where(ablate_touch, 0.0, t_post)

        # Combined aversive escape drive (NaCl | Thermotaxis | Aerotaxis | Anterior Touch), suppressed by Posterior Touch
        raw_esc_drive = jnp.maximum(jnp.maximum(esc_nacl, esc_thermo), jnp.maximum(esc_aero, t_ant_eff))

        # Tier-3 plasticity: sensory adaptation (habituation) & associative valence flip
        adapt_on = bool(t3.adapt_enabled) and (not ablate_adaptation)
        adapt_tgt = jnp.where(adapt_on, raw_esc_drive, 0.0)
        a_ad = jnp.where(adapt_tgt > st.m_adapt, a_adapt_on, a_adapt_off)
        m_adapt = jnp.where(adapt_on, jnp.clip(st.m_adapt + a_ad * (adapt_tgt - st.m_adapt), 0.0, 1.0), 0.0)

        assoc_on = bool(t3.assoc_enabled) and (not ablate_learning)
        in_cond = (st.body.time < t3.assoc_cond_end_s) & (t3.assoc_cs_present > 0.0) & (t3.assoc_us_aversive > 0.0)
        assoc_tgt = jnp.where(assoc_on & in_cond, jnp.asarray(t3.assoc_us_aversive * t3.assoc_cs_present, dtype=jnp.float64), 0.0)
        a_as = jnp.where(in_cond, a_assoc_on, a_assoc_off)
        m_assoc = jnp.where(assoc_on, jnp.clip(st.m_assoc + a_as * (assoc_tgt - st.m_assoc), 0.0, 1.0), 0.0)
        in_recall = (st.body.time >= t3.assoc_test_start_s) & (t3.assoc_cs_present > 0.0)
        esc_assoc = jnp.where(assoc_on & in_recall, m_assoc * t3.assoc_cs_present, 0.0)

        esc_drive = jnp.maximum(raw_esc_drive * (1.0 - t3.adapt_strength * m_adapt), esc_assoc)
        esc_drive = esc_drive * (1.0 - t_post_eff)
        esc_drive = jnp.where(ablate_escape, 0.0, esc_drive)
        a_esc = jnp.where(esc_drive > st.m_esc, a_esc_on, a_esc_off)
        m_esc = jnp.clip(st.m_esc + a_esc * (esc_drive - st.m_esc), 0.0, 1.0)

        # Falling edge of an escape bout launches a brief post-reversal omega turn (Gray 2005)
        esc_active_now = (m_esc > 0.55).astype(jnp.float64)
        falling_edge = (st.esc_was_active > 0.5) & (esc_drive < 0.30) & neuromod.enable_post_escape_omega
        timer = jnp.where(
            falling_edge & (~ablate_omega),
            jnp.asarray(neuromod.omega_hold_s, dtype=jnp.float64),
            jnp.maximum(0.0, st.omega_timer_s - dt_s),
        )
        omega_drive = jnp.where(ablate_omega, 0.0, (timer > 0.0).astype(jnp.float64))
        a_om = jnp.where(omega_drive > st.m_omega, a_om_on, a_om_off)
        m_omega = jnp.clip(st.m_omega + a_om * (omega_drive - st.m_omega), 0.0, 1.0)

        # Normalized convex blend across the 4 neuromodulatory states (sum = 1.0)
        w_esc = m_esc * (1.0 - m_swim_const)
        w_om = m_omega * (1.0 - m_swim_const) * (1.0 - m_esc)
        w_sw = m_swim_const
        w_fo = jnp.maximum(0.0, 1.0 - w_esc - w_om - w_sw)
        z_eff = (
            w_fo * uparams.z_forage
            + w_esc * uparams.z_escape
            + w_om * uparams.z_omega
            + w_sw * uparams.z_swim
        )
        vals = decode_circuit_z(z_eff, priors)

        # 2. Apply blended circuit gains cleanly to the frozen CORE-seed1 network
        # Apply E2's decouple_avb_gap when escape is active, and C12's AWC release offset only when foraging!
        net, sp, nmj_gain, nmj_thr, rel_slope, m_params = apply_circuit_params(
            vals, assets, decouple_avb_gap=False, enable_awc_steering=True
        )
        # Restore rel_off_sensory on AWCL/R when NOT in foraging mode (E2/O4/L3 were trained without independent rel_off_AWC)
        rel_thr_esc = assets.v_rest_iso + vals[27]  # rel_off_sensory is index 27
        rel_thr_eff = jnp.where(
            (assets.awc_mask > 0.5) & (w_fo < 0.5),
            w_fo * net.release_threshold_mV + (1.0 - w_fo) * rel_thr_esc,
            net.release_threshold_mV,
        )
        # In escape mode (E2), decouple AVB<->B gap from gap_global (exact match to E2-escape-polish!)
        gap_avb_b_mask = assets.gap_block_masks[2]
        gap_g_dec = jnp.where(
            gap_avb_b_mask > 0.5,
            assets.base_net.gap_g_nS * vals[21],  # gap_AVB_B is index 21
            net.gap_g_nS,
        )
        gap_g_eff = w_esc * gap_g_dec + (1.0 - w_esc) * net.gap_g_nS
        net = net._replace(release_threshold_mV=rel_thr_eff, gap_g_nS=gap_g_eff)
        chem_g_nS = jnp.where(zero_chemical, 0.0, sp[0])
        awc_phasic_g_nS = jnp.where(zero_chemical, 0.0, vals[66]) * w_fo
        chemo_tonic = chemo_tonic_min + (1.0 - chemo_tonic_min) * jax.nn.sigmoid(sp[1])

        b_db_g = sp[2]
        b_vb_g = sp[3]
        b_tau_s = jnp.clip(sp[4], 0.005, 0.5)
        dva_g_nS = sp[5]
        smdd_g_nS = sp[6]
        smdv_g_nS = sp[7]
        smd_tau_s = jnp.clip(sp[8], 0.01, 0.6)

        a_da_g = vals[68] * w_esc
        a_va_g = vals[69] * w_esc
        a_tau_s = jnp.clip(vals[70], 0.005, 0.5)
        a_gains_21 = jnp.where(assets.da_local_mask > 0.5, a_da_g, a_va_g)

        ria_gain = vals[63] * w_fo
        ria_tau_s = jnp.clip(vals[64], 0.05, 4.0)
        ria_alpha = -jnp.expm1(-dt_s / ria_tau_s)
        ria_slope = jnp.clip(vals[65], 0.2, 20.0)

        # 3. Exact sensory transduction matching h31_worm.py
        sens1, mem, obs = transduce_sensory_signals(
            st.sens,
            st.body,
            assets.body_params,
            world,
            assets.sensory_maps,
            dt_s,
            s_cfg,
            gain_multipliers=jnp.array([chem_g_nS * (1.0 - chemo_tonic), 0.0, dva_g_nS], dtype=jnp.float64),
        )
        tonic_resp = sens1.receptor - occ0
        signed_tonic = jnp.array([
            tonic_resp[0], tonic_resp[0],
            -tonic_resp[1], -tonic_resp[1],
            tonic_resp[2], -tonic_resp[2],
        ])
        tonic_exc = chem_g_nS * chemo_tonic * jnp.maximum(signed_tonic, 0.0)
        tonic_exc = jnp.where(w_fo > 0.5, tonic_exc.at[2:4].set(0.0), tonic_exc)
        tonic_inh_awc = (1.0 - w_fo) * chem_g_nS * chemo_tonic * jnp.maximum(tonic_resp[1], 0.0)
        awc_exc = awc_phasic_g_nS * jnp.maximum(-obs.chemical_response[1], 0.0)
        awc_inh = awc_phasic_g_nS * jnp.maximum(obs.chemical_response[1], 0.0)
        mem_g = mem.conductance_nS.at[assets.sensory_maps.chemical_indices].add(tonic_exc)
        mem_g = mem_g.at[assets.sensory_maps.chemical_indices[2:4]].add(awc_exc + awc_inh + tonic_inh_awc)
        mem_wr = mem.weighted_reversal_pA.at[assets.sensory_maps.chemical_indices[2:4]].add(
            s_cfg.inhibitory_reversal_mV * (awc_inh + tonic_inh_awc)
        )

        # Proprioception (B-class + A-class scaled by m_esc + opposing SMD)
        curv_raw = assets.proprio_curv_sign * st.body.joint_angles / assets.body_params.mechanics.segment_length
        b_alpha = -jnp.expm1(-dt_s / b_tau_s)
        curv_b = st.curv_prev + b_alpha * (curv_raw - st.curv_prev)
        b_stretch = (assets.sensory_maps.b_receptive_weights @ curv_b) / s_cfg.curvature_reference_per_m
        b_act = jnp.maximum(jnp.tanh(assets.sensory_maps.b_dorsal_sign * b_stretch), 0.0)
        b_gains_18 = jnp.where(assets.db_local_mask > 0.5, b_db_g, b_vb_g)
        mem_g = mem_g.at[assets.sensory_maps.b_indices].add(b_gains_18 * b_act)

        a_alpha = -jnp.expm1(-dt_s / a_tau_s)
        curv_a = st.a_curv_prev + a_alpha * (curv_raw - st.a_curv_prev)
        a_stretch = (assets.a_receptive_weights @ curv_a) / s_cfg.curvature_reference_per_m
        a_act = jnp.maximum(jnp.tanh(assets.a_dorsal_sign * a_stretch), 0.0)
        mem_g = mem_g.at[assets.a_indices].add(a_gains_21 * a_act)

        head_raw = assets.sensory_maps.head_weights @ curv_raw / s_cfg.curvature_reference_per_m
        s_alpha = -jnp.expm1(-dt_s / smd_tau_s)
        head_f = st.head_prev + s_alpha * (head_raw - st.head_prev)
        mem_g = mem_g.at[assets.sensory_maps.smdd_indices].add(smdd_g_nS * jnp.maximum(jnp.tanh(-head_f), 0.0))
        mem_g = mem_g.at[assets.smdv_indices].add(smdv_g_nS * jnp.maximum(jnp.tanh(head_f), 0.0))

        # RIA axonal compartments (exact match to h31_worm.py; active in foraging mode)
        ria_v = jnp.mean(st.brain.voltage_mV[assets.ria_indices])
        ria_slow = st.ria_slow + ria_alpha * (ria_v - st.ria_slow)
        ria_sig = ria_gain * jnp.tanh((ria_v - ria_slow) / 2.0)
        gate_d = jax.nn.sigmoid(ria_slope * head_f)
        gate_v = jax.nn.sigmoid(-ria_slope * head_f)
        exc_s = jnp.maximum(ria_sig, 0.0)
        inh_s = jnp.maximum(-ria_sig, 0.0)
        g_d_exc, g_v_exc = exc_s * gate_d, exc_s * gate_v
        g_d_inh, g_v_inh = inh_s * gate_d, inh_s * gate_v
        mem_g = mem_g.at[assets.head_dorsal_indices].add(g_d_exc + g_d_inh)
        mem_g = mem_g.at[assets.head_ventral_indices].add(g_v_exc + g_v_inh)
        mem_wr = mem_wr.at[assets.head_dorsal_indices].add(s_cfg.inhibitory_reversal_mV * g_d_inh)
        mem_wr = mem_wr.at[assets.head_ventral_indices].add(s_cfg.inhibitory_reversal_mV * g_v_inh)
        mem = mem._replace(conductance_nS=mem_g, weighted_reversal_pA=mem_wr)

        # Internal RIVL/R omega-turn pulse + primary Tier-1 & Tier-2 neuron drives (0 pA on all locomotor motor/command neurons!)
        dwell_tgt = jnp.where(ablate_dwelling, 0.0, jnp.asarray(t2.food_present, dtype=jnp.float64))
        m_dwell = jnp.clip(st.m_dwell + a_dwell * (dwell_tgt - st.m_dwell), 0.0, 1.0)
        sleep_tgt = jnp.where(ablate_sleep, 0.0, jnp.asarray(t2.sleep_drive, dtype=jnp.float64))
        m_sleep = jnp.clip(st.m_sleep + a_sleep * (sleep_tgt - st.m_sleep), 0.0, 1.0)

        dmp_on = bool(t2.dmp_enabled) and (not ablate_dmp)
        dmp_phase = jnp.mod(st.dmp_phase + dt_s / max(t2.dmp_period_s, 1e-3), 1.0) if dmp_on else st.dmp_phase
        exp_frac = t2.dmp_exp_width_s / max(t2.dmp_period_s, 1e-3)
        dmp_exp = jnp.where(dmp_on & (dmp_phase >= (1.0 - exp_frac)), 1.0, 0.0)

        feed_on = bool(t2.feeding_enabled) and (not ablate_feeding)
        pump_hz = t2.pump_hz_on_food * t2.food_present * (1.0 - 0.95 * m_sleep) if feed_on else 0.0
        pump_phase = jnp.mod(st.pump_phase + dt_s * pump_hz, 1.0)
        mc_act = jnp.where(feed_on, jnp.maximum(jnp.sin(2.0 * math.pi * pump_phase), 0.0), 0.0)
        m3_act = jnp.where(feed_on, jnp.maximum(-jnp.sin(2.0 * math.pi * pump_phase), 0.0), 0.0)

        i_inj = jnp.zeros((302,), dtype=jnp.float64).at[riv_idx].add(neuromod.omega_riv_drive_pA * m_omega)
        i_inj = i_inj.at[t1_idx["AFD"]].add(neuromod.sensory_gain_pA * esc_thermo)
        i_inj = i_inj.at[t1_idx["BAG"]].add(neuromod.sensory_gain_pA * jnp.where(ablate_aero, 0.0, esc_co2))
        i_inj = i_inj.at[t1_idx["URX"]].add(neuromod.sensory_gain_pA * jnp.where(ablate_aero, 0.0, esc_o2))
        i_inj = i_inj.at[t1_idx["ALM_AVM"]].add(neuromod.sensory_gain_pA * t_ant_eff)
        # PVM -> PVC (c=3, s=+1) avoids PLML/R gap junctions into AVA (keeps forward escape clean!)
        i_inj = i_inj.at[t1_idx["PVM"]].add(neuromod.sensory_gain_pA * t_post_eff)
        i_inj = i_inj.at[t2_idx["NSM"]].add(t2.internal_gain_pA * m_dwell)
        i_inj = i_inj.at[t2_idx["RIS_ALA"]].add(t2.internal_gain_pA * m_sleep)
        i_inj = i_inj.at[t2_idx["AVL_DVB"]].add(t2.internal_gain_pA * dmp_exp)
        i_inj = i_inj.at[t2_idx["MC"]].add(t2.internal_gain_pA * mc_act)
        i_inj = i_inj.at[t2_idx["M3"]].add(t2.internal_gain_pA * m3_act)

        brain_next = (
            st.brain
            if hold_voltage
            else advance_h31_network(
                st.brain, net, dt_s, brain_substeps, config,
                injected_current_pA=i_inj, membrane_input=mem,
            )
        )

        # NMJ -> muscle -> SI body (exact match to h31_worm.py)
        eff_nmj_w = assets.nmj_weights * nmj_gain[None, :]
        nmj_denom = jnp.maximum(eff_nmj_w.sum(axis=1), 1.0)
        signed_nmj = eff_nmj_w * assets.nmj_signs
        m_thr_vec = jnp.where(assets.dorsal_muscle_mask > 0.5, m_params[0], m_params[1])
        m_slope = jnp.maximum(m_params[2], 0.10)
        rel = jax.nn.sigmoid((brain_next.voltage_mV - nmj_thr) / rel_slope)
        drive = (signed_nmj @ rel) / nmj_denom
        # Tier-2 neuromodulatory gain scaling on locomotion (1.0 identically when Tier-2 inactive)
        loco_gain = (1.0 - (1.0 - t2.dwell_speed_scale) * m_dwell) * (1.0 - 0.96 * m_sleep)
        drive = drive * loco_gain
        muscles = jnp.clip(jax.nn.sigmoid((drive - m_thr_vec) / m_slope), 1e-5, 1.0 - 1e-5)
        dorsal, ventral = project_muscles_to_joints(muscles, assets.muscle_projection)
        body_next = muscle_body_step(st.body, assets.body_params, dorsal, ventral, dt_s)

        new_st = UnifiedWormState(
            brain=brain_next, body=body_next, sens=sens1,
            curv_prev=curv_b, a_curv_prev=curv_a, head_prev=head_f, ria_slow=ria_slow,
            m_esc=m_esc, m_omega=m_omega,
            esc_was_active=jnp.where(esc_active_now > 0.5, 1.0, jnp.where(falling_edge, 0.0, st.esc_was_active)),
            omega_timer_s=timer,
            m_dwell=m_dwell,
            m_sleep=m_sleep,
            dmp_phase=dmp_phase,
            pump_phase=pump_phase,
            m_adapt=m_adapt,
            m_assoc=m_assoc,
        )
        return new_st, None

    def _chunk(st, _):
        st_out, _ = jax.lax.scan(_step, st, None, length=stride)
        exp_frac = t2.dmp_exp_width_s / max(t2.dmp_period_s, 1e-3)
        dmp_exp_out = jnp.where(
            (bool(t2.dmp_enabled) and (not ablate_dmp)) & (st_out.dmp_phase >= (1.0 - exp_frac)),
            1.0,
            0.0,
        )
        pharynx_out = jnp.where(
            bool(t2.feeding_enabled) and (not ablate_feeding),
            jnp.maximum(jnp.sin(2.0 * math.pi * st_out.pump_phase), 0.0),
            0.0,
        )
        return st_out, (
            st_out.body.joint_angles,
            st_out.body.position,
            st_out.body.heading,
            st_out.m_esc,
            st_out.m_omega,
            m_swim_const,
            st_out.m_dwell,
            st_out.m_sleep,
            dmp_exp_out,
            pharynx_out,
            st_out.m_adapt,
            st_out.m_assoc,
        )

    _, (angles, pos, head, m_esc_t, m_om_t, m_sw_t, m_dw_t, m_sl_t, dmp_t, ph_t, m_ad_t, m_as_t) = jax.lax.scan(_chunk, state0, None, length=n_chunks)
    return {
        "angles": angles,
        "pos": pos,
        "head": head,
        "m_esc": m_esc_t,
        "m_omega": m_om_t,
        "m_swim": m_sw_t,
        "m_dwell": m_dw_t,
        "m_sleep": m_sl_t,
        "dmp_exp": dmp_t,
        "pharynx_act": ph_t,
        "m_adapt": m_ad_t,
        "m_assoc": m_as_t,
    }
