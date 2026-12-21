"""Closed-loop embodied worm coupling the H3.1 302-neuron brain to the 95-muscle SI liquid body.

All 194 single-cell H3.1 CORE electrophysiology parameters (conductances, capacitances, reversals, shared
channel kinetics, SLO2_FREE gating), all 2,921 Fenyves 2020 signed chemical edges, anatomical masks,
anatomical NMJ signs (Wang 2024; undetermined kept 0), bias_pA = 0.0, and SI Lighthill liquid body
mechanics remain 100% frozen.

Circuit & embodied transduction model (v2, 63 floating parameters, 0 fixed):
- Structured chemical & gap-junction pathway block multipliers across functional circuit layers.
- Scalar reversal for the Fenyves-undetermined (s=0) SMD<->SMD head cross-synapses (0 of 2,921 signed
  Fenyves edges modified).
- Per-layer chemical release offsets anchored to isolated rest V_rest_iso + shared release slope.
- Embodied proprioception:
    * Wen et al. 2012 anterior-shifted DB/VB ventral-cord stretch reception (separate DB & VB gains + lag).
    * Yeon et al. 2018 opposing negative-feedback head stretch reception: SMDD activated by ventral head
      bend (-head_bend), SMDV activated by dorsal head bend (+head_bend), with finite stretch lag tau_smd
      supporting a self-reversing head oscillator.
    * DVA global curvature magnitude proxy.
- Chemosensation (AWA/AWC/ASE) with optional sustained tonic receptor plateau (chemo_tonic_frac, matching
  Liu et al. 2018 sustained AWA plateau during continuous diacetyl exposure).
- Dorsal/ventral-balanced anatomical NMJ gains (compensating Wang 2024 EM contact count asymmetry:
  SMDV 395 vs SMDD 156, VB 338 vs DB 170, VD 362 vs DD 243) and separate dorsal/ventral muscle thresholds.
"""

from __future__ import annotations

import math
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from r_elegans.body.actuation import MuscleBodyParams, MuscleBodyState, initialize_muscle_body, muscle_body_step
from r_elegans.body.calibration import physical_muscle_body_params
from r_elegans.body.embodied_sensory import (
    ChemicalBathSchedule,
    EmbodiedSensoryConfig,
    EmbodiedSensoryState,
    SensoryMaps,
    build_sensory_maps,
    initial_embodied_sensory_state,
    transduce_sensory_signals,
)
from r_elegans.body.neuromuscular import (
    BODY_WALL_MUSCLE_NAMES,
    MuscleProjection,
    build_muscle_projection,
    muscle_longitudinal_positions,
    project_muscles_to_joints,
)
from r_elegans.brain.conductance_network_h31 import (
    H31NetworkConfig,
    H31NetworkModel,
    H31NetworkState,
    advance_h31_network,
    initial_h31_network_state,
)
from r_elegans.brain.edge_polarity import load_edge_polarity
from r_elegans.brain.ephys_priors import Prior
from r_elegans.model import load_builtin_model

Array = jax.Array

_SENSORY_PREFIXES = (
    "AWA", "AWC", "AWB", "ASE", "AFD", "ASG", "ASI", "ASJ", "ASK", "ADF", "ADL", "ASH",
    "BAG", "URX", "ALM", "AVM", "PLM", "PVM", "FLP", "PVD", "ADE", "PDE", "PHA", "PHB",
    "PHC", "CEP", "IL1", "IL2", "OLL", "OLQ", "URY", "ALN", "PLN", "SDQ", "AQR", "PQR",
)
_CMD_AVB_PREFIXES = ("AVB",)
_CMD_AVA_RIM_PREFIXES = ("AVA", "AVE", "AVD", "PVC", "RIM", "RIS")
_HEAD_MOTOR_PREFIXES = ("RMD", "SMD", "RME", "RIV", "RMH", "SIA", "SIB", "SMB", "URA")
_CORD_B_PREFIXES = ("VB", "DB")
_CORD_A_PREFIXES = ("VA", "DA", "AS", "PDA", "SAB")
_CORD_D_PREFIXES = ("VD", "DD")


def neuron_circuit_groups(neuron_ids: tuple[str, ...]) -> dict[str, np.ndarray]:
    """Boolean masks [302] for the 8 functional circuit layers used by structured pathway scaling."""

    def _mask(prefixes):
        return np.array([n.startswith(prefixes) for n in neuron_ids], dtype=bool)

    m_sens = _mask(_SENSORY_PREFIXES)
    m_avb = _mask(_CMD_AVB_PREFIXES)
    m_ava = _mask(_CMD_AVA_RIM_PREFIXES)
    m_head = _mask(_HEAD_MOTOR_PREFIXES)
    m_b = _mask(_CORD_B_PREFIXES)
    m_a = _mask(_CORD_A_PREFIXES)
    m_d = _mask(_CORD_D_PREFIXES)
    m_inter = ~(m_sens | m_avb | m_ava | m_head | m_b | m_a | m_d)
    return {
        "sensory": m_sens,
        "inter": m_inter,
        "AVB": m_avb,
        "AVA_RIM": m_ava,
        "head_motor": m_head,
        "cord_B": m_b,
        "cord_A": m_a,
        "cord_D": m_d,
    }


def circuit_priors() -> list[Prior]:
    """63 structured circuit, release, opposing proprioception, chemosensory, and D/V-balanced NMJ priors."""

    chem_blocks = [
        "chem_global", "chem_sens_to_inter", "chem_inter_to_cmd", "chem_inter_to_head",
        "chem_cmd_mutual", "chem_head_internal", "chem_head_to_cord", "chem_AVB_to_B",
        "chem_AVA_to_A", "chem_B_to_D", "chem_D_to_B", "chem_B_to_B", "chem_A_to_D", "chem_D_to_A",
        "chem_SMD_cross", "chem_RMD_cross", "chem_RIB_to_head", "chem_AVB_to_head",
    ]  # 18
    gap_blocks = [
        "gap_global", "gap_sens_inter", "gap_cmd_mutual", "gap_AVB_B",
        "gap_AVA_A", "gap_B_B", "gap_A_A", "gap_RMD_RMD", "gap_SMD_SMD",
    ]  # 9
    rel_offsets = [
        "rel_off_sensory", "rel_off_inter", "rel_off_AVB", "rel_off_AVA_RIM",
        "rel_off_head_motor", "rel_off_DB", "rel_off_VB", "rel_off_cord_A", "rel_off_DD", "rel_off_VD",
    ]  # 10
    out: list[Prior] = []
    for nm in chem_blocks:
        out.append(Prior(nm, "lognormal", 1.0, 0.9, 4))
    for nm in gap_blocks:
        out.append(Prior(nm, "lognormal", 1.0, 0.9, 4))
    for nm in rel_offsets:
        if nm in ("rel_off_sensory", "rel_off_inter"):
            out.append(Prior(nm, "normal", 18.0, 4.0, 3))
        else:
            out.append(Prior(nm, "normal", 20.0, 6.0, 3))
    out.append(Prior("release_slope_mV", "lognormal", 4.0, 0.25, 2))  # idx 37
    # Undetermined SMD<->SMD reversal (Fenyves s=0 only; 0 of 2,921 signed edges touched)
    out.append(Prior("smd_cross_rev_mV", "normal", -55.0, 15.0, 3))  # idx 38
    # Chemosensory + embodied proprioception gains and physiological stretch time constants
    out.append(Prior("chemical_gain_nS", "lognormal", 0.30, 0.9, 4))  # idx 39
    out.append(Prior("chemo_tonic_logit", "normal", -0.5, 1.2, 3))  # idx 40 -> sigmoid in (0,1)
    out.append(Prior("b_bend_gain_DB_nS", "lognormal", 0.50, 0.9, 4))  # idx 41
    out.append(Prior("b_bend_gain_VB_nS", "lognormal", 0.50, 0.9, 4))  # idx 42
    out.append(Prior("b_bend_tau_s", "lognormal", 0.06, 0.6, 3))  # idx 43
    out.append(Prior("dva_gain_nS", "lognormal", 0.05, 0.9, 4))  # idx 44
    out.append(Prior("smdd_bend_gain_nS", "lognormal", 0.80, 0.9, 4))  # idx 45 (opposing: ventral bend -> SMDD)
    out.append(Prior("smdv_bend_gain_nS", "lognormal", 0.80, 0.9, 4))  # idx 46 (opposing: dorsal bend -> SMDV)
    out.append(Prior("smd_bend_tau_s", "lognormal", 0.14, 0.5, 3))  # idx 47 (delayed neg feedback -> ~1.5-2 Hz Hopf)
    # Dorsal/ventral-balanced anatomical NMJ gains (10 classes; centers compensate Wang 2024 D/V EM ratio)
    nmj_specs = [
        ("nmj_gain_SMDD", 2.0),
        ("nmj_gain_SMDV", 0.85),
        ("nmj_gain_RMDD", 1.6),
        ("nmj_gain_RMDV", 1.0),
        ("nmj_gain_head_other", 1.0),
        ("nmj_gain_DB", 1.8),
        ("nmj_gain_VB", 0.95),
        ("nmj_gain_DD", 1.4),
        ("nmj_gain_VD", 0.95),
        ("nmj_gain_A", 0.6),
    ]  # idx 48..57
    for nm, center in nmj_specs:
        out.append(Prior(nm, "lognormal", center, 0.7, 4))
    out.append(Prior("nmj_release_offset_head_mV", "normal", 12.0, 6.0, 3))  # idx 58
    out.append(Prior("nmj_release_offset_cord_mV", "normal", 12.0, 6.0, 3))  # idx 59
    out.append(Prior("muscle_threshold_D", "normal", 0.0, 0.25, 3))  # idx 60
    out.append(Prior("muscle_threshold_V", "normal", 0.0, 0.25, 3))  # idx 61
    out.append(Prior("muscle_slope", "lognormal", 0.20, 0.4, 2))  # idx 62 -> total 63 params
    return out


def circuit_priors_bidir() -> list[Prior]:
    """67 structured circuit priors: base 63 + 4 opt-in A-class (DA/VA) anterior-stretch backward-crawling params."""

    out = list(circuit_priors())
    out.extend([
        Prior("a_bend_gain_DA_nS", "lognormal", 0.50, 0.9, 4),  # idx 63 (White 1986 anterior stretch -> DA01..09)
        Prior("a_bend_gain_VA_nS", "lognormal", 0.50, 0.9, 4),  # idx 64 (White 1986 anterior stretch -> VA01..12)
        Prior("a_bend_tau_s", "lognormal", 0.14, 0.6, 3),       # idx 65 (A-class stretch lag)
        Prior("nmj_gain_VA_scale", "lognormal", 1.0, 0.7, 4),   # idx 66 (D/V balance for VA vs DA NMJs)
    ])
    return out


def circuit_priors_chemotaxis() -> list[Prior]:
    """66 structured circuit priors: base 63 + 3 opt-in Hendricks 2012 RIA nrD/nrV axonal compartment steering params."""

    out = list(circuit_priors())
    out.extend([
        Prior("ria_steer_gain_nS", "normal", 0.0, 2.5, 4),     # idx 63 (signed RIA nrD/nrV -> SMD/RMD conductance)
        Prior("ria_tau_s", "lognormal", 0.60, 0.5, 3),         # idx 64 (slow RIA baseline adaptation time constant)
        Prior("ria_gate_slope", "lognormal", 3.0, 0.5, 3),     # idx 65 (nrD/nrV head-bend gating sharpness)
    ])
    return out


def circuit_priors_chemotaxis_awc() -> list[Prior]:
    """68 structured circuit priors: 66 RIA chemotaxis + 2 opt-in Chalasani 2007 AWC OFF-cell steering params."""

    out = list(circuit_priors_chemotaxis())
    out.extend([
        Prior("awc_phasic_gain_nS", "lognormal", 6.0, 0.9, 4),  # idx 66 (independent phasic dC_bz/dt gain on AWCL/AWCR)
        Prior("rel_off_AWC_mV", "normal", 10.0, 5.0, 3),        # idx 67 (independent AWCL/AWCR release offset vs AWA)
    ])
    return out


def circuit_priors_unified() -> list[Prior]:
    """72 structured circuit priors: 68 AWC+RIA chemotaxis + 4 A-class anterior-stretch backward-escape params."""

    out = list(circuit_priors_chemotaxis_awc())
    out.extend([
        Prior("a_bend_gain_DA_nS", "lognormal", 0.50, 0.9, 4),  # idx 68 (White 1986 anterior stretch -> DA01..09)
        Prior("a_bend_gain_VA_nS", "lognormal", 0.50, 0.9, 4),  # idx 69 (White 1986 anterior stretch -> VA01..12)
        Prior("a_bend_tau_s", "lognormal", 0.14, 0.6, 3),       # idx 70 (A-class stretch lag)
        Prior("nmj_gain_VA_scale", "lognormal", 1.0, 0.7, 4),   # idx 71 (D/V balance for VA vs DA NMJs)
    ])
    return out


class WormStaticAssets(NamedTuple):
    """Precomputed static masks and body/NMJ arrays for fast GPU-batched rollouts."""

    base_net: H31NetworkModel
    v_rest_iso: Array  # (302,)
    body_params: MuscleBodyParams
    sensory_maps: SensoryMaps
    muscle_projection: MuscleProjection
    nmj_weights: Array  # (95, 302)
    nmj_signs: Array  # (95, 302)
    dorsal_muscle_mask: Array  # (95,)
    chem_block_masks: Array  # (17, 302, 302) excluding chem_global
    gap_block_masks: Array  # (8, 302, 302) excluding gap_global
    smd_undetermined_mask: Array  # (302, 302) Fenyves s=0 edges between SMDD and SMDV
    rel_group_masks: Array  # (10, 302) in exact order of rel_offsets
    nmj_group_masks: Array  # (10, 302) in exact order of nmj_specs
    head_motor_mask: Array  # (302,)
    avb_indices: Array  # (2,) AVBL, AVBR
    rib_indices: Array  # (2,) RIBL, RIBR
    pvc_indices: Array  # (2,) PVCL, PVCR
    ava_indices: Array  # (2,) AVAL, AVAR
    cord_bd_indices: Array  # (37,) DB, VB, DD, VD
    head_osc_indices: Array  # (10,) RMDD/V/L/R + SMDD/V
    smdv_indices: Array  # (2,) SMDVL, SMDVR
    db_local_mask: Array  # (18,) 1 for DB01..07, 0 for VB01..11 inside sensory_maps.b_indices
    a_indices: Array  # (21,) DA01..09, VA01..12
    a_dorsal_sign: Array  # (21,) +1 for DA, -1 for VA
    a_receptive_weights: Array  # (21, 11) White 1986 anterior-shifted stretch fields (centers + 0.16 BL)
    da_local_mask: Array  # (21,) 1 for DA01..09, 0 for VA01..12
    va_neuron_mask: Array  # (302,) 1 for VA01..12
    ria_indices: Array  # (2,) RIAL, RIAR
    head_dorsal_indices: Array  # (4,) SMDDL, SMDDR, RMDDL, RMDDR
    head_ventral_indices: Array  # (4,) SMDVL, SMDVR, RMDVL, RMDVR
    awc_mask: Array  # (302,) 1 for AWCL/AWCR, 0 otherwise
    proprio_curv_sign: float  # +1.0 legacy; -1.0 boyle2012 (dorsal contraction -> negative joint_angles)


def build_worm_static_assets(
    base_net: H31NetworkModel,
    *,
    medium: str = "liquid",
    proprio_mode: str = "legacy",
) -> WormStaticAssets:
    model = load_builtin_model()
    ids = tuple(model.neuron_ids)
    idx_map = {n: i for i, n in enumerate(ids)}
    g = neuron_circuit_groups(ids)
    cmd = g["AVB"] | g["AVA_RIM"]
    cord = g["cord_B"] | g["cord_A"] | g["cord_D"]

    def _p(prefixes):
        return np.array([n.startswith(prefixes) for n in ids], dtype=bool)

    m_rmd = _p(("RMD",))
    m_rmdd = _p(("RMDD",))
    m_rmdv = _p(("RMDV",))
    m_smd = _p(("SMD",))
    m_smdd = _p(("SMDD",))
    m_smdv = _p(("SMDV",))
    m_rib = _p(("RIB",))
    m_db = _p(("DB",))
    m_vb = _p(("VB",))
    m_dd = _p(("DD",))
    m_vd = _p(("VD",))
    m_head_other = g["head_motor"] & ~(m_smdd | m_smdv | m_rmdd | m_rmdv)

    def _dir(post_m, pre_m):
        return (post_m[:, None] & pre_m[None, :]).astype(np.float64)

    def _sym(m1, m2):
        return ((m1[:, None] & m2[None, :]) | (m2[:, None] & m1[None, :])).astype(np.float64)

    chem_masks = np.stack([
        _dir(g["inter"], g["sensory"]),
        _dir(cmd, g["inter"]),
        _dir(g["head_motor"], g["inter"] | cmd),
        _dir(cmd, cmd),
        _dir(g["head_motor"], g["head_motor"]),
        _dir(cord, g["head_motor"] | cmd),
        _dir(g["cord_B"], g["AVB"]),
        _dir(g["cord_A"], g["AVA_RIM"]),
        _dir(g["cord_D"], g["cord_B"]),
        _dir(g["cord_B"], g["cord_D"]),
        _dir(g["cord_B"], g["cord_B"]),
        _dir(g["cord_D"], g["cord_A"]),
        _dir(g["cord_A"], g["cord_D"]),
        _sym(m_smdd, m_smdv),
        _sym(m_rmdd, m_rmdv),
        _dir(g["head_motor"], m_rib),
        _dir(g["head_motor"], g["AVB"]),
    ], axis=0)
    gap_masks = np.stack([
        _sym(g["sensory"], g["inter"]),
        _sym(cmd, cmd),
        _sym(g["AVB"], g["cord_B"]),
        _sym(g["AVA_RIM"], g["cord_A"]),
        _sym(g["cord_B"], g["cord_B"]),
        _sym(g["cord_A"], g["cord_A"]),
        _sym(m_rmd, m_rmd),
        _sym(m_smd, m_smd),
    ], axis=0)

    pol = load_edge_polarity()["sign"]
    chem_counts = np.asarray(model.connectome.chemical_counts, dtype=np.float64)
    smd_undet = (_sym(m_smdd, m_smdv) > 0.5) & (pol == 0) & (chem_counts > 0)

    rel_group_masks = np.stack([
        g["sensory"], g["inter"], g["AVB"], g["AVA_RIM"],
        g["head_motor"], m_db, m_vb, g["cord_A"], m_dd, m_vd,
    ], axis=0).astype(np.float64)
    nmj_group_masks = np.stack([
        m_smdd, m_smdv, m_rmdd, m_rmdv, m_head_other,
        m_db, m_vb, m_dd, m_vd, g["cord_A"],
    ], axis=0).astype(np.float64)

    body_params = physical_muscle_body_params(12, medium=medium)
    sensory_maps = build_sensory_maps(model)
    if proprio_mode == "boyle2012":
        # Non-overlapping Boyle, Berri & Cohen (2012) posterior-shifted DB/VB stretch receptive fields
        # (matching posteriorly-extending asynapic B-neuron processes, eliminating 80% self-latch overlap)
        b_names = tuple([f"DB{i:02d}" for i in range(1, 8)] + [f"VB{i:02d}" for i in range(1, 12)])
        b_idx_arr = np.array([idx_map[n] for n in b_names])
        nmj_b = np.asarray(model.neuromuscular_params.synapse_weights)[:, b_idx_arr]
        muscle_s = 1.0 - np.asarray(muscle_longitudinal_positions())
        centers = muscle_s @ nmj_b / nmj_b.sum(axis=0)
        rc = np.clip(centers - 0.16, 0.0, 1.0)
        joint_s = np.arange(1, 12) / 12.0
        w_post = np.exp(-0.5 * ((joint_s[None, :] - rc[:, None]) / 0.06) ** 2)
        w_post /= w_post.sum(axis=1, keepdims=True)
        sensory_maps = sensory_maps._replace(b_receptive_weights=jnp.asarray(w_post, dtype=jnp.float64))
        curv_sign = -1.0  # dorsal=1, ventral=0 bends joint_angles negative in muscle_body_step
    elif proprio_mode == "legacy":
        curv_sign = 1.0
    else:
        raise ValueError(f"Unknown proprio_mode: {proprio_mode!r}")

    proj = build_muscle_projection(11, head_at_end=True)
    nmj = model.neuromuscular_params
    dorsal_muscle_mask = np.array([nm.startswith("dBWM") for nm in BODY_WALL_MUSCLE_NAMES], dtype=np.float64)

    avb_idx = np.array([idx_map["AVBL"], idx_map["AVBR"]], dtype=np.int32)
    rib_idx = np.array([idx_map["RIBL"], idx_map["RIBR"]], dtype=np.int32)
    pvc_idx = np.array([idx_map["PVCL"], idx_map["PVCR"]], dtype=np.int32)
    ava_idx = np.array([idx_map["AVAL"], idx_map["AVAR"]], dtype=np.int32)
    cord_bd_idx = np.array([i for i, n in enumerate(ids) if n.startswith(("DB", "VB", "DD", "VD"))], dtype=np.int32)
    head_osc_idx = np.array([i for i, n in enumerate(ids) if n.startswith(("RMD", "SMD"))], dtype=np.int32)
    smdv_idx = np.array([idx_map["SMDVL"], idx_map["SMDVR"]], dtype=np.int32)
    db_local = np.array([1.0] * 7 + [0.0] * 11, dtype=np.float64)

    # White 1986 / Boyle 2012 anterior-shifted DA01..09 & VA01..12 receptive fields (mirror image of DB/VB)
    a_names = tuple([f"DA{i:02d}" for i in range(1, 10)] + [f"VA{i:02d}" for i in range(1, 13)])
    a_idx_arr = np.array([idx_map[n] for n in a_names], dtype=np.int32)
    nmj_a = np.asarray(nmj.synapse_weights)[:, a_idx_arr]
    muscle_s_all = 1.0 - np.asarray(muscle_longitudinal_positions())
    a_centers = muscle_s_all @ nmj_a / np.maximum(nmj_a.sum(axis=0), 1e-9)
    a_rc = np.clip(a_centers + 0.16, 0.0, 1.0)
    joint_s_all = np.arange(1, 12) / 12.0
    w_ant = np.exp(-0.5 * ((joint_s_all[None, :] - a_rc[:, None]) / 0.06) ** 2)
    w_ant /= w_ant.sum(axis=1, keepdims=True)
    a_dorsal = np.array([1.0] * 9 + [-1.0] * 12, dtype=np.float64)
    da_local = np.array([1.0] * 9 + [0.0] * 12, dtype=np.float64)
    va_mask = np.array([n.startswith("VA") for n in ids], dtype=np.float64)
    ria_idx = np.array([idx_map["RIAL"], idx_map["RIAR"]], dtype=np.int32)
    head_d_idx = np.array([idx_map[n] for n in ("SMDDL", "SMDDR", "RMDDL", "RMDDR")], dtype=np.int32)
    head_v_idx = np.array([idx_map[n] for n in ("SMDVL", "SMDVR", "RMDVL", "RMDVR")], dtype=np.int32)
    awc_mask = np.array([1.0 if n in ("AWCL", "AWCR") else 0.0 for n in ids], dtype=np.float64)

    return WormStaticAssets(
        base_net=base_net,
        v_rest_iso=base_net.initial_voltage_mV,
        body_params=body_params,
        sensory_maps=sensory_maps,
        muscle_projection=proj,
        nmj_weights=jnp.asarray(nmj.synapse_weights, dtype=jnp.float64),
        nmj_signs=jnp.asarray(nmj.synapse_signs, dtype=jnp.float64),
        dorsal_muscle_mask=jnp.asarray(dorsal_muscle_mask, dtype=jnp.float64),
        chem_block_masks=jnp.asarray(chem_masks, dtype=jnp.float64),
        gap_block_masks=jnp.asarray(gap_masks, dtype=jnp.float64),
        smd_undetermined_mask=jnp.asarray(smd_undet.astype(np.float64), dtype=jnp.float64),
        rel_group_masks=jnp.asarray(rel_group_masks, dtype=jnp.float64),
        nmj_group_masks=jnp.asarray(nmj_group_masks, dtype=jnp.float64),
        head_motor_mask=jnp.asarray(g["head_motor"].astype(np.float64), dtype=jnp.float64),
        avb_indices=jnp.asarray(avb_idx, dtype=jnp.int32),
        rib_indices=jnp.asarray(rib_idx, dtype=jnp.int32),
        pvc_indices=jnp.asarray(pvc_idx, dtype=jnp.int32),
        ava_indices=jnp.asarray(ava_idx, dtype=jnp.int32),
        cord_bd_indices=jnp.asarray(cord_bd_idx, dtype=jnp.int32),
        head_osc_indices=jnp.asarray(head_osc_idx, dtype=jnp.int32),
        smdv_indices=jnp.asarray(smdv_idx, dtype=jnp.int32),
        db_local_mask=jnp.asarray(db_local, dtype=jnp.float64),
        a_indices=jnp.asarray(a_idx_arr, dtype=jnp.int32),
        a_dorsal_sign=jnp.asarray(a_dorsal, dtype=jnp.float64),
        a_receptive_weights=jnp.asarray(w_ant, dtype=jnp.float64),
        da_local_mask=jnp.asarray(da_local, dtype=jnp.float64),
        va_neuron_mask=jnp.asarray(va_mask, dtype=jnp.float64),
        ria_indices=jnp.asarray(ria_idx, dtype=jnp.int32),
        head_dorsal_indices=jnp.asarray(head_d_idx, dtype=jnp.int32),
        head_ventral_indices=jnp.asarray(head_v_idx, dtype=jnp.int32),
        awc_mask=jnp.asarray(awc_mask, dtype=jnp.float64),
        proprio_curv_sign=curv_sign,
    )


def decode_circuit_z(z: Array, priors: list[Prior]) -> Array:
    """Decode prior-z vector [63] into physical values [63] (pure JAX, vmap-friendly)."""

    centers = jnp.asarray([p.center for p in priors], dtype=jnp.float64)
    sds = jnp.asarray([p.sd for p in priors], dtype=jnp.float64)
    is_norm = jnp.asarray([p.kind == "normal" for p in priors])
    return jnp.where(is_norm, centers + z * sds, centers * jnp.exp(z * sds))


class H31WormState(NamedTuple):
    brain: H31NetworkState
    body: MuscleBodyState
    sensory: EmbodiedSensoryState
    b_curv_filt: Array  # (11,) lag-filtered curvature for DB/VB stretch
    smd_head_filt: Array  # scalar lag-filtered head curvature for SMDD/SMDV negative feedback


def apply_circuit_params(
    vals: Array,
    assets: WormStaticAssets,
    *,
    decouple_avb_gap: bool = False,
    enable_awc_steering: bool = False,
):
    """Apply decoded circuit params onto the frozen H3.1 single-cell base network."""

    # 0..17 chem (18), 18..26 gap (9), 27..36 rel_off (10), 37 rel_slope, 38 smd_cross_rev_mV,
    # 39..47 sensory/proprio (9), 48..57 nmj_gains (10), 58..59 nmj_off (2), 60..62 muscle (3)
    log_chem = jnp.log(vals[0]) + jnp.einsum("k,kij->ij", jnp.log(vals[1:18]), assets.chem_block_masks)
    log_gap = jnp.log(vals[18]) + jnp.einsum("k,kij->ij", jnp.log(vals[19:27]), assets.gap_block_masks)
    if decouple_avb_gap:
        # Decouple AVB<->DB/VB gap junctions (block idx 2 -> vals[21]) from gap_global (vals[18]) so low
        # gap_global can isolate AVA<->A & unmasked cord gaps without algebraically capping AVB forward drive.
        log_gap = jnp.where(assets.gap_block_masks[2] > 0.5, jnp.log(vals[21]), log_gap)
    chem_g = assets.base_net.chemical_g_nS * jnp.exp(jnp.clip(log_chem, -4.0, 4.0))
    gap_g = assets.base_net.gap_g_nS * jnp.exp(jnp.clip(log_gap, -4.0, 4.0))
    gap_g = 0.5 * (gap_g + gap_g.T)

    # Only undetermined (s=0) SMD<->SMD edges take smd_cross_rev_mV; all 2,921 Fenyves signed edges untouched
    smd_rev = jnp.clip(vals[38], -75.0, 0.0)
    syn_rev = jnp.where(assets.smd_undetermined_mask > 0.5, smd_rev, assets.base_net.synapse_reversal_mV)

    rel_off = vals[27:37] @ assets.rel_group_masks
    if enable_awc_steering and vals.shape[0] >= 68:
        # Independent AWCL/AWCR OFF-cell release threshold offset (decoupled from AWA's high ON-cell offset)
        rel_off = jnp.where(assets.awc_mask > 0.5, vals[67], rel_off)
    rel_thr = assets.v_rest_iso + rel_off
    rel_slope = jnp.full((302,), vals[37], dtype=jnp.float64)

    net = assets.base_net._replace(
        chemical_g_nS=chem_g,
        gap_g_nS=gap_g,
        synapse_reversal_mV=syn_rev,
        release_threshold_mV=rel_thr,
        release_slope_mV=rel_slope,
    )
    sensory_params = vals[39:48]  # chem_g, tonic_logit, b_DB, b_VB, b_tau, dva, smdd, smdv, smd_tau
    nmj_log = jnp.einsum("k,ki->i", jnp.log(vals[48:58]), assets.nmj_group_masks)
    if vals.shape[0] == 67:
        nmj_log = nmj_log + jnp.log(vals[66]) * assets.va_neuron_mask
    elif vals.shape[0] >= 72:
        nmj_log = nmj_log + jnp.log(vals[71]) * assets.va_neuron_mask
    nmj_per_neuron = jnp.exp(jnp.clip(nmj_log, -3.5, 3.5))
    nmj_off = jnp.where(assets.head_motor_mask > 0.5, vals[58], vals[59])
    nmj_thr = assets.v_rest_iso + nmj_off
    muscle_params = vals[60:63]  # thr_D, thr_V, slope
    return net, sensory_params, nmj_per_neuron, nmj_thr, rel_slope, muscle_params


def rollout_h31_worm(
    vals: Array,
    assets: WormStaticAssets,
    world: ChemicalBathSchedule,
    *,
    dt_s: float = 0.004,
    n_steps: int = 3500,
    brain_substeps: int = 20,
    config: H31NetworkConfig = H31NetworkConfig(),
    injected_current_pA: Array | None = None,
    injected_schedule_pA: Array | None = None,  # optional (n_steps, 302) or (n_chunks, 302) time-varying DC command
    hold_voltage: bool = False,
    zero_chemical: bool = False,
    zero_proprio: bool = False,
    zero_smd_proprio: bool = False,
    zero_b_proprio: bool = False,
    enable_a_proprio: bool = False,
    zero_a_proprio: bool = False,
    enable_ria_compartments: bool = False,
    zero_ria_compartments: bool = False,
    decouple_avb_gap: bool = False,
    enable_awc_steering: bool = False,
    stride: int = 5,
    return_diagnostics: bool = False,
    chemo_tonic_min: float = 0.0,
):
    """Simulate the closed-loop H3.1 worm and return strided body (and optional cord/head/muscle) history."""

    net, sp, nmj_gain, nmj_thr, rel_slope, m_params = apply_circuit_params(
        vals, assets, decouple_avb_gap=decouple_avb_gap, enable_awc_steering=enable_awc_steering
    )
    chem_g_nS = jnp.where(zero_chemical, 0.0, sp[0])
    awc_phasic_g_nS = (
        jnp.where(zero_chemical, 0.0, vals[66])
        if (enable_awc_steering and vals.shape[0] >= 68)
        else jnp.asarray(0.0, dtype=jnp.float64)
    )
    chemo_tonic = chemo_tonic_min + (1.0 - chemo_tonic_min) * jax.nn.sigmoid(sp[1])  # sustained plateau fraction in [min, 1)
    b_db_g = jnp.where(zero_proprio | zero_b_proprio, 0.0, sp[2])
    b_vb_g = jnp.where(zero_proprio | zero_b_proprio, 0.0, sp[3])
    b_tau_s = jnp.clip(sp[4], 0.005, 0.5)
    dva_g_nS = jnp.where(zero_proprio, 0.0, sp[5])
    smdd_g_nS = jnp.where(zero_proprio | zero_smd_proprio, 0.0, sp[6])
    smdv_g_nS = jnp.where(zero_proprio | zero_smd_proprio, 0.0, sp[7])
    smd_tau_s = jnp.clip(sp[8], 0.01, 0.6)
    if enable_a_proprio:
        a_off = 68 if vals.shape[0] >= 72 else 63
        a_da_g = jnp.where(zero_proprio | zero_a_proprio, 0.0, vals[a_off])
        a_va_g = jnp.where(zero_proprio | zero_a_proprio, 0.0, vals[a_off + 1])
        a_tau_s = jnp.clip(vals[a_off + 2], 0.005, 0.5)
        a_alpha = -jnp.expm1(-dt_s / a_tau_s)
        a_gains_21 = jnp.where(assets.da_local_mask > 0.5, a_da_g, a_va_g)
    else:
        a_alpha = 1.0
        a_gains_21 = jnp.zeros((21,), dtype=jnp.float64)

    if enable_ria_compartments:
        ria_gain = jnp.where(zero_ria_compartments, 0.0, vals[63])
        ria_tau_s = jnp.clip(vals[64], 0.05, 4.0)
        ria_alpha = -jnp.expm1(-dt_s / ria_tau_s)
        ria_slope = jnp.clip(vals[65], 0.2, 20.0)
    else:
        ria_gain = 0.0
        ria_alpha = 1.0
        ria_slope = 3.0

    # Zero out b_bend/smdd inside EmbodiedSensoryConfig so we apply our lag-filtered opposing SMDD/SMDV + D/V DB/VB cleanly
    s_cfg = EmbodiedSensoryConfig(
        chemical_gain_nS=1.0,
        b_bend_gain_nS=0.0,
        dva_gain_nS=1.0,
        smdd_gain_nS=0.0,
    )

    brain0 = initial_h31_network_state(net, config)
    body0 = initialize_muscle_body(12)
    j_idx = jnp.arange(11, dtype=jnp.float64)
    body0 = body0._replace(joint_angles=0.05 * jnp.sin(2.0 * math.pi * j_idx / 11.0))
    sens0 = initial_embodied_sensory_state(body0, assets.body_params, world, s_cfg)
    curv0 = assets.proprio_curv_sign * body0.joint_angles / assets.body_params.mechanics.segment_length
    head0 = assets.sensory_maps.head_weights @ curv0 / s_cfg.curvature_reference_per_m
    state0 = H31WormState(brain0, body0, sens0, curv0, head0)
    ria_slow0 = jnp.mean(brain0.voltage_mV[assets.ria_indices])

    eff_nmj_w = assets.nmj_weights * nmj_gain[None, :]
    nmj_denom = jnp.maximum(eff_nmj_w.sum(axis=1), 1.0)
    signed_nmj = eff_nmj_w * assets.nmj_signs
    m_thr_vec = jnp.where(assets.dorsal_muscle_mask > 0.5, m_params[0], m_params[1])
    # Smooth >= 0.10 floor avoids stiff razor-sharp muscle switching (prevents batch/single repro_diff drift)
    m_slope = jnp.maximum(m_params[2], 0.10)

    b_alpha = -jnp.expm1(-dt_s / b_tau_s)
    smd_alpha = -jnp.expm1(-dt_s / smd_tau_s)
    b_gains_18 = jnp.where(assets.db_local_mask > 0.5, b_db_g, b_vb_g)

    # Compute initial baseline receptor occupancy so tonic chemosensory drive is 0 at baseline background bath
    occ0 = sens0.receptor

    def _one_step(carry, i_ext_step):
        st, a_curv_f, ria_slow = carry
        sens1, mem, obs = transduce_sensory_signals(
            st.sensory,
            st.body,
            assets.body_params,
            world,
            assets.sensory_maps,
            dt_s,
            s_cfg,
            gain_multipliers=jnp.array([chem_g_nS * (1.0 - chemo_tonic), 0.0, dva_g_nS], dtype=jnp.float64),
        )
        # Sustained tonic chemosensory component relative to initial background occupancy (Liu 2018 AWA plateau)
        tonic_resp = sens1.receptor - occ0
        signed_tonic = jnp.array([
            tonic_resp[0], tonic_resp[0],
            -tonic_resp[1], -tonic_resp[1],
            tonic_resp[2], -tonic_resp[2],
        ])
        tonic_exc = chem_g_nS * chemo_tonic * jnp.maximum(signed_tonic, 0.0)
        if enable_awc_steering:
            # Pure Chalasani 2007 phasic bidirectional AWC OFF-cell steering (no hyperpolarizing tonic clamp):
            # dC_bz/dt < 0 depolarizes AWCL/R (E=0 mV); dC_bz/dt > 0 hyperpolarizes AWCL/R (E=-80 mV); 0 at NO-ODOR.
            tonic_exc = tonic_exc.at[2:4].set(0.0)
            tonic_inh_awc = jnp.asarray(0.0, dtype=jnp.float64)
            awc_exc = awc_phasic_g_nS * jnp.maximum(-obs.chemical_response[1], 0.0)
            awc_inh = awc_phasic_g_nS * jnp.maximum(obs.chemical_response[1], 0.0)
            mem_g = mem.conductance_nS.at[assets.sensory_maps.chemical_indices].add(tonic_exc)
            mem_g = mem_g.at[assets.sensory_maps.chemical_indices[2:4]].add(awc_exc + awc_inh)
            mem_wr = mem.weighted_reversal_pA.at[assets.sensory_maps.chemical_indices[2:4]].add(
                s_cfg.inhibitory_reversal_mV * awc_inh
            )
        else:
            tonic_inh_awc = chem_g_nS * chemo_tonic * jnp.maximum(tonic_resp[1], 0.0)
            mem_g = mem.conductance_nS.at[assets.sensory_maps.chemical_indices].add(tonic_exc)
            mem_g = mem_g.at[assets.sensory_maps.chemical_indices[2:4]].add(tonic_inh_awc)
            mem_wr = mem.weighted_reversal_pA.at[assets.sensory_maps.chemical_indices[2:4]].add(
                s_cfg.inhibitory_reversal_mV * tonic_inh_awc
            )

        # Lag-filtered DB/VB proprioception (separate DB & VB gains; proprio_curv_sign=-1.0 in boyle2012 mode)
        actual_curv = assets.proprio_curv_sign * st.body.joint_angles / assets.body_params.mechanics.segment_length
        b_curv1 = st.b_curv_filt + b_alpha * (actual_curv - st.b_curv_filt)
        local_bend = (assets.sensory_maps.b_receptive_weights @ b_curv1) / s_cfg.curvature_reference_per_m
        b_act = jnp.maximum(jnp.tanh(assets.sensory_maps.b_dorsal_sign * local_bend), 0.0)
        mem_g = mem_g.at[assets.sensory_maps.b_indices].add(b_gains_18 * b_act)

        if enable_a_proprio:
            a_curv1 = a_curv_f + a_alpha * (actual_curv - a_curv_f)
            a_local_bend = (assets.a_receptive_weights @ a_curv1) / s_cfg.curvature_reference_per_m
            a_act = jnp.maximum(jnp.tanh(assets.a_dorsal_sign * a_local_bend), 0.0)
            mem_g = mem_g.at[assets.a_indices].add(a_gains_21 * a_act)
        else:
            a_curv1 = a_curv_f

        # Lag-filtered Yeon 2018 opposing head stretch reception: ventral bend -> SMDD, dorsal bend -> SMDV
        raw_head = (assets.sensory_maps.head_weights @ actual_curv) / s_cfg.curvature_reference_per_m
        smd_head1 = st.smd_head_filt + smd_alpha * (raw_head - st.smd_head_filt)
        smdd_g = smdd_g_nS * jnp.maximum(jnp.tanh(-smd_head1), 0.0)
        smdv_g = smdv_g_nS * jnp.maximum(jnp.tanh(smd_head1), 0.0)
        mem_g = mem_g.at[assets.sensory_maps.smdd_indices].add(smdd_g)
        mem_g = mem_g.at[assets.smdv_indices].add(smdv_g)

        if enable_ria_compartments:
            # Hendricks et al. (2012, Nature) RIA dorsal (nrD) & ventral (nrV) axonal compartment integration:
            # strictly causal from 302-neuron somatic V_RIA(t) x local head bend -> SMDD/RMDD vs SMDV/RMDV.
            ria_v = jnp.mean(st.brain.voltage_mV[assets.ria_indices])
            ria_slow1 = ria_slow + ria_alpha * (ria_v - ria_slow)
            ria_sig = ria_gain * jnp.tanh((ria_v - ria_slow1) / 2.0)
            nr_d = jax.nn.sigmoid(ria_slope * smd_head1)
            nr_v = jax.nn.sigmoid(-ria_slope * smd_head1)
            exc_s = jnp.maximum(ria_sig, 0.0)
            inh_s = jnp.maximum(-ria_sig, 0.0)
            g_d_exc, g_v_exc = exc_s * nr_d, exc_s * nr_v
            g_d_inh, g_v_inh = inh_s * nr_d, inh_s * nr_v
            mem_g = mem_g.at[assets.head_dorsal_indices].add(g_d_exc + g_d_inh)
            mem_g = mem_g.at[assets.head_ventral_indices].add(g_v_exc + g_v_inh)
            mem_wr = mem_wr.at[assets.head_dorsal_indices].add(s_cfg.inhibitory_reversal_mV * g_d_inh)
            mem_wr = mem_wr.at[assets.head_ventral_indices].add(s_cfg.inhibitory_reversal_mV * g_v_inh)
        else:
            ria_slow1 = ria_slow

        mem = mem._replace(conductance_nS=mem_g, weighted_reversal_pA=mem_wr)

        brain1 = (
            st.brain
            if hold_voltage
            else advance_h31_network(
                st.brain,
                net,
                dt_s,
                brain_substeps,
                config,
                injected_current_pA=i_ext_step,
                membrane_input=mem,
            )
        )
        rel = jax.nn.sigmoid((brain1.voltage_mV - nmj_thr) / rel_slope)
        drive = (signed_nmj @ rel) / nmj_denom
        muscles = jnp.clip(jax.nn.sigmoid((drive - m_thr_vec) / m_slope), 1e-5, 1.0 - 1e-5)
        dorsal, ventral = project_muscles_to_joints(muscles, assets.muscle_projection)
        body1 = muscle_body_step(st.body, assets.body_params, dorsal, ventral, dt_s)
        dv_cmd = dorsal - ventral
        return (H31WormState(brain1, body1, sens1, b_curv1, smd_head1), a_curv1, ria_slow1), dv_cmd

    n_chunks = n_steps // stride
    if injected_schedule_pA is not None:
        chunk_currents = injected_schedule_pA
    elif injected_current_pA is not None:
        chunk_currents = jnp.broadcast_to(injected_current_pA[None, :], (n_chunks, 302))
    else:
        chunk_currents = jnp.zeros((n_chunks, 302), dtype=jnp.float64)

    def _chunk(carry, i_ext_chunk):
        carry_end, dv_seq = jax.lax.scan(lambda s, _: _one_step(s, i_ext_chunk), carry, None, length=stride)
        st_end = carry_end[0]
        return carry_end, (
            st_end.body.joint_angles,
            st_end.body.position,
            st_end.body.heading,
            st_end.brain.voltage_mV[assets.cord_bd_indices],
            st_end.brain.voltage_mV[assets.head_osc_indices],
            dv_seq[-1],
        )

    _, (angles, pos, head, cord_v, head_v, dv_cmd) = jax.lax.scan(
        _chunk, (state0, curv0, ria_slow0), chunk_currents, length=n_chunks
    )
    if return_diagnostics:
        return angles, pos, head, cord_v, head_v, dv_cmd
    return angles, pos, head
