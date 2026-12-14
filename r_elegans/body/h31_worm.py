"""Closed-loop embodied worm coupling the H3.1 302-neuron brain to the 95-muscle SI liquid body.

All single-cell H3.1 electrophysiology (conductances, capacitances, reversals, shared channel kinetics,
SLO2_FREE gating), Fenyves 2020 synaptic polarity (2,921 signed chemical edges), anatomical masks,
anatomical NMJ signs (Wang 2024; undetermined kept 0), and SI Lighthill liquid body mechanics remain
frozen. Only the 42 structured circuit/synaptic/release/proprioception/NMJ parameters float.
Zero artificial bias_pA and zero external motor pacing are used.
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
from r_elegans.body.neuromuscular import MuscleProjection, build_muscle_projection, project_muscles_to_joints
from r_elegans.brain.conductance_network_h31 import (
    H31NetworkConfig,
    H31NetworkModel,
    H31NetworkState,
    advance_h31_network,
    initial_h31_network_state,
)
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
    """42 structured circuit, release-offset, sensory/proprioceptive, and NMJ priors (bounds +/-3 sd)."""

    chem_blocks = [
        "chem_global", "chem_sens_to_inter", "chem_inter_to_cmd", "chem_inter_to_head",
        "chem_cmd_mutual", "chem_head_internal", "chem_head_to_cord", "chem_AVB_to_B",
        "chem_AVA_to_A", "chem_B_to_D", "chem_D_to_B", "chem_B_to_B", "chem_A_to_D", "chem_D_to_A",
    ]
    gap_blocks = [
        "gap_global", "gap_sens_inter", "gap_cmd_mutual", "gap_AVB_B",
        "gap_AVA_A", "gap_B_B", "gap_A_A", "gap_RMD_RMD",
    ]
    rel_offsets = [
        "rel_off_sensory", "rel_off_inter", "rel_off_AVB", "rel_off_AVA_RIM",
        "rel_off_head_motor", "rel_off_cord_B", "rel_off_cord_A", "rel_off_cord_D",
    ]
    out: list[Prior] = []
    for nm in chem_blocks:
        out.append(Prior(nm, "lognormal", 1.0, 0.9, 4))
    for nm in gap_blocks:
        out.append(Prior(nm, "lognormal", 1.0, 0.9, 4))
    for nm in rel_offsets:
        out.append(Prior(nm, "normal", 20.0, 6.0, 3))
    out.append(Prior("release_slope_mV", "lognormal", 4.0, 0.25, 2))
    # Physical membrane conductance gains for 1x-scale neurons (2-5 GOhm Rin)
    out.append(Prior("chemical_gain_nS", "lognormal", 0.25, 0.9, 4))
    out.append(Prior("b_bend_gain_nS", "lognormal", 0.35, 0.9, 4))
    out.append(Prior("dva_gain_nS", "lognormal", 0.05, 0.9, 4))
    out.append(Prior("smdd_gain_nS", "lognormal", 0.20, 0.9, 4))
    # Anatomical NMJ & muscle transfer
    for nm in ("nmj_gain_head", "nmj_gain_B", "nmj_gain_A", "nmj_gain_D"):
        out.append(Prior(nm, "lognormal", 1.0, 0.7, 4))
    out.append(Prior("nmj_release_offset_mV", "normal", 12.0, 6.0, 3))
    out.append(Prior("muscle_threshold", "normal", 0.0, 0.25, 3))
    out.append(Prior("muscle_slope", "lognormal", 0.25, 0.4, 2))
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
    chem_block_masks: Array  # (13, 302, 302) excluding chem_global
    gap_block_masks: Array  # (7, 302, 302) excluding gap_global
    group_masks: Array  # (8, 302) in exact order of rel_offsets
    nmj_group_masks: Array  # (4, 302) head, B, A, D
    avb_indices: Array  # (2,) AVBL, AVBR
    cord_bd_indices: Array  # (37,) DB, VB, DD, VD forward locomotor cord indices


def build_worm_static_assets(base_net: H31NetworkModel) -> WormStaticAssets:
    model = load_builtin_model()
    ids = tuple(model.neuron_ids)
    g = neuron_circuit_groups(ids)
    cmd = g["AVB"] | g["AVA_RIM"]
    cord = g["cord_B"] | g["cord_A"] | g["cord_D"]
    rmd = np.array([n.startswith("RMD") for n in ids], dtype=bool)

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
    ], axis=0)
    gap_masks = np.stack([
        _sym(g["sensory"], g["inter"]),
        _sym(cmd, cmd),
        _sym(g["AVB"], g["cord_B"]),
        _sym(g["AVA_RIM"], g["cord_A"]),
        _sym(g["cord_B"], g["cord_B"]),
        _sym(g["cord_A"], g["cord_A"]),
        _sym(rmd, rmd),
    ], axis=0)
    group_masks = np.stack([
        g["sensory"], g["inter"], g["AVB"], g["AVA_RIM"],
        g["head_motor"], g["cord_B"], g["cord_A"], g["cord_D"],
    ], axis=0).astype(np.float64)
    nmj_group_masks = np.stack([g["head_motor"], g["cord_B"], g["cord_A"], g["cord_D"]], axis=0).astype(np.float64)

    body_params = physical_muscle_body_params(12, medium="liquid")
    sensory_maps = build_sensory_maps(model)
    proj = build_muscle_projection(11, head_at_end=True)
    nmj = model.neuromuscular_params
    avb_idx = np.array([ids.index("AVBL"), ids.index("AVBR")], dtype=np.int32)
    cord_bd_idx = np.array(
        [i for i, n in enumerate(ids) if n.startswith(("DB", "VB", "DD", "VD"))],
        dtype=np.int32,
    )
    return WormStaticAssets(
        base_net=base_net,
        v_rest_iso=base_net.initial_voltage_mV,
        body_params=body_params,
        sensory_maps=sensory_maps,
        muscle_projection=proj,
        nmj_weights=jnp.asarray(nmj.synapse_weights, dtype=jnp.float64),
        nmj_signs=jnp.asarray(nmj.synapse_signs, dtype=jnp.float64),
        chem_block_masks=jnp.asarray(chem_masks, dtype=jnp.float64),
        gap_block_masks=jnp.asarray(gap_masks, dtype=jnp.float64),
        group_masks=jnp.asarray(group_masks, dtype=jnp.float64),
        nmj_group_masks=jnp.asarray(nmj_group_masks, dtype=jnp.float64),
        avb_indices=jnp.asarray(avb_idx, dtype=jnp.int32),
        cord_bd_indices=jnp.asarray(cord_bd_idx, dtype=jnp.int32),
    )


def decode_circuit_z(z: Array, priors: list[Prior]) -> Array:
    """Decode prior-z vector [42] into physical values [42] (pure JAX, vmap-friendly)."""

    centers = jnp.asarray([p.center for p in priors], dtype=jnp.float64)
    sds = jnp.asarray([p.sd for p in priors], dtype=jnp.float64)
    is_norm = jnp.asarray([p.kind == "normal" for p in priors])
    return jnp.where(is_norm, centers + z * sds, centers * jnp.exp(z * sds))


class H31WormState(NamedTuple):
    brain: H31NetworkState
    body: MuscleBodyState
    sensory: EmbodiedSensoryState


def apply_circuit_params(vals: Array, assets: WormStaticAssets) -> tuple[H31NetworkModel, Array, Array, Array, Array, Array]:
    """Apply decoded 42 circuit params onto the frozen H3.1 single-cell base network."""

    # Indices: 0..13 chem (14), 14..21 gap (8), 22..29 rel_off (8), 30 slope, 31..34 sensory gains (4), 35..38 nmj gains (4), 39 nmj_off, 40 m_thr, 41 m_slope
    log_chem = jnp.log(vals[0]) + jnp.einsum("k,kij->ij", jnp.log(vals[1:14]), assets.chem_block_masks)
    log_gap = jnp.log(vals[14]) + jnp.einsum("k,kij->ij", jnp.log(vals[15:22]), assets.gap_block_masks)
    chem_g = assets.base_net.chemical_g_nS * jnp.exp(jnp.clip(log_chem, -4.0, 4.0))
    gap_g = assets.base_net.gap_g_nS * jnp.exp(jnp.clip(log_gap, -4.0, 4.0))
    gap_g = 0.5 * (gap_g + gap_g.T)

    rel_off = vals[22:30] @ assets.group_masks
    rel_thr = assets.v_rest_iso + rel_off
    rel_slope = jnp.full((302,), vals[30], dtype=jnp.float64)

    net = assets.base_net._replace(
        chemical_g_nS=chem_g,
        gap_g_nS=gap_g,
        release_threshold_mV=rel_thr,
        release_slope_mV=rel_slope,
    )
    sensory_gains = vals[31:35]  # (chem, b_bend, dva, smdd) in nS
    nmj_per_neuron = jnp.ones((302,), dtype=jnp.float64)
    nmj_log = jnp.einsum("k,ki->i", jnp.log(vals[35:39]), assets.nmj_group_masks)
    nmj_per_neuron = nmj_per_neuron * jnp.exp(jnp.clip(nmj_log, -3.0, 3.0))
    nmj_thr = assets.v_rest_iso + vals[39]
    muscle_params = vals[40:42]  # (threshold, slope)
    return net, sensory_gains, nmj_per_neuron, nmj_thr, rel_slope, muscle_params


def rollout_h31_worm(
    vals: Array,
    assets: WormStaticAssets,
    world: ChemicalBathSchedule,
    *,
    dt_s: float = 0.004,
    n_steps: int = 5000,
    brain_substeps: int = 20,
    config: H31NetworkConfig = H31NetworkConfig(),
    injected_current_pA: Array | None = None,
    hold_voltage: bool = False,
    zero_chemical: bool = False,
    zero_proprio: bool = False,
    stride: int = 5,
    return_diagnostics: bool = False,
):
    """Simulate the closed-loop H3.1 worm and return strided body (and optional cord/muscle) history."""

    net, s_gains, nmj_gain, nmj_thr, rel_slope, m_params = apply_circuit_params(vals, assets)
    chem_g_nS = jnp.where(zero_chemical, 0.0, s_gains[0])
    bend_g_nS = jnp.where(zero_proprio, 0.0, s_gains[1])
    dva_g_nS = jnp.where(zero_proprio, 0.0, s_gains[2])
    smdd_g_nS = jnp.where(zero_proprio, 0.0, s_gains[3])
    # Use unit base gains in EmbodiedSensoryConfig and pass physical nS gains via gain_multipliers
    s_cfg = EmbodiedSensoryConfig(
        chemical_gain_nS=1.0,
        b_bend_gain_nS=1.0,
        dva_gain_nS=1.0,
        smdd_gain_nS=0.0,  # handled via b_bend/dva; smdd added directly below when active
    )

    brain0 = initial_h31_network_state(net, config)
    body0 = initialize_muscle_body(12)
    # Small physical initial posture perturbation (0.05 rad sine) breaks exact dorsal/ventral symmetry without external pacing
    j_idx = jnp.arange(11, dtype=jnp.float64)
    body0 = body0._replace(joint_angles=0.05 * jnp.sin(2.0 * math.pi * j_idx / 11.0))
    sens0 = initial_embodied_sensory_state(body0, assets.body_params, world, s_cfg)
    state0 = H31WormState(brain0, body0, sens0)

    eff_nmj_w = assets.nmj_weights * nmj_gain[None, :]
    nmj_denom = jnp.maximum(eff_nmj_w.sum(axis=1), 1.0)
    signed_nmj = eff_nmj_w * assets.nmj_signs
    m_thr, m_slope = m_params[0], m_params[1]

    def _one_step(st: H31WormState, _):
        sens1, mem, obs = transduce_sensory_signals(
            st.sensory,
            st.body,
            assets.body_params,
            world,
            assets.sensory_maps,
            dt_s,
            s_cfg,
            gain_multipliers=jnp.array([chem_g_nS, bend_g_nS, dva_g_nS], dtype=jnp.float64),
        )
        # Add SMDD head proprioception with fitted smdd_g_nS (excitatory reversal 0 mV)
        head_bend = assets.sensory_maps.head_weights @ sens1.curvature_per_m / s_cfg.curvature_reference_per_m
        smdd_g = smdd_g_nS * jnp.maximum(jnp.tanh(head_bend), 0.0)
        mem_g = mem.conductance_nS.at[assets.sensory_maps.smdd_indices].add(smdd_g)
        mem = mem._replace(conductance_nS=mem_g)

        brain1 = (
            st.brain
            if hold_voltage
            else advance_h31_network(
                st.brain,
                net,
                dt_s,
                brain_substeps,
                config,
                injected_current_pA=injected_current_pA,
                membrane_input=mem,
            )
        )
        rel = jax.nn.sigmoid((brain1.voltage_mV - nmj_thr) / rel_slope)
        drive = (signed_nmj @ rel) / nmj_denom
        muscles = jnp.clip(jax.nn.sigmoid((drive - m_thr) / m_slope), 1e-5, 1.0 - 1e-5)
        dorsal, ventral = project_muscles_to_joints(muscles, assets.muscle_projection)
        body1 = muscle_body_step(st.body, assets.body_params, dorsal, ventral, dt_s)
        dv_cmd = dorsal - ventral
        return H31WormState(brain1, body1, sens1), dv_cmd

    # Run in chunks of `stride` so output history stays compact (e.g. 50 Hz samples for dt=0.004, stride=5)
    n_chunks = n_steps // stride

    def _chunk(st: H31WormState, _):
        st_end, dv_seq = jax.lax.scan(_one_step, st, None, length=stride)
        return st_end, (
            st_end.body.joint_angles,
            st_end.body.position,
            st_end.body.heading,
            st_end.brain.voltage_mV[assets.cord_bd_indices],
            dv_seq[-1],
        )

    _, (angles, pos, head, cord_v, dv_cmd) = jax.lax.scan(_chunk, state0, None, length=n_chunks)
    if return_diagnostics:
        return angles, pos, head, cord_v, dv_cmd
    return angles, pos, head
