"""H3.1 CeNGEN-mapped 302-neuron conductance network using shared kinetics, SLO2_FREE, and GHK Ca2+.

This module is opt-in and leaves ``conductance_network.py`` untouched. It bridges single-neuron H3.1 CORE
fits into the canonical 302-neuron anatomical connectome (Cook 2019) with Fenyves 2020 data-based edge
polarity and CeNGEN L4 channel-expression modulation:

- Real 1x physiological conductances (replaces the legacy ``transferred_channel_scale = 0.01``).
- Zero artificial ``bias_pA`` (neurons settle to their intrinsic + synaptic resting potentials).
- Shared global ``KineticTweaks`` and ``SLO2_FREE`` gating across the 302 neurons.
- Directly calibrated classes (VA, VB, VD, AVA, RMD, ASER) retain exact fitted conductances; unrecorded
  classes inherit their closest functional archetype modulated by a soft CeNGEN factor (1.0 when detected
  at threshold >= 1, 0.1 when undetected to account for L4 scRNA-seq dropouts).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from r_elegans.assets import load_asset_document
from r_elegans.brain.conductance_network import (
    ConductanceNetworkConfig,
    MembraneConductanceInput,
    channel_open_fractions,
    chemical_reversal_drive,
    indicator_equilibrium,
)
from r_elegans.brain.edge_polarity import EXCITATORY_MV, INHIBITORY_MV, NEUTRAL_MV, load_edge_polarity, polarized_reversal
from r_elegans.brain.single_compartment import (
    CHANNEL_NAMES,
    KINETIC_FAMILIES,
    KineticTweaks,
    SingleCompartmentParams,
)
from r_elegans.brain.single_compartment_slo2_ghk import (
    Slo2FreeParams,
    _gate_targets_and_taus_ghk,
    ghk_ca_driving_mV,
    initial_slo2_ghk_state,
    slo2_free_steady_state,
)
from r_elegans.data.physiology import load_neuron_parameters
from r_elegans.model import load_builtin_model

Array = jax.Array

CHANNEL_TO_CENGEN_FAMILY = {
    "SHL1": "SHL1",
    "SHK1": "SHK1",
    "KVS1": "KVS1",
    "EGL2": "EGL2",
    "EGL36": "EGL36",
    "KQT3": "KQT3",
    "EGL19": "EGL19",
    "UNC2": "UNC2",
    "CCA1": "CCA1",
    "SLO1_EGL19": "SLO1",
    "SLO1_UNC2": "SLO1",
    "SLO2_EGL19": "SLO2",
    "SLO2_UNC2": "SLO2",
    "KCNL": "KCNL",
    "NCA": "NCA",
    "IRK": "IRK",
    "LEAK": None,
}

# Functional archetype groups (explicitly documented, deterministic mapping of all 302 neurons)
_MOTOR_A_PREFIXES = ("VA", "DA", "AS", "PDA", "SAB")
_MOTOR_B_PREFIXES = ("VB", "DB", "PDB", "VC", "HSN")
_MOTOR_D_PREFIXES = ("VD", "DD")
_HEAD_MOTOR_PREFIXES = ("RMD", "SMD", "RME", "RIV", "RMH", "SIA", "SIB", "SMB", "URA")
_AWC_SENSORY_PREFIXES = ("AWC", "AWA", "AWB")
_DEPOLARIZED_CMD_PREFIXES = ("AVA", "AVE", "AVD", "PVC", "RIM")
_OTHER_SENSORY_PREFIXES = (
    "ASE", "AFD", "ASG", "ASI", "ASJ", "ASK", "ADF", "ADL", "ASH", "BAG", "URX",
    "ALM", "AVM", "PLM", "PVM", "FLP", "PVD", "ADE", "PDE", "PHA", "PHB", "PHC",
    "CEP", "IL1", "IL2", "OLL", "OLQ", "URY", "ALN", "PLN", "SDQ", "AQR", "PQR",
)


def archetype_for_neuron(neuron_id: str) -> tuple[str, bool]:
    """Return (archetype_name, is_directly_calibrated) for a canonical neuron ID.

    Only the high-NCA premotor/reverse-command hub (AVA/AVE/AVD/PVC/RIM) uses the depolarized AVA
    archetype (~-30 mV); other interneurons use the hyperpolarized VB6 archetype (~-52 mV, close to
    BAAIWorm AIYL's -53.6 mV rest), modulated by CeNGEN expression.
    """

    if neuron_id.startswith("VA"):
        return "VA5", True
    if neuron_id.startswith("VB"):
        return "VB6", True
    if neuron_id.startswith("VD"):
        return "VD5", True
    if neuron_id.startswith("AVA"):
        return "AVA", True
    if neuron_id.startswith("RMD"):
        return "RMD", True
    if neuron_id in ("ASEL", "ASER"):
        return "ASER", True
    if neuron_id.startswith(_AWC_SENSORY_PREFIXES):
        return "AWCON", False
    if neuron_id.startswith(_OTHER_SENSORY_PREFIXES):
        return "ASER", False
    if neuron_id.startswith(_MOTOR_A_PREFIXES):
        return "VA5", False
    if neuron_id.startswith(_MOTOR_B_PREFIXES):
        return "VB6", False
    if neuron_id.startswith(_MOTOR_D_PREFIXES):
        return "VD5", False
    if neuron_id.startswith(_HEAD_MOTOR_PREFIXES):
        return "RMD", False
    if neuron_id.startswith(_DEPOLARIZED_CMD_PREFIXES):
        return "AVA", False
    return "VB6", False


@dataclass(frozen=True)
class H31NetworkConfig:
    chemical_unit_nS: float = 0.035
    gap_unit_nS: float = 0.012
    release_offset_mV: float = 20.0  # per-presynaptic V_thr = V_rest_isolated + 20 mV (~0.67% resting release, avoids tonic excitatory ignition)
    release_slope_mV: float = 4.0
    ca_out_mM: float = 2.0
    cengen_absent_scale: float = 0.1
    indicator_kd_uM: float = 0.3
    indicator_hill: float = 2.0
    indicator_tau_s: float = 0.5


class H31NetworkModel(NamedTuple):
    cells: SingleCompartmentParams
    slo2: Slo2FreeParams  # g_nS has shape (302,), gating params are scalar shared across 302
    kinetics: KineticTweaks  # shared across 302
    chemical_g_nS: Array  # (302, 302) [post, pre]
    gap_g_nS: Array  # (302, 302) symmetric
    synapse_reversal_mV: Array  # (302, 302) Fenyves polarity
    release_threshold_mV: Array  # (302,)
    release_slope_mV: Array  # (302,)
    initial_voltage_mV: Array  # (302,)


class H31NetworkState(NamedTuple):
    voltage_mV: Array  # (302,)
    gates: Array  # (302, 35)
    slo2_free: Array  # (302,)
    calcium_uM: Array  # (302,)
    indicator: Array  # (302,)


def _extract_archetype(sample: dict, cls: str, rev_prefix: str = "") -> tuple[dict, float]:
    def _get(name: str):
        p = f"{cls}__{name}"
        if p in sample:
            return float(sample[p])
        if rev_prefix and f"{rev_prefix}{name}" in sample:
            return float(sample[f"{rev_prefix}{name}"])
        return float(sample[name])

    d = {
        "capacitance_pF": _get("capacitance_pF"),
        "potassium_reversal_mV": _get("potassium_reversal_mV"),
        "sodium_reversal_mV": _get("sodium_reversal_mV"),
        "leak_reversal_mV": _get("leak_reversal_mV"),
        "cell_volume_um3": _get("cell_volume_um3"),
        "calcium_equilibrium_uM": _get("calcium_equilibrium_uM"),
        "calcium_removal_ms": _get("calcium_removal_ms"),
        "free_calcium_fraction": _get("free_calcium_fraction"),
        "conductances_nS": np.array([_get(f"g_{ch}") for ch in CHANNEL_NAMES], dtype=np.float64),
    }
    return d, _get("g_SLO2_FREE")


def build_h31_network_from_core_sample(
    sample: dict,
    config: H31NetworkConfig = H31NetworkConfig(),
    hub_samples: dict[str, dict] | None = None,
) -> tuple[H31NetworkModel, dict]:
    """Build a 302-neuron H3.1 SLO2_FREE+GHK network from a fitted CORE sample dict + CeNGEN L4 + Fenyves polarity.

    When ``hub_samples`` is provided (keys in ``{"ASEL", "ASER", "AVB", "RIM"}``), matching neurons use the
    rest-grounded hub's fitted conductances, cell scalars, and ``g_SLO2_FREE`` while retaining CORE's shared
    global channel kinetics and ``SLO2_FREE`` gating parameters.
    """

    builtin = load_builtin_model()
    neuron_ids = tuple(builtin.neuron_ids)
    cengen = load_asset_document("cengen_channels_v1.json")
    if tuple(cengen["neuron_ids"]) != neuron_ids:
        raise ValueError("cengen_channels_v1.json neuron_ids mismatch canonical ordering")

    archetypes: dict[str, tuple[dict, float]] = {}
    for c in ("VA5", "VB6", "VD5"):
        archetypes[c] = _extract_archetype(sample, c, rev_prefix="motor__")
    for c in ("AVA", "RMD", "ASER"):
        archetypes[c] = _extract_archetype(sample, c)
    # Bundled AWCON preset as olfactory anchor (g_SLO2_FREE from ASER)
    awc_p = load_neuron_parameters("AWCON").params
    archetypes["AWCON"] = (
        {
            "capacitance_pF": float(awc_p.capacitance_pF),
            "potassium_reversal_mV": float(awc_p.potassium_reversal_mV),
            "sodium_reversal_mV": float(awc_p.sodium_reversal_mV),
            "leak_reversal_mV": float(awc_p.leak_reversal_mV),
            "cell_volume_um3": float(awc_p.cell_volume_um3),
            "calcium_equilibrium_uM": float(awc_p.calcium_equilibrium_uM),
            "calcium_removal_ms": float(awc_p.calcium_removal_ms),
            "free_calcium_fraction": float(awc_p.free_calcium_fraction),
            "conductances_nS": np.asarray(awc_p.conductances_nS, dtype=np.float64),
        },
        0.0,
    )

    n = len(neuron_ids)
    cap = np.zeros(n)
    ek = np.zeros(n)
    ena = np.zeros(n)
    eleak = np.zeros(n)
    vol = np.zeros(n)
    ca_eq = np.zeros(n)
    ca_tau = np.zeros(n)
    ca_f = np.zeros(n)
    g_all = np.zeros((n, len(CHANNEL_NAMES)))
    g_slo2 = np.zeros(n)
    v_init = np.zeros(n)
    init_v_map = {"VA5": -70.0, "VB6": -52.0, "VD5": -45.0, "AVA": -30.0, "RMD": -73.0, "ASER": -65.0, "AWCON": -75.0}

    counts_by_arch = {k: 0 for k in archetypes}
    direct_count = 0
    hub_arch: dict[str, tuple[dict, float]] = {}
    if hub_samples:
        for hk, hsample in hub_samples.items():
            hub_arch[hk] = _extract_archetype(hsample, hk)
            counts_by_arch[hk] = 0
    else:
        # Auto-detect CORE_V2/V3 embedded switching hubs (ASEL, AVB, RIM, AIY) sharing global kinetics
        for hk in ("ASEL", "AVB", "RIM", "AIY"):
            if f"{hk}__g_LEAK" in sample:
                hub_arch[hk] = _extract_archetype(sample, hk)
                counts_by_arch[hk] = 0

    for i, nid in enumerate(neuron_ids):
        arch, is_direct = archetype_for_neuron(nid)
        hub_key = None
        if hub_arch:
            if nid == "ASEL" and "ASEL" in hub_arch:
                hub_key = "ASEL"
            elif nid == "ASER" and "ASER" in hub_arch:
                hub_key = "ASER"
            elif nid.startswith("AVB") and "AVB" in hub_arch:
                hub_key = "AVB"
            elif nid.startswith("RIM") and "RIM" in hub_arch:
                hub_key = "RIM"
            elif nid.startswith("AIY") and "AIY" in hub_arch:
                hub_key = "AIY"
        if hub_key is not None:
            counts_by_arch[hub_key] += 1
            direct_count += 1
            ad, gs = hub_arch[hub_key]
            is_direct = True
            v_init[i] = {"ASEL": -61.7, "ASER": -56.6, "AVB": -57.0, "RIM": -38.6, "AIY": -53.2}.get(hub_key, init_v_map[arch])
        else:
            counts_by_arch[arch] += 1
            direct_count += int(is_direct)
            ad, gs = archetypes[arch]
            v_init[i] = init_v_map[arch]
        cap[i] = ad["capacitance_pF"]
        ek[i] = ad["potassium_reversal_mV"]
        ena[i] = ad["sodium_reversal_mV"]
        eleak[i] = ad["leak_reversal_mV"]
        vol[i] = ad["cell_volume_um3"]
        ca_eq[i] = ad["calcium_equilibrium_uM"]
        ca_tau[i] = ad["calcium_removal_ms"]
        ca_f[i] = ad["free_calcium_fraction"]

        g_row = ad["conductances_nS"].copy()
        gs_i = gs
        if not is_direct:
            for ch_idx, ch_name in enumerate(CHANNEL_NAMES):
                fam = CHANNEL_TO_CENGEN_FAMILY[ch_name]
                if fam is not None and cengen["level"][fam][i] == 0:
                    g_row[ch_idx] *= config.cengen_absent_scale
            if cengen["level"]["SLO2"][i] == 0:
                gs_i *= config.cengen_absent_scale
        g_all[i] = g_row
        g_slo2[i] = gs_i

    cells = SingleCompartmentParams(
        capacitance_pF=jnp.asarray(cap, dtype=jnp.float64),
        conductances_nS=jnp.asarray(g_all, dtype=jnp.float64),
        potassium_reversal_mV=jnp.asarray(ek, dtype=jnp.float64),
        calcium_reversal_mV=jnp.full((n,), 40.0, dtype=jnp.float64),  # unused by GHK
        sodium_reversal_mV=jnp.asarray(ena, dtype=jnp.float64),
        leak_reversal_mV=jnp.asarray(eleak, dtype=jnp.float64),
        cell_volume_um3=jnp.asarray(vol, dtype=jnp.float64),
        calcium_equilibrium_uM=jnp.asarray(ca_eq, dtype=jnp.float64),
        calcium_removal_ms=jnp.asarray(ca_tau, dtype=jnp.float64),
        free_calcium_fraction=jnp.asarray(ca_f, dtype=jnp.float64),
    )
    slo2 = Slo2FreeParams(
        g_nS=jnp.asarray(g_slo2, dtype=jnp.float64),
        v_half_mV=jnp.asarray(float(sample["v_half_SLO2_FREE_mV"]), dtype=jnp.float64),
        slope_mV=jnp.asarray(float(sample["slope_SLO2_FREE_mV"]), dtype=jnp.float64),
        tau_ms=jnp.asarray(float(sample["tau_SLO2_FREE_ms"]), dtype=jnp.float64),
    )
    kinetics = KineticTweaks(
        shift_mV=jnp.asarray([float(sample.get(f"shift_{f}_mV", 0.0)) for f in KINETIC_FAMILIES], dtype=jnp.float64),
        slope_scale=jnp.asarray([float(sample.get(f"slope_scale_{f}", 1.0)) for f in KINETIC_FAMILIES], dtype=jnp.float64),
        tau_scale=jnp.asarray([float(sample.get(f"tau_scale_{f}", 1.0)) for f in KINETIC_FAMILIES], dtype=jnp.float64),
    )

    chem_counts = np.asarray(builtin.connectome.chemical_counts, dtype=np.float64)
    gap_counts = np.asarray(builtin.connectome.gap_counts, dtype=np.float64)
    # Soft sublinear scaling sqrt(count) keeps large multi-contact hubs (e.g. 50 contacts) physiologically bounded
    chem_g = config.chemical_unit_nS * np.sqrt(np.maximum(chem_counts, 0.0))
    gap_g = config.gap_unit_nS * np.sqrt(np.maximum(gap_counts, 0.0))
    gap_g = 0.5 * (gap_g + gap_g.T)

    pol = load_edge_polarity()
    rev_mat = polarized_reversal(
        np.full((n,), NEUTRAL_MV),
        pol["sign"],
        excitatory_mV=EXCITATORY_MV,
        inhibitory_mV=INHIBITORY_MV,
        undetermined="neutral",
        neutral_mV=NEUTRAL_MV,
    )

    net_uncoupled = H31NetworkModel(
        cells=cells,
        slo2=slo2,
        kinetics=kinetics,
        chemical_g_nS=jnp.zeros((n, n), dtype=jnp.float64),
        gap_g_nS=jnp.zeros((n, n), dtype=jnp.float64),
        synapse_reversal_mV=jnp.asarray(rev_mat, dtype=jnp.float64),
        release_threshold_mV=jnp.full((n,), -45.0, dtype=jnp.float64),
        release_slope_mV=jnp.full((n,), config.release_slope_mV, dtype=jnp.float64),
        initial_voltage_mV=jnp.asarray(v_init, dtype=jnp.float64),
    )
    # Settle each neuron uncoupled for 1.5 s to find its exact intrinsic resting potential V_rest_iso
    st_iso = initial_h31_network_state(net_uncoupled, config)
    st_iso = jax.jit(lambda s: advance_h31_network(s, net_uncoupled, 1.5, 3000, config))(st_iso)
    v_rest_iso = st_iso.voltage_mV
    release_thr = v_rest_iso + config.release_offset_mV

    net = net_uncoupled._replace(
        chemical_g_nS=jnp.asarray(chem_g, dtype=jnp.float64),
        gap_g_nS=jnp.asarray(gap_g, dtype=jnp.float64),
        release_threshold_mV=release_thr,
        initial_voltage_mV=v_rest_iso,
    )
    v_iso_np = np.asarray(v_rest_iso)
    meta = {
        "neuron_count": n,
        "directly_calibrated_neurons": direct_count,
        "cengen_modulated_neurons": n - direct_count,
        "archetype_counts": counts_by_arch,
        "bias_pA": 0.0,
        "chemical_unit_nS": config.chemical_unit_nS,
        "gap_unit_nS": config.gap_unit_nS,
        "isolated_rest_min_med_max_mV": [round(float(v_iso_np.min()), 2), round(float(np.median(v_iso_np)), 2), round(float(v_iso_np.max()), 2)],
        "release_offset_mV": config.release_offset_mV,
        "release_slope_mV": config.release_slope_mV,
        "polarity_signed_edges": int(np.sum((pol["sign"] != 0) & (chem_counts > 0))),
        "polarity_undetermined_edges": int(np.sum((pol["sign"] == 0) & (chem_counts > 0))),
    }
    return net, meta


def initial_h31_network_state(net: H31NetworkModel, config: H31NetworkConfig = H31NetworkConfig()) -> H31NetworkState:
    def _init_cell(v0, cell_p, g_s):
        s_p = Slo2FreeParams(g_s, net.slo2.v_half_mV, net.slo2.slope_mV, net.slo2.tau_ms)
        return initial_slo2_ghk_state(v0, cell_p, s_p, net.kinetics, config.ca_out_mM)

    st = jax.vmap(_init_cell)(net.initial_voltage_mV, net.cells, net.slo2.g_nS)
    ind_cfg = ConductanceNetworkConfig(
        indicator_kd_uM=config.indicator_kd_uM,
        indicator_hill=config.indicator_hill,
        indicator_tau_s=config.indicator_tau_s,
    )
    return H31NetworkState(
        voltage_mV=st.base.voltage_mV,
        gates=st.base.gates,
        slo2_free=st.slo2_free,
        calcium_uM=st.base.calcium_uM,
        indicator=indicator_equilibrium(st.base.calcium_uM, ind_cfg),
    )


def advance_h31_network(
    state: H31NetworkState,
    net: H31NetworkModel,
    dt_s: float,
    substeps: int,
    config: H31NetworkConfig = H31NetworkConfig(),
    *,
    injected_current_pA: Array | None = None,
    membrane_input: MembraneConductanceInput | None = None,
) -> H31NetworkState:
    """Frozen-conductance exponential update for the 302-neuron H3.1 SLO2_FREE + GHK network (bias_pA = 0)."""

    h = dt_s * 1000.0 / substeps
    cells = net.cells
    g = cells.conductances_nS
    gap_total = net.gap_g_nS.sum(axis=1)
    # Non-Ca linear channels only in conductance/reversal sum; Ca channels (6,7,8) use exact GHK current
    non_ca_idx = jnp.array([0, 1, 2, 3, 4, 5, 9, 10, 11, 12, 13, 14, 15, 16])
    reversals_17 = jnp.stack(
        [
            cells.calcium_reversal_mV if i in (6, 7, 8)
            else cells.sodium_reversal_mV if i == 14
            else cells.leak_reversal_mV if i == 16
            else cells.potassium_reversal_mV
            for i in range(17)
        ],
        axis=1,
    )
    rev_non_ca = reversals_17[:, non_ca_idx]
    i_ext = jnp.zeros_like(state.voltage_mV) if injected_current_pA is None else injected_current_pA
    ind_cfg = ConductanceNetworkConfig(
        indicator_kd_uM=config.indicator_kd_uM,
        indicator_hill=config.indicator_hill,
        indicator_tau_s=config.indicator_tau_s,
    )

    def _gate_step_one(v, ca, x):
        return _gate_targets_and_taus_ghk(v, ca, x, net.kinetics, config.ca_out_mM)

    def _targets_and_rates(s: H31NetworkState):
        open_f = channel_open_fractions(s.gates)
        cond_all = g * open_f
        cond_lin = cond_all[:, non_ca_idx]
        g_slo2_open = net.slo2.g_nS * s.slo2_free

        v_ghk = ghk_ca_driving_mV(s.voltage_mV, s.calcium_uM, config.ca_out_mM)
        g_ca_open = cond_all[:, 6] + cond_all[:, 7] + cond_all[:, 8]
        i_ca_pA = g_ca_open * v_ghk

        release = jax.nn.sigmoid((s.voltage_mV - net.release_threshold_mV) / net.release_slope_mV)
        total_g = cond_lin.sum(axis=1) + g_slo2_open + net.chemical_g_nS @ release + gap_total
        drive_pA = (
            (cond_lin * rev_non_ca).sum(axis=1)
            + g_slo2_open * cells.potassium_reversal_mV
            + chemical_reversal_drive(net.chemical_g_nS, release, net.synapse_reversal_mV)
            + net.gap_g_nS @ s.voltage_mV
            - i_ca_pA
            + i_ext
        )
        if membrane_input is not None:
            total_g = total_g + membrane_input.conductance_nS
            drive_pA = drive_pA + membrane_input.weighted_reversal_pA
        v_inf = drive_pA / jnp.maximum(total_g, 1e-12)
        v_rate = total_g / cells.capacitance_pF
        g_target, g_tau = jax.vmap(_gate_step_one)(s.voltage_mV, s.calcium_uM, s.gates)
        s2_inf = slo2_free_steady_state(s.voltage_mV, net.slo2)
        s2_tau = jnp.maximum(net.slo2.tau_ms, 1e-4)
        influx = jnp.where(
            i_ca_pA < 0.0,
            -cells.free_calcium_fraction * i_ca_pA * 1e6 / (2.0 * 96485.0 * cells.cell_volume_um3),
            0.0,
        )
        ca_target = cells.calcium_equilibrium_uM + influx * cells.calcium_removal_ms
        ind_target = indicator_equilibrium(s.calcium_uM, ind_cfg)
        return v_inf, v_rate, g_target, g_tau, s2_inf, s2_tau, ca_target, ind_target

    def _exp_update(s: H31NetworkState, tr, dt_ms: float) -> H31NetworkState:
        v_inf, v_rate, g_target, g_tau, s2_inf, s2_tau, ca_target, ind_target = tr
        voltage = s.voltage_mV + (v_inf - s.voltage_mV) * (-jnp.expm1(-dt_ms * v_rate))
        gates = s.gates + (g_target - s.gates) * (-jnp.expm1(-dt_ms / g_tau))
        slo2_f = s.slo2_free + (s2_inf - s.slo2_free) * (-jnp.expm1(-dt_ms / s2_tau))
        calcium = s.calcium_uM + (ca_target - s.calcium_uM) * (-jnp.expm1(-dt_ms / cells.calcium_removal_ms))
        indicator = s.indicator + (ind_target - s.indicator) * (-jnp.expm1(-dt_ms / (1000.0 * config.indicator_tau_s)))
        return H31NetworkState(voltage, gates, slo2_f, calcium, indicator)

    def step(s: H31NetworkState, _):
        # Second-order exponential midpoint update
        s_mid = _exp_update(s, _targets_and_rates(s), 0.5 * h)
        return _exp_update(s, _targets_and_rates(s_mid), h), None

    return jax.lax.scan(jax.checkpoint(step), state, None, length=substeps)[0]
