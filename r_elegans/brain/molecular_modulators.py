"""Opt-in molecular/biophysical extracellular modulator layer for the H3.1 302-neuron network (H3.2).

Every pathway in this module has an explicit molecular/biological basis (releasing neuron(s), ligand,
receptor(s), target neuron mask, reversal potential, and conductance mechanism) and enters the
302-neuron H3.1 ODE strictly through ``MembraneConductanceInput`` — leaving
``conductance_network_h31.py`` and ``edge_polarity_v1`` completely untouched.

Included pathways:
1. Neuropeptide-GPCR extrasynaptic network (reuses ``r_elegans.brain.extrasynaptic``):
   - Source: ``r_elegans/assets/extrasynaptic_v1.npz`` (269 ligand-receptor pairs across 50 GPCRs;
     Ripoll-Sanchez / Beets 2023 *Cell Reports* + CeNGEN conservative threshold 3, EC50 <= 500 nM).
2. Tyramine -> LGC-55 ionotropic Cl- channel:
   - Releasing neurons: ``RIML``, ``RIMR`` (tdc-1 tyraminergic interneurons).
   - Ligand: tyramine (TA).
   - Receptor: ``LGC-55`` (tyramine-gated chloride channel, inhibitory).
   - Target neurons: ``AVBL``, ``AVBR``, ``RMDL``, ``RMDR``, ``SMDDL``, ``SMDDR``, ``SMDVL``, ``SMDVR``.
   - Primary source: Pirri et al. 2009 *Neuron* 62(4):526-538 (doi:10.1016/j.neuron.2009.04.013).
   - Note: ``g_lgc55_max_nS``, ``tau_ta_s``, and ``E_Cl = -85.0 mV`` are project priors (not direct
     in vivo whole-cell measurements) and are designed to float under priors during fitting.
"""

from __future__ import annotations

from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from r_elegans.brain.conductance_network import MembraneConductanceInput
from r_elegans.brain.conductance_network_h31 import H31NetworkConfig, H31NetworkModel, H31NetworkState, advance_h31_network
from r_elegans.brain.extrasynaptic import (
    PeptideParams,
    coupling_matrices,
    initial_peptide_params,
    load_extrasynaptic_asset,
    peptide_level_step,
    peptide_membrane_input,
)
from r_elegans.model import load_builtin_model

Array = jax.Array

TYRAMINE_E_CL_MV = -85.0
LGC55_SENDERS = ("RIML", "RIMR")
LGC55_TARGETS = ("AVBL", "AVBR", "RMDL", "RMDR", "SMDDL", "SMDDR", "SMDVL", "SMDVR")


class TyramineLgc55Params(NamedTuple):
    """Floating biophysical parameters for RIM tyramine -> LGC-55 Cl- inhibition."""

    log_g_avb_nS: Array     # LGC-55 max conductance on AVBL/R (nS)
    log_g_head_nS: Array    # LGC-55 max conductance on RMDL/R, SMDDL/R, SMDVL/R (nS)
    log_tau_ta_s: Array     # Extracellular tyramine clearance time constant (s)


class MolecularModulatorState(NamedTuple):
    """Biochemical extracellular concentrations (normalized [0, 1]) carried in the ODE."""

    ta_level: Array         # () normalized extracellular tyramine from RIML/R
    peptide_level: Array    # (302,) normalized dense-core-vesicle peptide level per sender neuron


class MolecularModulatorAssets(NamedTuple):
    """Static verified biological masks aligned to the 302-neuron H3.1 network."""

    rim_indices: Array      # (2,) RIML, RIMR
    avb_mask: Array         # (302,) 1.0 on AVBL/R
    head_mask: Array        # (302,) 1.0 on RMDL/R, SMDDL/R, SMDVL/R
    pep_sender: Array       # (K, 302) binary CeNGEN sender expression
    pep_receiver: Array     # (K, 302) binary CeNGEN receiver expression
    n_peptide_pairs: int


class MolecularModulatorParams(NamedTuple):
    """Complete floating parameter set for the molecular modulator layer."""

    tyramine: TyramineLgc55Params
    peptide: PeptideParams
    peptide_unit_nS: Array  # () scalar conductance unit scaling extrasynaptic coupling


def load_molecular_modulator_assets() -> MolecularModulatorAssets:
    """Load and verify alignment of both LGC-55 masks and ``extrasynaptic_v1`` arrays."""

    ids = list(load_builtin_model().neuron_ids)
    ez = load_extrasynaptic_asset()
    e_ids = [str(x) for x in ez["neuron_ids"]]
    if ids != e_ids:
        raise ValueError("extrasynaptic_v1 neuron_ids do not match canonical 302-neuron order")

    rim_idx = np.asarray([ids.index(n) for n in LGC55_SENDERS], dtype=np.int32)
    avb_mask = np.zeros((len(ids),), dtype=np.float64)
    head_mask = np.zeros((len(ids),), dtype=np.float64)
    for n in ("AVBL", "AVBR"):
        avb_mask[ids.index(n)] = 1.0
    for n in ("RMDL", "RMDR", "SMDDL", "SMDDR", "SMDVL", "SMDVR"):
        head_mask[ids.index(n)] = 1.0

    sender = np.asarray(ez["sender"], dtype=np.float64)
    receiver = np.asarray(ez["receiver"], dtype=np.float64)
    return MolecularModulatorAssets(
        rim_indices=jnp.asarray(rim_idx),
        avb_mask=jnp.asarray(avb_mask),
        head_mask=jnp.asarray(head_mask),
        pep_sender=jnp.asarray(sender),
        pep_receiver=jnp.asarray(receiver),
        n_peptide_pairs=int(sender.shape[0]),
    )


def initial_molecular_modulator_params(
    assets: MolecularModulatorAssets,
    *,
    g_lgc55_avb_nS: float = 0.0,
    g_lgc55_head_nS: float = 0.0,
    tau_ta_s: float = 0.5,
    peptide_unit_nS: float = 0.0,
    peptide_tau_s: float = 5.0,
) -> MolecularModulatorParams:
    """Create initial float64 modulator parameters (defaults to 0 nS = exact baseline identity)."""

    eps = 1e-12
    tyr = TyramineLgc55Params(
        log_g_avb_nS=jnp.asarray(np.log(max(g_lgc55_avb_nS, eps)), dtype=jnp.float64),
        log_g_head_nS=jnp.asarray(np.log(max(g_lgc55_head_nS, eps)), dtype=jnp.float64),
        log_tau_ta_s=jnp.asarray(np.log(max(tau_ta_s, 1e-3)), dtype=jnp.float64),
    )
    pep = initial_peptide_params(assets.n_peptide_pairs, tau_s=peptide_tau_s, dtype=jnp.float64)
    return MolecularModulatorParams(
        tyramine=tyr,
        peptide=pep,
        peptide_unit_nS=jnp.asarray(peptide_unit_nS, dtype=jnp.float64),
    )


def initial_molecular_modulator_state() -> MolecularModulatorState:
    return MolecularModulatorState(
        ta_level=jnp.asarray(0.0, dtype=jnp.float64),
        peptide_level=jnp.zeros((302,), dtype=jnp.float64),
    )


def modulator_membrane_input(
    mod_state: MolecularModulatorState,
    mod_params: MolecularModulatorParams,
    assets: MolecularModulatorAssets,
    *,
    enable_tyramine: bool = True,
    enable_peptides: bool = True,
) -> MembraneConductanceInput:
    """Compute combined molecularly-grounded ``MembraneConductanceInput`` (g_nS, g*E_rev pA)."""

    g_tot = jnp.zeros((302,), dtype=jnp.float64)
    wr_tot = jnp.zeros((302,), dtype=jnp.float64)

    if enable_tyramine:
        g_avb = jnp.exp(mod_params.tyramine.log_g_avb_nS) * assets.avb_mask
        g_head = jnp.exp(mod_params.tyramine.log_g_head_nS) * assets.head_mask
        g_ta = (g_avb + g_head) * mod_state.ta_level
        g_tot = g_tot + g_ta
        wr_tot = wr_tot + g_ta * TYRAMINE_E_CL_MV

    if enable_peptides:
        c_exc, c_inh = coupling_matrices(mod_params.peptide, assets.pep_sender, assets.pep_receiver)
        pmi = peptide_membrane_input(mod_state.peptide_level, c_exc, c_inh, mod_params.peptide_unit_nS)
        g_tot = g_tot + pmi.conductance_nS
        wr_tot = wr_tot + pmi.weighted_reversal_pA

    return MembraneConductanceInput(g_tot, wr_tot)


def advance_modulator_state(
    mod_state: MolecularModulatorState,
    voltage_mV: Array,
    net: H31NetworkModel,
    mod_params: MolecularModulatorParams,
    assets: MolecularModulatorAssets,
    dt_s: float,
) -> MolecularModulatorState:
    """Exact exponential update of extracellular tyramine (RIM) and neuropeptide (302-neuron) levels."""

    # Tyramine release from RIML/R using the same sigmoid release law as fast synaptic edges
    rim_v = voltage_mV[assets.rim_indices]
    rim_thr = net.release_threshold_mV[assets.rim_indices]
    rim_slope = net.release_slope_mV[assets.rim_indices]
    rim_rel = jnp.mean(jax.nn.sigmoid((rim_v - rim_thr) / rim_slope))
    tau_ta_s = jnp.exp(mod_params.tyramine.log_tau_ta_s)
    decay_ta = jnp.exp(-dt_s / tau_ta_s)
    ta_next = mod_state.ta_level * decay_ta + (1.0 - decay_ta) * rim_rel

    # Neuropeptide dense-core-vesicle level across all 302 neurons
    pep_next = peptide_level_step(
        mod_state.peptide_level, voltage_mV, net, dt_s, mod_params.peptide.log_tau_s
    )
    return MolecularModulatorState(ta_level=ta_next, peptide_level=pep_next)


def advance_h31_with_modulators(
    brain_state: H31NetworkState,
    mod_state: MolecularModulatorState,
    net: H31NetworkModel,
    mod_params: MolecularModulatorParams,
    assets: MolecularModulatorAssets,
    dt_s: float,
    substeps: int,
    config: H31NetworkConfig = H31NetworkConfig(),
    *,
    injected_current_pA: Array | None = None,
    base_membrane_input: MembraneConductanceInput | None = None,
    enable_tyramine: bool = True,
    enable_peptides: bool = True,
) -> tuple[H31NetworkState, MolecularModulatorState]:
    """Advance the 302-neuron H3.1 network together with molecular extracellular modulators."""

    mod_mem = modulator_membrane_input(
        mod_state, mod_params, assets, enable_tyramine=enable_tyramine, enable_peptides=enable_peptides
    )
    if base_membrane_input is not None:
        mem = MembraneConductanceInput(
            base_membrane_input.conductance_nS + mod_mem.conductance_nS,
            base_membrane_input.weighted_reversal_pA + mod_mem.weighted_reversal_pA,
        )
    else:
        mem = mod_mem

    brain_next = advance_h31_network(
        brain_state, net, dt_s, substeps, config,
        injected_current_pA=injected_current_pA,
        membrane_input=mem,
    )
    mod_next = advance_modulator_state(mod_state, brain_next.voltage_mV, net, mod_params, assets, dt_s)
    return brain_next, mod_next
