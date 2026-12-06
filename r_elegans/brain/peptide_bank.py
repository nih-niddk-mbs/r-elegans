"""E181: several peptide-like couplings with per-candidate gains and time constants carried in the state, so that a batch of candidates can differ in them.

A group k has sender cells (each with its own slow level following sigmoid((V - threshold) / slope) with time constant tau) and receiver cells; every receiver of the group gets
g_k x sum(level of the group's senders) as a conductance with the group's reversal. Structure (senders, receivers, reversal) is fixed per bank; the gains g [K] and time constants tau [S] live in
BankState, in the last leaves of the sensory state, and are therefore batched by vmap like any other state leaf. Same law as peptide_coupling; not the model's measured peptide signalling.
"""
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from .conductance_network import MembraneConductanceInput

LEVEL_UNSET = -1.


class BankState(NamedTuple):
    level: jax.Array  # [S]
    g_nS: jax.Array   # [K]
    tau_s: jax.Array  # [S]
    rev_mV: object = None  # [K] per-candidate reversal potentials; None: the bank's own


class PeptideBank(NamedTuple):
    senders: jax.Array
    threshold_mV: jax.Array
    slope_mV: jax.Array
    groups: jax.Array     # [K, S] 0/1
    receivers: jax.Array  # [K, N] 0/1
    reversal_mV: jax.Array
    g0: jax.Array
    tau0: jax.Array
    neuron_count: int
    entry_group: tuple    # group index of every sender entry


def build_bank(ids, release_threshold_mV, release_slope_mV, groups, g0=0., tau0=5.):
    """groups: list of dict(senders=[names], receivers=[names], reversal=mV)."""
    entries, entry_group = [], []
    for k, g in enumerate(groups):
        for name in g['senders']:
            entries.append(ids.index(name))
            entry_group.append(k)
    n_s, n_k, n = len(entries), len(groups), len(ids)
    member = np.zeros((n_k, n_s))
    member[entry_group, np.arange(n_s)] = 1.
    recv = np.zeros((n_k, n))
    for k, g in enumerate(groups):
        recv[k, [ids.index(name) for name in g['receivers']]] = 1.
    idx = np.asarray(entries)
    return PeptideBank(jnp.asarray(idx), jnp.asarray(np.asarray(release_threshold_mV)[idx]), jnp.asarray(np.asarray(release_slope_mV)[idx]),
                       jnp.asarray(member), jnp.asarray(recv), jnp.asarray([float(g['reversal']) for g in groups]),
                       jnp.full((n_k,), float(g0)), jnp.full((n_s,), float(tau0)), n, tuple(entry_group))


def release_now(voltage_mV, b):
    return jax.nn.sigmoid((voltage_mV[b.senders] - b.threshold_mV)/b.slope_mV)


def pre(held, voltage_mV, b):
    """Level in force during this step (unset levels take the release at the first step) and the membrane input."""
    level = jnp.where(held.level < 0., release_now(voltage_mV, b), held.level)
    group_drive = held.g_nS*(b.groups @ level)
    rev = b.reversal_mV if held.rev_mV is None else held.rev_mV
    return level, MembraneConductanceInput(b.receivers.T @ group_drive, b.receivers.T @ (group_drive*rev))


def post(level, voltage_mV, b, dt_s, held):
    a = jnp.exp(-dt_s/held.tau_s)
    return BankState(a*level + (1. - a)*release_now(voltage_mV, b), held.g_nS, held.tau_s, held.rev_mV)


def attach_bank(state, b):
    """Embodied state with an unset level and the bank's default gains and time constants; states that already carry a bank state are unchanged."""
    from r_elegans.body.embodied_sensory import PeptideSensoryState
    s = state.sensory
    if hasattr(s, 'peptide'):
        return state
    dtype = state.brain_body.brain.voltage_mV.dtype
    held = BankState(jnp.full((len(b.entry_group),), LEVEL_UNSET, dtype), b.g0.astype(dtype), b.tau0.astype(dtype), b.reversal_mV.astype(dtype))
    return state._replace(sensory=PeptideSensoryState(s.receptor, s.adapted, s.curvature_per_m, held))


def with_candidates(state, g_nS, tau_s, rev_mV=None):
    """Batched state (leading candidate axis) with per-candidate gains [B, K], time constants [B, S] and optionally reversal potentials [B, K]."""
    s = state.sensory
    rev = s.peptide.rev_mV if rev_mV is None else jnp.asarray(rev_mV, s.peptide.g_nS.dtype)
    held = BankState(s.peptide.level, jnp.asarray(g_nS, s.peptide.g_nS.dtype), jnp.asarray(tau_s, s.peptide.tau_s.dtype), rev)
    return state._replace(sensory=s._replace(peptide=held))
