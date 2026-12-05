"""E176: closed-loop version of the E174 peptide proxy (live sender release, one slow level per sender, conductance on receiver cells).

Same law as the proxy: level_s follows the release r_s = sigmoid((V_s - threshold_s) / slope_s) of the sender cells with time constant tau (the model's extrasynaptic level, r_elegans/brain/extrasynaptic.py),
and every receiver cell gets the conductance g = G x sum_s level_s with the given reversal. G, the senders, the receivers and the reversal are scan parameters, not fitted values; per-pair gains and the
asset's receptor expression are not used. The level is part of the sensory state of the embodied worm (PeptideSensoryState); an unset level (-1) takes the release of the senders at the first step.
"""
from typing import NamedTuple

import jax
import jax.numpy as jnp

from .conductance_network import MembraneConductanceInput

LEVEL_UNSET = -1.


class PeptideCoupling(NamedTuple):
    senders: jax.Array
    receivers: jax.Array
    threshold_mV: jax.Array  # per sender
    slope_mV: jax.Array
    g_nS: float
    tau_s: float
    reversal_mV: float
    neuron_count: int = 302


def build_coupling(ids, release_threshold_mV, release_slope_mV, senders, receivers, g_nS, tau_s, reversal_mV):
    s = [ids.index(n) for n in senders]
    return PeptideCoupling(jnp.asarray(s), jnp.asarray([ids.index(n) for n in receivers]), jnp.asarray(release_threshold_mV)[jnp.asarray(s)],
                           jnp.asarray(release_slope_mV)[jnp.asarray(s)], float(g_nS), float(tau_s), float(reversal_mV), len(ids))


def release_now(voltage_mV, c):
    return jax.nn.sigmoid((voltage_mV[c.senders] - c.threshold_mV)/c.slope_mV)


def current_level(level, voltage_mV, c):
    return jnp.where(level < 0., release_now(voltage_mV, c), level)


def membrane_input(level, c):
    g = jnp.zeros(c.neuron_count, level.dtype).at[c.receivers].set(c.g_nS*level.sum())
    return MembraneConductanceInput(g, g*c.reversal_mV)


def advance_level(level, voltage_mV, c, dt_s):
    a = jnp.exp(-dt_s/c.tau_s)
    return a*level + (1. - a)*release_now(voltage_mV, c)


def pre_step(held, voltage_mV, c):
    """(level in force, membrane input) for a single coupling or a PeptideBank."""
    if hasattr(c, 'groups'):
        from .peptide_bank import pre
        return pre(held, voltage_mV, c)
    level = current_level(held, voltage_mV, c)
    return level, membrane_input(level, c)


def post_step(level, voltage_mV, c, dt_s, held):
    """New held peptide state after the step."""
    if hasattr(c, 'groups'):
        from .peptide_bank import post
        return post(level, voltage_mV, c, dt_s, held)
    return advance_level(level, voltage_mV, c, dt_s)


def attach_peptide(state, c):
    """Embodied state with an unset peptide level; states that already carry one are returned unchanged."""
    if hasattr(c, 'groups'):
        from .peptide_bank import attach_bank
        return attach_bank(state, c)
    from r_elegans.body.embodied_sensory import PeptideSensoryState
    s = state.sensory
    if hasattr(s, 'peptide'):
        return state
    unset = jnp.full((len(c.senders),), LEVEL_UNSET, state.brain_body.brain.voltage_mV.dtype)
    return state._replace(sensory=PeptideSensoryState(s.receptor, s.adapted, s.curvature_per_m, unset))
