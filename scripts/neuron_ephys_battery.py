"""Current-clamp test battery for single-compartment neurons of the repo model (JAX), with data-derived targets.

Presets: the bundled AWCON and RMD, and an AVL-like cell built from the Jiang 2022 conductances (the repo has no EXP-2
channel, so that preset lacks it). Output: rest, input resistance, and responses to current steps.
"""

import json
import sys

import jax
import jax.numpy as jnp
import numpy as np

from r_elegans.brain.single_compartment import (
    CHANNEL_INDEX,
    CHANNEL_NAMES,
    SingleCompartmentParams,
    initial_single_compartment_state,
    integrate_single_compartment,
)
from r_elegans.data.physiology import load_neuron_parameters

jax.config.update("jax_enable_x64", True)


def avl_like():
    g = np.zeros(len(CHANNEL_NAMES))
    for k, v in {"SHL1": 4.0, "EGL36": 1.35, "EGL19": 0.75, "UNC2": 1.0, "CCA1": 0.25, "NCA": 0.02, "LEAK": 0.27}.items():
        g[CHANNEL_INDEX[k]] = v
    return SingleCompartmentParams(
        capacitance_pF=jnp.asarray(5.0),
        conductances_nS=jnp.asarray(g),
        potassium_reversal_mV=jnp.asarray(-84.0),
        calcium_reversal_mV=jnp.asarray(100.0),
        sodium_reversal_mV=jnp.asarray(30.0),
        leak_reversal_mV=jnp.asarray(-60.0),
        cell_volume_um3=jnp.asarray(31.16),
        calcium_equilibrium_uM=jnp.asarray(0.05),
        calcium_removal_ms=jnp.asarray(50.0),
        free_calcium_fraction=jnp.asarray(0.001),
    )


@jax.jit
def _advance(state, params, current, dur):
    return integrate_single_compartment(state, params, current, dur)


def run(params, current_pA, dur_ms, state, chunk=2.0):
    vs = []
    for _ in range(int(dur_ms / chunk)):
        state = _advance(state, params, current_pA, chunk)
        vs.append(float(state.voltage_mV))
    return state, np.array(vs)


def battery(params, steps=(-4.0, 4.0, 10.0, 20.0)):
    state = initial_single_compartment_state(-60.0, params)
    state, v = run(params, 0.0, 6000.0, state)
    rest, drift = float(v[-1]), float(v[-1] - v[-500])  # drift over the last 1 s
    out = {"rest_mV": round(rest, 2), "rest_drift_last_1s_mV": round(drift, 3)}
    base = state
    s2, v2 = run(params, -2.0, 1000.0, base)
    out["input_resistance_GOhm_from_-2pA"] = round(float((v2[-1] - rest) / -2.0), 3)
    for I in steps:
        s2, v2 = run(params, I, 2000.0, base)
        s3, v3 = run(params, 0.0, 1000.0, s2)
        out[f"step_{I:+.0f}pA"] = {"max_mV": round(float(v2.max()), 2), "end_mV": round(float(v2[-1]), 2), "min_after_mV": round(float(v3.min()), 2), "n_peaks_gt_-20": int(((v2[1:-1] > v2[:-2]) & (v2[1:-1] > v2[2:]) & (v2[1:-1] > -20)).sum())}
    return out


if __name__ == "__main__":
    which = sys.argv[1:] or ["AWCON", "RMD", "AVL_LIKE"]
    res = {}
    for name in which:
        p = avl_like() if name == "AVL_LIKE" else load_neuron_parameters(name).params
        res[name] = battery(p)
        print(name, json.dumps(res[name]), flush=True)
