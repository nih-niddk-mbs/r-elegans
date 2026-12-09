"""Prior predictive check: draw wired parameters from the priors and summarize rest and a +10 pA response."""

import json
import sys

import jax
import jax.numpy as jnp
import numpy as np

from r_elegans.brain.ephys_priors import CHANNEL_NAMES, build_priors, center_from_preset, sample_prior
from r_elegans.brain.single_compartment import SingleCompartmentParams, initial_single_compartment_state, integrate_single_compartment
from r_elegans.data.physiology import load_neuron_parameters

jax.config.update("jax_enable_x64", True)


@jax.jit
def _adv(state, params, cur, dur):
    return integrate_single_compartment(state, params, cur, dur)


def params_from(sample, center):
    g = [sample[f"g_{n}"] for n in CHANNEL_NAMES]
    return SingleCompartmentParams(
        capacitance_pF=jnp.asarray(sample["capacitance_pF"]),
        conductances_nS=jnp.asarray(g),
        potassium_reversal_mV=jnp.asarray(sample["potassium_reversal_mV"]),
        calcium_reversal_mV=jnp.asarray(sample["calcium_reversal_mV"]),
        sodium_reversal_mV=jnp.asarray(sample["sodium_reversal_mV"]),
        leak_reversal_mV=jnp.asarray(sample["leak_reversal_mV"]),
        cell_volume_um3=jnp.asarray(sample["cell_volume_um3"]),
        calcium_equilibrium_uM=jnp.asarray(sample["calcium_equilibrium_uM"]),
        calcium_removal_ms=jnp.asarray(sample["calcium_removal_ms"]),
        free_calcium_fraction=jnp.asarray(sample["free_calcium_fraction"]),
    )


def simulate(p, dur=5000.0, chunk=10.0):
    s = initial_single_compartment_state(-60.0, p)
    for _ in range(int(dur / chunk)):
        s = _adv(s, p, 0.0, chunk)
    rest = float(s.voltage_mV)
    mx, st = -1e9, s
    for _ in range(int(1000.0 / chunk)):
        st = _adv(st, p, 10.0, chunk)
        mx = max(mx, float(st.voltage_mV))
    return rest, mx


if __name__ == "__main__":
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 24
    out = {}
    for name in ("RMD", "AWCON"):
        center, ev = center_from_preset(name)
        pri = build_priors(center, ev)
        rng = np.random.default_rng(1)
        rests, peaks, bad = [], [], 0
        for _ in range(n):
            smp = sample_prior(pri, rng)
            try:
                r, m = simulate(params_from(smp, center))
            except Exception:
                bad += 1
                continue
            if not np.isfinite(r):
                bad += 1
                continue
            rests.append(r)
            peaks.append(m)
        q = lambda a: [round(float(x), 1) for x in np.percentile(a, [5, 25, 50, 75, 95])]
        out[name] = {"n_ok": len(rests), "n_failed": bad, "rest_mV_p5_25_50_75_95": q(rests), "max_V_during_+10pA_p5_25_50_75_95": q(peaks)}
        print(name, json.dumps(out[name]), flush=True)
