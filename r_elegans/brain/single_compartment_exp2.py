"""Optional EXP-2 potassium channel for the single-compartment model (Jiang et al. 2022, AVL model).

The base model (single_compartment.py, Nicoletti et al. 2019) has no EXP-2 and is left untouched. This module wraps it:
the state gains four EXP-2 occupancies (C1, C2, C3, O; the inactivated fraction is 1 - sum) and the voltage equation gains
the term -g_EXP2 * O * (V - E_K) / C. With g_EXP2 = 0 the base trajectory is unchanged (the EXP-2 states still evolve and
enter the solver's error norm, so step sizes can differ at the tolerance level).

Rate constants are the wild-type values of Jiang 2022 AVLParameters.m (github.com/taolab302/AVL-Modeling), parameters p_1..p_16,
in ms^-1 with V in mV: a1 = p1 exp(p2 V), b1 = p3 exp(-p4 V), a2 = p7 exp(p8 V), b2 = p9 exp(-p10 V),
ai = p11 exp(p12 V), bi = p13 exp(-p14 V), ai2 = p15 exp(p16 V), Kf = p5, Kb = p6, psi = b2 bi ai2 / (a2 ai).
Optional tweaks: shift_mV evaluates the voltage-dependent rates at V - shift; tau_scale divides every rate.
"""

from __future__ import annotations

from typing import NamedTuple

import diffrax
import jax
import jax.numpy as jnp

from r_elegans.brain.single_compartment import (
    KineticTweaks,
    SingleCompartmentParams,
    SingleCompartmentState,
    initial_single_compartment_state,
    single_compartment_rhs,
)

Array = jax.Array

JIANG_EXP2_G_NS = 3.1
JIANG_EXP2_RATES = {
    "p_1": 0.0241, "p_2": 0.0408, "p_3": 0.0091, "p_4": 0.03, "p_5": 0.0372, "p_6": 0.31, "p_7": 0.0376, "p_8": 0.0472,
    "p_9": 0.0015, "p_10": 0.0703, "p_11": 0.2177, "p_12": 0.03, "p_13": 0.0313, "p_14": 0.1418, "p_15": 8.7204e-06,
    "p_16": 1.4011e-06,
}
_P = JIANG_EXP2_RATES


class Exp2State(NamedTuple):
    base: SingleCompartmentState
    exp2: Array  # (C1, C2, C3, O)


class Exp2Tweaks(NamedTuple):
    shift_mV: Array
    tau_scale: Array
    slope_scale: Array | float = 1.0  # divides the shifted voltage in the rate exponentials


def neutral_exp2_tweaks(dtype=None) -> Exp2Tweaks:
    return Exp2Tweaks(jnp.zeros((), dtype), jnp.ones((), dtype))


def exp2_rates(voltage: Array, tweaks: Exp2Tweaks) -> dict[str, Array]:
    v = (voltage - tweaks.shift_mV) / tweaks.slope_scale
    k = 1.0 / tweaks.tau_scale
    r = {
        "a1": k * _P["p_1"] * jnp.exp(_P["p_2"] * v),
        "b1": k * _P["p_3"] * jnp.exp(-_P["p_4"] * v),
        "a2": k * _P["p_7"] * jnp.exp(_P["p_8"] * v),
        "b2": k * _P["p_9"] * jnp.exp(-_P["p_10"] * v),
        "ai": k * _P["p_11"] * jnp.exp(_P["p_12"] * v),
        "bi": k * _P["p_13"] * jnp.exp(-_P["p_14"] * v),
        "ai2": k * _P["p_15"] * jnp.exp(_P["p_16"] * v),
        "kf": k * _P["p_5"] * jnp.ones_like(v),
        "kb": k * _P["p_6"] * jnp.ones_like(v),
    }
    r["psi"] = r["b2"] * r["bi"] * r["ai2"] / (r["a2"] * r["ai"])
    return r


def exp2_derivatives(exp2: Array, voltage: Array, tweaks: Exp2Tweaks) -> Array:
    r = exp2_rates(voltage, tweaks)
    c1, c2, c3, o = exp2[0], exp2[1], exp2[2], exp2[3]
    inact = 1.0 - c1 - c2 - c3 - o
    return jnp.stack(
        [
            r["b1"] * c2 - r["a1"] * c1,
            r["a1"] * c1 + r["kb"] * c3 - (r["b1"] + r["kf"]) * c2,
            r["kf"] * c2 + r["psi"] * inact + r["b2"] * o - (r["kb"] + r["ai2"] + r["a2"]) * c3,
            r["bi"] * inact + r["a2"] * c3 - (r["b2"] + r["ai"]) * o,
        ]
    )


def exp2_equilibrium(voltage: Array, tweaks: Exp2Tweaks) -> Array:
    """Steady-state occupancies at a fixed voltage (linear solve of the four rate equations)."""

    r = exp2_rates(voltage, tweaks)
    z = jnp.zeros_like(voltage)
    # dx/dt = A x + b with I = 1 - c1 - c2 - c3 - o
    a = jnp.array(
        [
            [-r["a1"], r["b1"], z, z],
            [r["a1"], -(r["b1"] + r["kf"]), r["kb"], z],
            [-r["psi"], r["kf"] - r["psi"], -(r["kb"] + r["ai2"] + r["a2"]) - r["psi"], r["b2"] - r["psi"]],
            [-r["bi"], -r["bi"], r["a2"] - r["bi"], -(r["b2"] + r["ai"]) - r["bi"]],
        ]
    )
    b = jnp.array([z, z, r["psi"], r["bi"]])
    return jnp.linalg.solve(a, -b)


def initial_exp2_state(voltage_mV, params: SingleCompartmentParams, tweaks: Exp2Tweaks | None = None, kinetics: KineticTweaks | None = None) -> Exp2State:
    tweaks = neutral_exp2_tweaks() if tweaks is None else tweaks
    base = initial_single_compartment_state(voltage_mV, params, kinetics)
    return Exp2State(base, exp2_equilibrium(base.voltage_mV, tweaks))


def exp2_rhs(time: Array, state: Exp2State, args) -> Exp2State:
    params, current, kinetics, g_exp2, tweaks = args
    base_args = (params, current) if kinetics is None else (params, current, kinetics)
    d = single_compartment_rhs(time, state.base, base_args)
    i_exp2 = g_exp2 * state.exp2[3] * (state.base.voltage_mV - params.potassium_reversal_mV)
    d_base = SingleCompartmentState(d.voltage_mV - i_exp2 / params.capacitance_pF, d.gates, d.calcium_uM)
    return Exp2State(d_base, exp2_derivatives(state.exp2, state.base.voltage_mV, tweaks))


def integrate_exp2(
    state: Exp2State,
    params: SingleCompartmentParams,
    injected_current_pA,
    duration_ms,
    g_exp2_nS,
    *,
    kinetics: KineticTweaks | None = None,
    tweaks: Exp2Tweaks | None = None,
    initial_step_ms: float = 0.01,
) -> Exp2State:
    tweaks = neutral_exp2_tweaks() if tweaks is None else tweaks
    args = (params, jnp.asarray(injected_current_pA), kinetics, jnp.asarray(g_exp2_nS), tweaks)
    solution = diffrax.diffeqsolve(
        diffrax.ODETerm(exp2_rhs),
        diffrax.Kvaerno5(),
        t0=0.0,
        t1=duration_ms,
        dt0=initial_step_ms,
        y0=state,
        args=args,
        saveat=diffrax.SaveAt(t1=True),
        stepsize_controller=diffrax.PIDController(rtol=1e-6, atol=1e-7),
        adjoint=diffrax.RecursiveCheckpointAdjoint(),
        max_steps=100_000,
    )
    return jax.tree.map(lambda value: value[0], solution.ys)
