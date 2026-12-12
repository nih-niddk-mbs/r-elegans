"""Voltage-clamp step current for the single-compartment model (H3.1).

The voltage derivative is zeroed; gates and calcium evolve at the held voltage.
"""

from __future__ import annotations

import diffrax
import jax
import jax.numpy as jnp

from r_elegans.brain.single_compartment import (
    SingleCompartmentState,
    initial_single_compartment_state,
    ionic_currents,
    single_compartment_rhs,
)


def _clamped_rhs(time, state, args):
    d = single_compartment_rhs(time, state, args)
    return SingleCompartmentState(jnp.zeros_like(d.voltage_mV), d.gates, d.calcium_uM)


def integrate_clamped(state, params, voltage_mV, duration_ms, kinetics, initial_step_ms=0.01):
    held = SingleCompartmentState(jnp.asarray(voltage_mV, dtype=state.voltage_mV.dtype), state.gates, state.calcium_uM)
    solution = diffrax.diffeqsolve(
        diffrax.ODETerm(_clamped_rhs),
        diffrax.Kvaerno5(),
        t0=0.0,
        t1=duration_ms,
        dt0=initial_step_ms,
        y0=held,
        args=(params, jnp.asarray(0.0, dtype=held.voltage_mV.dtype), kinetics),
        saveat=diffrax.SaveAt(t1=True),
        stepsize_controller=diffrax.PIDController(rtol=1e-6, atol=1e-7),
        max_steps=100_000,
    )
    return jax.tree.map(lambda value: value[0], solution.ys)


_integrate = jax.jit(integrate_clamped)
_current = jax.jit(lambda state, params: jnp.sum(ionic_currents(state, params)) / params.capacitance_pF)


def clamp_step_current_density(params, kinetics, v_hold_mV, v_step_mV, hold_ms=300.0, step_ms=1200.0, window_ms=100.0, chunk_ms=10.0) -> float:
    """Mean outward current density (pA/pF) over the last ``window_ms`` of a step from ``v_hold_mV``."""

    state = initial_single_compartment_state(v_hold_mV, params, kinetics)
    state = _integrate(state, params, v_hold_mV, hold_ms, kinetics)
    state = _integrate(state, params, v_step_mV, step_ms - window_ms, kinetics)
    samples = []
    for _ in range(int(round(window_ms / chunk_ms))):
        state = _integrate(state, params, v_step_mV, chunk_ms, kinetics)
        samples.append(float(_current(state, params)))
    return sum(samples) / len(samples)
