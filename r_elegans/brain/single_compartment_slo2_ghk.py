"""Opt-in non-CaV-gated SLO-2 channel and GHK Ca2+ driving force for single-compartment neurons (H3.1).

The base model (single_compartment.py, Nicoletti et al. 2019) is left untouched so all earlier fits and
checkpoints remain reproducible. This module wraps it with two biophysical revisions motivated by the
Liu 2014 ventral-cord motor neuron recordings (VA5, VB6, VD5):

1. Non-CaV-gated SLO-2 (``SLO2_FREE``): a voltage-accessible K+ conductance with Boltzmann steady-state
   ``m_inf(V) = sigmoid((V - v_half_mV) / slope_mV)`` and time constant ``tau_ms``, active at resting
   voltages and at +70 mV without requiring an open CaV nanodomain. In ``slo-2`` knockouts, both the
   CaV-coupled complexes (SLO2_EGL19, SLO2_UNC2) and SLO2_FREE are zeroed.
2. GHK Ca2+ driving force: replaces the linear ``(V - E_Ca)`` term on EGL-19, UNC-2 and CCA-1 (and the
   hardcoded ``V < 60.0`` CaV nanodomain influx inside ``_bk_kinetics``) with the Goldman-Hodgkin-Katz
   divalent driving factor normalized by extracellular [Ca2+]_o so conductances keep nS units and Ca2+
   channels do not inject unphysical outward current at +70 mV.
"""

from __future__ import annotations

from typing import NamedTuple

import diffrax
import jax
import jax.numpy as jnp

from r_elegans.brain.single_compartment import (
    CHANNEL_NAMES,
    GATE_COUNT,
    KINETIC_FAMILIES,
    KineticTweaks,
    SingleCompartmentParams,
    SingleCompartmentState,
    _FAMILY_GATES,
    _FAMILY_REFERENCE_MV,
    _activation,
    _egl19_kinetics,
    _inactivation,
    _unc2_kinetics,
)

Array = jax.Array

# RT / (z F) for Ca2+ (z = 2) at room temperature T = 295 K, in mV.
VT_CA_MV = 8.314462618 * 295.0 / (2.0 * 96485.33212) * 1000.0
DEFAULT_CA_OUT_MM = 5.0  # Liu 2014 extracellular solution I (5 mM CaCl2)


class Slo2FreeParams(NamedTuple):
    """Parameters for the non-CaV-gated SLO-2 K+ channel."""

    g_nS: Array
    v_half_mV: Array
    slope_mV: Array
    tau_ms: Array


class Slo2GhkState(NamedTuple):
    """Base single-compartment state plus the non-CaV SLO-2 activation gate."""

    base: SingleCompartmentState
    slo2_free: Array


def ghk_ca_driving_mV(
    voltage_mV: Array,
    calcium_uM: Array,
    ca_out_mM: float | Array = DEFAULT_CA_OUT_MM,
) -> Array:
    """GHK divalent driving factor in mV (outward-positive; negative = inward Ca2+).

    V_GHK(V) = V_T * (u / (e^u - 1)) * (r * e^u - 1), where u = V / V_T and
    r = [Ca2+]_i / [Ca2+]_o. Reverses cleanly at the Nernst potential V_T * ln(1 / r),
    is smooth through V = 0, and never evaluates exp(+large).
    """

    v = jnp.asarray(voltage_mV)
    ca_i_mM = jnp.maximum(jnp.asarray(calcium_uM, dtype=v.dtype), 1e-9) * 1e-3
    ca_o_mM = jnp.asarray(ca_out_mM, dtype=v.dtype)
    r = ca_i_mM / ca_o_mM
    u = v / VT_CA_MV
    pos = VT_CA_MV * (u / jnp.where(u > 1e-5, -jnp.expm1(-u), 1.0)) * (r - jnp.exp(-jnp.maximum(u, 0.0)))
    neg = VT_CA_MV * (u / jnp.where(u < -1e-5, jnp.expm1(u), -1.0)) * (r * jnp.exp(jnp.minimum(u, 0.0)) - 1.0)
    near0 = VT_CA_MV * (1.0 - 0.5 * u + (u * u) / 12.0) * (r * (1.0 + u + 0.5 * u * u) - 1.0)
    return jnp.where(jnp.abs(u) < 1e-5, near0, jnp.where(u > 0.0, pos, neg))


def _bk_kinetics_ghk(
    voltage: Array,
    calcium: Array,
    cav_gate: Array,
    cav_inf: Array,
    cav_tau: Array,
    slo_kind: int,
    ca_out_mM: float | Array,
) -> tuple[Array, Array]:
    """SLO-1/2 nanodomain kinetics using GHK Ca2+ influx instead of hardcoded V < 60 mV."""

    if slo_kind == 1:
        wyx, wxy, wom, wop, kxy, nxy, kyx, nyx = (
            0.013, -0.028, 3.15, 0.16, 55.73, 1.30, 0.034, 0.0001
        )
    else:
        wyx, wxy, wom, wop, kxy, nxy, kyx, nyx = (
            0.019, -0.024, 0.87, 0.028, 93.45, 1.84, 3294.55, 0.00001
        )
    drive = ghk_ca_driving_mV(voltage, calcium, ca_out_mM)
    cain = jnp.maximum(
        -0.04 * jnp.minimum(drive, 0.0) * 1e9
        / (8.0 * jnp.pi * 0.013 * 250.0 * 96485.0)
        * jnp.exp(-0.013 / jnp.sqrt(250.0 / (500.0 * 30.0))),
        0.0001,
    )
    alpha = cav_inf / cav_tau
    beta = 1.0 / cav_tau - alpha
    wm = wom * jnp.exp(-wyx * voltage)
    wp = wop * jnp.exp(-wxy * voltage)
    kom = wm / (1.0 + (cain / kyx) ** nyx)
    kop = wp / (1.0 + (kxy / cain) ** nxy)
    kcm = wm / (1.0 + (0.05 / kyx) ** nyx)
    denominator = (kop + kom) * (kcm + alpha) + beta * kcm
    return cav_gate * kop * (alpha + beta + kcm) / denominator, (alpha + beta + kcm) / denominator


def _gate_core_ghk(
    voltage: Array,
    calcium: Array,
    gates: Array,
    ca_out_mM: float | Array = DEFAULT_CA_OUT_MM,
) -> tuple[Array, Array]:
    """Base 35 gate steady states and taus, with GHK Ca2+ influx inside BK nanodomains."""

    target = jnp.zeros((GATE_COUNT,), dtype=voltage.dtype)
    tau = jnp.ones((GATE_COUNT,), dtype=voltage.dtype)

    shl_m = _activation(voltage, -6.8, 14.1)
    shl_h = _inactivation(voltage, -33.1, 8.3)
    target = target.at[0:3].set(jnp.array([shl_m, shl_h, shl_h]))
    tau = tau.at[0].set(1.4 / (jnp.exp(-(voltage + 17.5) / 12.9) + jnp.exp((voltage + 3.7) / 6.5)) + 0.2)
    tau = tau.at[1].set(53.9 / (1.0 + jnp.exp((voltage + 28.2) / 4.9)) + 2.7)
    tau = tau.at[2].set(842.2 / (1.0 + jnp.exp((voltage + 37.7) / 6.4)) + 11.9)

    target = target.at[3].set(_activation(voltage, 20.4, 7.7))
    target = target.at[4].set(_inactivation(voltage, -7.0, 5.8))
    tau = tau.at[3].set(26.6 / (jnp.exp(-(voltage + 33.7) / 15.8) + jnp.exp((voltage + 33.7) / 11.2)) + 3.8)
    tau = tau.at[4].set(1400.0)
    target = target.at[5].set(_activation(voltage, 27.1, 25.0))
    target = target.at[6].set(_inactivation(voltage, 17.3, 11.1))
    tau = tau.at[5].set(3.0 / (1.0 + jnp.exp((voltage - 18.1) / -20.0)) + 0.1)
    tau = tau.at[6].set(8.9 / (1.0 + jnp.exp((voltage - 50.0) / -15.0)) + 5.3)

    target = target.at[7].set(_activation(voltage, 6.9, 14.9))
    tau = tau.at[7].set(8.4 / (1.0 + jnp.exp((voltage + 122.6) / -13.8)) + 4.1)
    egl36_inf = _activation(voltage, 63.0, 28.5)
    target = target.at[8:11].set(egl36_inf)
    tau = tau.at[8:11].set(jnp.array([13.0, 63.0, 355.0]))

    kqt_m = _activation(voltage, 7.7, 15.8)
    target = target.at[11:13].set(kqt_m)
    tau = tau.at[11].set(39.5 / (1.0 + ((voltage - 38.1) / 33.6) ** 2))
    tau = tau.at[12].set(
        550.3
        + 534.5 / (1.0 + 10.0 ** (0.0283 * (-23.9 - voltage)))
        + 459.1 / (1.0 + 10.0 ** (0.0357 * (14.2 + voltage)))
    )
    target = target.at[13].set(0.49 + 0.51 / (1.0 + jnp.exp((voltage + 1.084) / 28.78)))
    target = target.at[14].set(0.34 + 0.66 / (1.0 + jnp.exp((voltage + 45.3) / 12.3)))
    tau = tau.at[13].set(0.5 + 2.9 / (1.0 + ((voltage + 48.1) / 48.8) ** 2))
    tau = tau.at[14].set(500.0)

    egl19_m, egl19_h, egl19_tm, egl19_th = _egl19_kinetics(voltage)
    unc2_m, unc2_h, unc2_tm, unc2_th = _unc2_kinetics(voltage)
    target = target.at[15:17].set(jnp.array([egl19_m, egl19_h]))
    tau = tau.at[15:17].set(jnp.array([egl19_tm, egl19_th]))
    target = target.at[17:19].set(jnp.array([unc2_m, unc2_h]))
    tau = tau.at[17:19].set(jnp.array([unc2_tm, unc2_th]))
    target = target.at[19].set(_activation(voltage, -57.7, 2.4))
    target = target.at[20].set(_inactivation(voltage, -73.0, 8.1))
    tau = tau.at[19].set(20.0 / (1.0 + jnp.exp((voltage + 92.5) / 21.1)) + 0.4)
    tau = tau.at[20].set(22.4 / (1.0 + jnp.exp((voltage + 75.7) / 9.4)) + 1.6)

    for start, cav_kind, slo_kind in ((21, 0, 1), (24, 1, 1), (27, 0, 2), (30, 1, 2)):
        if cav_kind == 0:
            cav_m, cav_h, cav_tm, cav_th = egl19_m, egl19_h, egl19_tm, egl19_th
        else:
            cav_m, cav_h, cav_tm, cav_th = unc2_m, unc2_h, unc2_tm, unc2_th
        bk_inf, bk_tau = _bk_kinetics_ghk(voltage, calcium, gates[start + 1], cav_m, cav_tm, slo_kind, ca_out_mM)
        target = target.at[start : start + 3].set(jnp.array([bk_inf, cav_m, cav_h]))
        tau = tau.at[start : start + 3].set(jnp.array([bk_tau, cav_tm, cav_th]))

    target = target.at[33].set(calcium / (0.33 + calcium))
    tau = tau.at[33].set(6.3)
    target = target.at[34].set(_inactivation(voltage, -86.5, 28.0))
    tau = tau.at[34].set(17.1 / (jnp.exp(-(voltage + 17.8) / 20.3) + jnp.exp((voltage + 43.4) / 11.2)) + 3.8)
    return target, jnp.maximum(tau, 1e-4)


def _gate_targets_and_taus_ghk(
    voltage: Array,
    calcium: Array,
    gates: Array,
    kinetics: KineticTweaks | None = None,
    ca_out_mM: float | Array = DEFAULT_CA_OUT_MM,
) -> tuple[Array, Array]:
    """Single-pass gate targets and taus with per-family kinetic tweaks (avoids 14x redundant XLA unrolling)."""

    if kinetics is None:
        return _gate_core_ghk(voltage, calcium, gates, ca_out_mM)

    def _veff(i: int, fam: str) -> Array:
        ref = _FAMILY_REFERENCE_MV[fam]
        return ref + (voltage - kinetics.shift_mV[i] - ref) / kinetics.slope_scale[i]

    ts = kinetics.tau_scale
    v_shl = _veff(0, "SHL1")
    shl_m = _activation(v_shl, -6.8, 14.1)
    shl_h = _inactivation(v_shl, -33.1, 8.3)
    shl_tm = (1.4 / (jnp.exp(-(v_shl + 17.5) / 12.9) + jnp.exp((v_shl + 3.7) / 6.5)) + 0.2) * ts[0]
    shl_th1 = (53.9 / (1.0 + jnp.exp((v_shl + 28.2) / 4.9)) + 2.7) * ts[0]
    shl_th2 = (842.2 / (1.0 + jnp.exp((v_shl + 37.7) / 6.4)) + 11.9) * ts[0]

    v_shk = _veff(1, "SHK1")
    shk_m = _activation(v_shk, 20.4, 7.7)
    shk_h = _inactivation(v_shk, -7.0, 5.8)
    shk_tm = (26.6 / (jnp.exp(-(v_shk + 33.7) / 15.8) + jnp.exp((v_shk + 33.7) / 11.2)) + 3.8) * ts[1]
    shk_th = 1400.0 * ts[1]

    v_kvs = _veff(2, "KVS1")
    kvs_m = _activation(v_kvs, 27.1, 25.0)
    kvs_h = _inactivation(v_kvs, 17.3, 11.1)
    kvs_tm = (3.0 / (1.0 + jnp.exp((v_kvs - 18.1) / -20.0)) + 0.1) * ts[2]
    kvs_th = (8.9 / (1.0 + jnp.exp((v_kvs - 50.0) / -15.0)) + 5.3) * ts[2]

    v_egl2 = _veff(3, "EGL2")
    egl2_m = _activation(v_egl2, 6.9, 14.9)
    egl2_tm = (8.4 / (1.0 + jnp.exp((v_egl2 + 122.6) / -13.8)) + 4.1) * ts[3]

    v_egl36 = _veff(4, "EGL36")
    egl36_inf = _activation(v_egl36, 63.0, 28.5)
    egl36_t0, egl36_t1, egl36_t2 = 13.0 * ts[4], 63.0 * ts[4], 355.0 * ts[4]

    v_kqt = _veff(5, "KQT3")
    kqt_m = _activation(v_kqt, 7.7, 15.8)
    kqt_tm1 = (39.5 / (1.0 + ((v_kqt - 38.1) / 33.6) ** 2)) * ts[5]
    kqt_tm2 = (
        550.3
        + 534.5 / (1.0 + 10.0 ** (0.0283 * (-23.9 - v_kqt)))
        + 459.1 / (1.0 + 10.0 ** (0.0357 * (14.2 + v_kqt)))
    ) * ts[5]
    kqt_w = 0.49 + 0.51 / (1.0 + jnp.exp((v_kqt + 1.084) / 28.78))
    kqt_s = 0.34 + 0.66 / (1.0 + jnp.exp((v_kqt + 45.3) / 12.3))
    kqt_tw = (0.5 + 2.9 / (1.0 + ((v_kqt + 48.1) / 48.8) ** 2)) * ts[5]
    kqt_ts = 500.0 * ts[5]

    v_egl19 = _veff(6, "EGL19")
    e19_m, e19_h, e19_tm0, e19_th0 = _egl19_kinetics(v_egl19)
    e19_tm, e19_th = e19_tm0 * ts[6], e19_th0 * ts[6]

    v_unc2 = _veff(7, "UNC2")
    u2_m, u2_h, u2_tm0, u2_th0 = _unc2_kinetics(v_unc2)
    u2_tm, u2_th = u2_tm0 * ts[7], u2_th0 * ts[7]

    v_cca = _veff(8, "CCA1")
    cca_m = _activation(v_cca, -57.7, 2.4)
    cca_h = _inactivation(v_cca, -73.0, 8.1)
    cca_tm = (20.0 / (1.0 + jnp.exp((v_cca + 92.5) / 21.1)) + 0.4) * ts[8]
    cca_th = (22.4 / (1.0 + jnp.exp((v_cca + 75.7) / 9.4)) + 1.6) * ts[8]

    v_slo1 = _veff(9, "SLO1")
    s1_e19_m, _, s1_e19_tm, _ = _egl19_kinetics(v_slo1)
    s1_u2_m, _, s1_u2_tm, _ = _unc2_kinetics(v_slo1)
    bk1_e19, bk1_e19_t = _bk_kinetics_ghk(v_slo1, calcium, gates[22], s1_e19_m, s1_e19_tm, 1, ca_out_mM)
    bk1_u2, bk1_u2_t = _bk_kinetics_ghk(v_slo1, calcium, gates[25], s1_u2_m, s1_u2_tm, 1, ca_out_mM)
    bk1_e19_t, bk1_u2_t = jnp.maximum(bk1_e19_t, 1e-4) * ts[9], jnp.maximum(bk1_u2_t, 1e-4) * ts[9]

    v_slo2 = _veff(10, "SLO2")
    s2_e19_m, _, s2_e19_tm, _ = _egl19_kinetics(v_slo2)
    s2_u2_m, _, s2_u2_tm, _ = _unc2_kinetics(v_slo2)
    bk2_e19, bk2_e19_t = _bk_kinetics_ghk(v_slo2, calcium, gates[28], s2_e19_m, s2_e19_tm, 2, ca_out_mM)
    bk2_u2, bk2_u2_t = _bk_kinetics_ghk(v_slo2, calcium, gates[31], s2_u2_m, s2_u2_tm, 2, ca_out_mM)
    bk2_e19_t, bk2_u2_t = jnp.maximum(bk2_e19_t, 1e-4) * ts[10], jnp.maximum(bk2_u2_t, 1e-4) * ts[10]

    kcnl_m = calcium / (0.33 + calcium)
    kcnl_t = 6.3 * ts[11]

    v_irk = _veff(12, "IRK")
    irk_m = _inactivation(v_irk, -86.5, 28.0)
    irk_t = (17.1 / (jnp.exp(-(v_irk + 17.8) / 20.3) + jnp.exp((v_irk + 43.4) / 11.2)) + 3.8) * ts[12]

    target = jnp.stack([
        shl_m, shl_h, shl_h,
        shk_m, shk_h,
        kvs_m, kvs_h,
        egl2_m,
        egl36_inf, egl36_inf, egl36_inf,
        kqt_m, kqt_m, kqt_w, kqt_s,
        e19_m, e19_h,
        u2_m, u2_h,
        cca_m, cca_h,
        bk1_e19, e19_m, e19_h,
        bk1_u2, u2_m, u2_h,
        bk2_e19, e19_m, e19_h,
        bk2_u2, u2_m, u2_h,
        kcnl_m,
        irk_m,
    ])
    tau = jnp.maximum(
        jnp.stack([
            shl_tm, shl_th1, shl_th2,
            shk_tm, shk_th,
            kvs_tm, kvs_th,
            egl2_tm,
            egl36_t0, egl36_t1, egl36_t2,
            kqt_tm1, kqt_tm2, kqt_tw, kqt_ts,
            e19_tm, e19_th,
            u2_tm, u2_th,
            cca_tm, cca_th,
            bk1_e19_t, e19_tm, e19_th,
            bk1_u2_t, u2_tm, u2_th,
            bk2_e19_t, e19_tm, e19_th,
            bk2_u2_t, u2_tm, u2_th,
            kcnl_t,
            irk_t,
        ]),
        1e-4,
    )
    return target, tau


def slo2_free_steady_state(voltage_mV: Array, slo2: Slo2FreeParams) -> Array:
    return jax.nn.sigmoid((voltage_mV - slo2.v_half_mV) / slo2.slope_mV)


def ionic_currents_ghk(
    state: Slo2GhkState,
    params: SingleCompartmentParams,
    slo2: Slo2FreeParams,
    ca_out_mM: float | Array = DEFAULT_CA_OUT_MM,
) -> tuple[Array, Array]:
    """Return (base 17 outward currents using GHK Ca2+, scalar SLO2_FREE outward current)."""

    v, x = state.base.voltage_mV, state.base.gates
    g = params.conductances_nS
    k = v - params.potassium_reversal_mV
    ca = ghk_ca_driving_mV(v, state.base.calcium_uM, ca_out_mM)
    currents = jnp.zeros((len(CHANNEL_NAMES),), dtype=v.dtype)
    currents = currents.at[0].set(g[0] * x[0] ** 3 * (0.7 * x[1] + 0.3 * x[2]) * k)
    currents = currents.at[1].set(g[1] * x[3] * x[4] * k)
    currents = currents.at[2].set(g[2] * x[5] * x[6] * k)
    currents = currents.at[3].set(g[3] * x[7] * k)
    currents = currents.at[4].set(g[4] * (0.33 * x[8] + 0.36 * x[9] + 0.39 * x[10]) * k)
    currents = currents.at[5].set(g[5] * (0.3 * x[11] + 0.7 * x[12]) * x[13] * x[14] * k)
    currents = currents.at[6].set(g[6] * x[15] * x[16] * ca)
    currents = currents.at[7].set(g[7] * x[17] * x[18] * ca)
    currents = currents.at[8].set(g[8] * x[19] ** 2 * x[20] * ca)
    currents = currents.at[9].set(g[9] * x[21] * x[23] * k)
    currents = currents.at[10].set(g[10] * x[24] * x[26] * k)
    currents = currents.at[11].set(g[11] * x[27] * x[29] * k)
    currents = currents.at[12].set(g[12] * x[30] * x[32] * k)
    currents = currents.at[13].set(g[13] * x[33] * k)
    currents = currents.at[14].set(g[14] * (v - params.sodium_reversal_mV))
    currents = currents.at[15].set(g[15] * x[34] * k)
    currents = currents.at[16].set(g[16] * (v - params.leak_reversal_mV))
    i_slo2 = slo2.g_nS * state.slo2_free * k
    return currents, i_slo2


def initial_slo2_ghk_state(
    voltage_mV: float | Array,
    params: SingleCompartmentParams,
    slo2: Slo2FreeParams,
    kinetics: KineticTweaks | None = None,
    ca_out_mM: float | Array = DEFAULT_CA_OUT_MM,
) -> Slo2GhkState:
    voltage = jnp.asarray(voltage_mV, dtype=params.capacitance_pF.dtype)
    calcium = jnp.asarray(params.calcium_equilibrium_uM, dtype=voltage.dtype)
    gates = jnp.zeros((GATE_COUNT,), dtype=voltage.dtype)
    target, _ = _gate_targets_and_taus_ghk(voltage, calcium, gates, kinetics, ca_out_mM)
    target, _ = _gate_targets_and_taus_ghk(voltage, calcium, target, kinetics, ca_out_mM)
    return Slo2GhkState(SingleCompartmentState(voltage, target, calcium), slo2_free_steady_state(voltage, slo2))


def slo2_ghk_rhs(time: Array, state: Slo2GhkState, args) -> Slo2GhkState:
    del time
    params, slo2, injected_current_pA, kinetics, ca_out_mM = args
    currents, i_slo2 = ionic_currents_ghk(state, params, slo2, ca_out_mM)
    target, tau = _gate_targets_and_taus_ghk(state.base.voltage_mV, state.base.calcium_uM, state.base.gates, kinetics, ca_out_mM)
    calcium_current = currents[6] + currents[7] + currents[8]
    calcium_influx = jnp.where(
        calcium_current < 0.0,
        -params.free_calcium_fraction * calcium_current * 1e6 / (2.0 * 96485.0 * params.cell_volume_um3),
        0.0,
    )
    d_base = SingleCompartmentState(
        (injected_current_pA - jnp.sum(currents) - i_slo2) / params.capacitance_pF,
        (target - state.base.gates) / tau,
        calcium_influx - (state.base.calcium_uM - params.calcium_equilibrium_uM) / params.calcium_removal_ms,
    )
    d_slo2 = (slo2_free_steady_state(state.base.voltage_mV, slo2) - state.slo2_free) / jnp.maximum(slo2.tau_ms, 1e-4)
    return Slo2GhkState(d_base, d_slo2)


def _clamped_slo2_ghk_rhs(time: Array, state: Slo2GhkState, args) -> Slo2GhkState:
    d = slo2_ghk_rhs(time, state, args)
    return Slo2GhkState(SingleCompartmentState(jnp.zeros_like(d.base.voltage_mV), d.base.gates, d.base.calcium_uM), d.slo2_free)


def settle_rest_slo2_ghk(
    params: SingleCompartmentParams,
    slo2: Slo2FreeParams,
    kinetics: KineticTweaks | None = None,
    *,
    v0_mV: float = -60.0,
    duration_ms: float = 3000.0,
    ca_out_mM: float = DEFAULT_CA_OUT_MM,
    initial_step_ms: float = 0.05,
) -> Array:
    """Integrate 0 pA current clamp for ``duration_ms`` and return final resting voltage (mV)."""

    y0 = initial_slo2_ghk_state(v0_mV, params, slo2, kinetics, ca_out_mM)
    args = (params, slo2, jnp.asarray(0.0, dtype=y0.base.voltage_mV.dtype), kinetics, jnp.asarray(ca_out_mM, dtype=y0.base.voltage_mV.dtype))
    sol = diffrax.diffeqsolve(
        diffrax.ODETerm(slo2_ghk_rhs),
        diffrax.Kvaerno5(),
        t0=0.0,
        t1=duration_ms,
        dt0=initial_step_ms,
        y0=y0,
        args=args,
        saveat=diffrax.SaveAt(t1=True),
        stepsize_controller=diffrax.PIDController(rtol=1e-6, atol=1e-7),
        max_steps=100_000,
    )
    return sol.ys.base.voltage_mV[0]


def clamp_step_current_density_slo2_ghk(
    params: SingleCompartmentParams,
    slo2: Slo2FreeParams,
    kinetics: KineticTweaks | None,
    v_hold_mV: float,
    v_step_mV: float,
    *,
    hold_ms: float = 300.0,
    step_ms: float = 1200.0,
    window_ms: float = 100.0,
    n_samples: int = 10,
    ca_out_mM: float = DEFAULT_CA_OUT_MM,
    initial_step_ms: float = 0.05,
) -> Array:
    """Mean outward current density (pA/pF) over the last ``window_ms`` of a voltage-clamp step."""

    y0 = initial_slo2_ghk_state(v_hold_mV, params, slo2, kinetics, ca_out_mM)
    dtype = y0.base.voltage_mV.dtype
    args = (params, slo2, jnp.asarray(0.0, dtype=dtype), kinetics, jnp.asarray(ca_out_mM, dtype=dtype))
    sol_hold = diffrax.diffeqsolve(
        diffrax.ODETerm(_clamped_slo2_ghk_rhs),
        diffrax.Kvaerno5(),
        t0=0.0,
        t1=hold_ms,
        dt0=initial_step_ms,
        y0=y0,
        args=args,
        saveat=diffrax.SaveAt(t1=True),
        stepsize_controller=diffrax.PIDController(rtol=1e-6, atol=1e-7),
        max_steps=100_000,
    )
    held = jax.tree.map(lambda a: a[0], sol_hold.ys)
    step_y0 = Slo2GhkState(
        SingleCompartmentState(jnp.asarray(v_step_mV, dtype=dtype), held.base.gates, held.base.calcium_uM),
        held.slo2_free,
    )
    sample_ts = jnp.linspace(step_ms - window_ms + window_ms / n_samples, step_ms, n_samples)
    sol_step = diffrax.diffeqsolve(
        diffrax.ODETerm(_clamped_slo2_ghk_rhs),
        diffrax.Kvaerno5(),
        t0=0.0,
        t1=step_ms,
        dt0=initial_step_ms,
        y0=step_y0,
        args=args,
        saveat=diffrax.SaveAt(ts=sample_ts),
        stepsize_controller=diffrax.PIDController(rtol=1e-6, atol=1e-7),
        max_steps=100_000,
    )

    def _cur(st):
        c, i_s = ionic_currents_ghk(st, params, slo2, ca_out_mM)
        return (jnp.sum(c) + i_s) / params.capacitance_pF

    return jnp.mean(jax.vmap(_cur)(sol_step.ys))


def integrate_slo2_ghk(
    state: Slo2GhkState,
    params: SingleCompartmentParams,
    slo2: Slo2FreeParams,
    injected_current_pA: float | Array,
    duration_ms: float,
    kinetics: KineticTweaks | None = None,
    *,
    ca_out_mM: float = DEFAULT_CA_OUT_MM,
    initial_step_ms: float = 0.05,
) -> Slo2GhkState:
    """Integrate a constant-current interval and return the final Slo2GhkState."""

    dtype = state.base.voltage_mV.dtype
    args = (params, slo2, jnp.asarray(injected_current_pA, dtype=dtype), kinetics, jnp.asarray(ca_out_mM, dtype=dtype))
    sol = diffrax.diffeqsolve(
        diffrax.ODETerm(slo2_ghk_rhs),
        diffrax.Kvaerno5(),
        t0=0.0,
        t1=duration_ms,
        dt0=initial_step_ms,
        y0=state,
        args=args,
        saveat=diffrax.SaveAt(t1=True),
        stepsize_controller=diffrax.PIDController(rtol=1e-6, atol=1e-7),
        max_steps=100_000,
    )
    return jax.tree.map(lambda a: a[0], sol.ys)


def voltage_clamp_iv_summary_slo2_ghk(
    params: SingleCompartmentParams,
    slo2: Slo2FreeParams,
    kinetics: KineticTweaks | None,
    v_hold_mV: float,
    v_steps_mV: Array,
    *,
    hold_ms: float = 300.0,
    step_ms: float = 1200.0,
    ca_out_mM: float = DEFAULT_CA_OUT_MM,
    initial_step_ms: float = 0.05,
) -> tuple[Array, Array]:
    """Return baseline-subtracted (early_peak_pA [5..50 ms], late_mean_pA [1100..1200 ms]) over v_steps_mV."""

    y0 = initial_slo2_ghk_state(v_hold_mV, params, slo2, kinetics, ca_out_mM)
    dtype = y0.base.voltage_mV.dtype
    args = (params, slo2, jnp.asarray(0.0, dtype=dtype), kinetics, jnp.asarray(ca_out_mM, dtype=dtype))
    sol_hold = diffrax.diffeqsolve(
        diffrax.ODETerm(_clamped_slo2_ghk_rhs),
        diffrax.Kvaerno5(),
        t0=0.0,
        t1=hold_ms,
        dt0=initial_step_ms,
        y0=y0,
        args=args,
        saveat=diffrax.SaveAt(t1=True),
        stepsize_controller=diffrax.PIDController(rtol=1e-6, atol=1e-7),
        max_steps=100_000,
    )
    held = jax.tree.map(lambda a: a[0], sol_hold.ys)
    c_hold, i_hold_s = ionic_currents_ghk(held, params, slo2, ca_out_mM)
    i_hold_pA = jnp.sum(c_hold) + i_hold_s

    ts_early = jnp.linspace(5.0, 50.0, 10)
    ts_late = jnp.linspace(1100.0, step_ms, 6)
    ts_all = jnp.concatenate([ts_early, ts_late])

    def _one_step(v_step):
        step_y0 = Slo2GhkState(
            SingleCompartmentState(jnp.asarray(v_step, dtype=dtype), held.base.gates, held.base.calcium_uM),
            held.slo2_free,
        )
        sol = diffrax.diffeqsolve(
            diffrax.ODETerm(_clamped_slo2_ghk_rhs),
            diffrax.Kvaerno5(),
            t0=0.0,
            t1=step_ms,
            dt0=initial_step_ms,
            y0=step_y0,
            args=args,
            saveat=diffrax.SaveAt(ts=ts_all),
            stepsize_controller=diffrax.PIDController(rtol=1e-6, atol=1e-7),
            max_steps=100_000,
        )

        def _cur_pA(st):
            c, i_s = ionic_currents_ghk(st, params, slo2, ca_out_mM)
            return jnp.sum(c) + i_s - i_hold_pA

        vals = jax.vmap(_cur_pA)(sol.ys)
        return jnp.max(vals[:10]), jnp.mean(vals[10:])

    return jax.vmap(_one_step)(jnp.asarray(v_steps_mV, dtype=dtype))


def current_clamp_iv_summary_slo2_ghk(
    params: SingleCompartmentParams,
    slo2: Slo2FreeParams,
    kinetics: KineticTweaks | None,
    currents_pA: Array,
    *,
    v0_mV: float = -30.0,
    settle_ms: float = 2000.0,
    step_ms: float = 5000.0,
    ca_out_mM: float = 2.0,
    initial_step_ms: float = 0.05,
) -> tuple[Array, Array]:
    """Settle at 0 pA then return (early_mean_mV [200..500 ms], late_mean_mV [4000..4900 ms]) over currents_pA."""

    y0 = initial_slo2_ghk_state(v0_mV, params, slo2, kinetics, ca_out_mM)
    rest_st = integrate_slo2_ghk(y0, params, slo2, 0.0, settle_ms, kinetics, ca_out_mM=ca_out_mM, initial_step_ms=initial_step_ms)
    dtype = rest_st.base.voltage_mV.dtype
    ts_early = jnp.linspace(200.0, 500.0, 7)
    ts_late = jnp.linspace(4000.0, 4900.0, 7)
    ts_all = jnp.concatenate([ts_early, ts_late])

    def _one_cur(cur):
        args = (params, slo2, jnp.asarray(cur, dtype=dtype), kinetics, jnp.asarray(ca_out_mM, dtype=dtype))
        sol = diffrax.diffeqsolve(
            diffrax.ODETerm(slo2_ghk_rhs),
            diffrax.Kvaerno5(),
            t0=0.0,
            t1=step_ms,
            dt0=initial_step_ms,
            y0=rest_st,
            args=args,
            saveat=diffrax.SaveAt(ts=ts_all),
            stepsize_controller=diffrax.PIDController(rtol=1e-6, atol=1e-7),
            max_steps=100_000,
        )
        vs = sol.ys.base.voltage_mV
        return jnp.mean(vs[:7]), jnp.mean(vs[7:])

    return jax.vmap(_one_cur)(jnp.asarray(currents_pA, dtype=dtype))

