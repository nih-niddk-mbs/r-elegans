"""Python port of the Jiang 2022 AVL Hodgkin-Huxley model (MATLAB original: github.com/taolab302/AVL-Modeling).

Units: ms, mV, pF, nS, pA. Parameters are read from the original AVLParameters.m so no number is retyped.
"""

import os
import re

import numpy as np
from scipy.integrate import solve_ivp

MATLAB_DIR = os.path.expanduser("~/OneDrive/r-elegans/raw/physiology/jiang2022_avl_modeling/base")


def load_params(strain="wt"):
    src = open(f"{MATLAB_DIR}/AVLParameters.m").read()
    blocks = re.split(r"\n(?:else)?if strcmp\(strain, '", src)
    for b in blocks[1:]:
        name, body = b.split("')", 1)
        if name == strain:
            body = body.split("\nelseif")[0].split("\nend")[0]
            pairs = re.findall(r"'(\w+)',\s*([-+0-9.eE*/()]+?)(?=[,\s.]*(?:\.\.\.|\)|,\s*'|$))", body.replace("...", " "))
            params = {}
            for k, v in pairs:
                params[k] = float(eval(v.rstrip(",.")))  # numeric expressions such as 4*1.35 only
            return params
    raise KeyError(strain)


def _rhs(t, y, I_of_t, p):
    V, mU, hU, mE, hE, mC, hC, mS, hfS, hsS, mf, mm, ms, C1, C2, C3, O = y
    Iex = I_of_t(t)
    I_i = 1 - C1 - C2 - C3 - O
    dV = (
        Iex
        - p["g_UNC2"] * mU**2 * hU * (V - p["v_Ca"])
        - p["g_EGL19"] * mE * hE * (V - p["v_Ca"])
        - p["g_CCA1"] * mC**2 * hC * (V - p["v_Ca"])
        - p["g_SHL1"] * mS**3 * (0.7 * hfS + 0.3 * hsS) * (V - p["v_K"])
        - p["g_EGL36"] * (0.31 * mf + 0.36 * mm + 0.39 * ms) * (V - p["v_K"])
        - p["g_EXP2"] * O * (V - p["v_K"])
        - p["g_NCA"] * (V - p["v_Na"])
        - p["g_L"] * (V - p["v_L"])
    ) / p["C"]
    # UNC-2
    ma = p["m_a"] * (V - p["m_b"]) / (1 - np.exp(-(V - p["m_b"]) / p["m_c"]))
    mb = p["m_d"] * np.exp(-(V - p["m_e"]) / p["m_f"])
    ha = p["h_a"] * np.exp(-(V - p["h_b"]) / p["h_c"])
    hb = p["h_d"] / (1 + np.exp(-(V - p["h_e"]) / p["h_f"]))
    dmU = ma * (1 - mU) - mb * mU
    dhU = ha * (1 - hU) - hb * hU
    # EGL-19
    tmE = p["s_1"] * np.exp(-(((V - p["s_2"]) / p["s_3"]) ** 2)) + p["s_4"] * np.exp(-(((V - p["s_5"]) / p["s_6"]) ** 2)) + p["s_7"]
    thE = p["s_8"] * (p["s_9"] / (1 + np.exp((V - p["s_10"]) / p["s_11"])) + p["s_12"] / (1 + np.exp((V - p["s_13"]) / p["s_14"])) + p["s_15"])
    mEi = 1 / (1 + np.exp(-(V - p["q_1"]) / p["q_2"]))
    hEi = (p["q_3"] / (1 + np.exp(-(V - p["q_4"]) / p["q_5"])) + p["q_6"]) * (p["q_7"] / (1 + np.exp((V - p["q_8"]) / p["q_9"])) + p["q_10"])
    dmE, dhE = (mEi - mE) / tmE, (hEi - hE) / thE
    # CCA-1
    mCi = 1 / (1 + np.exp(-(V - p["c_1"]) / p["c_2"]))
    hCi = 1 / (1 + np.exp((V - p["d_1"]) / p["d_2"]))
    tmC = p["c_3"] / (1 + np.exp(-(V - p["c_4"]) / p["c_5"])) + p["c_6"]
    thC = p["d_3"] / (1 + np.exp((V - p["d_4"]) / p["d_5"])) + p["d_6"]
    dmC, dhC = (mCi - mC) / tmC, (hCi - hC) / thC
    # SHL-1
    tmS = p["a_m"] / (np.exp(-(V - p["b_m"]) / p["c_m"]) + np.exp((V - p["d_m"]) / p["e_m"])) + p["f_m"]
    thf = p["a_hf"] / (1 + np.exp((V - p["b_hf"]) / p["c_hf"])) + p["d_hf"]
    ths = p["a_hs"] / (1 + np.exp((V - p["b_hs"]) / p["c_hs"])) + p["d_hs"]
    mSi = 1 / (1 + np.exp(-(V - p["v_1"]) / p["v_2"]))
    hSi = 1 / (1 + np.exp((V - p["v_3"]) / p["v_4"]))
    dmS, dhf, dhs = (mSi - mS) / tmS, (hSi - hfS) / thf, (hSi - hsS) / ths
    # EGL-36
    mFi = 1 / (1 + np.exp(-(V - p["e_1"]) / p["e_2"]))
    dmf, dmm, dms = (mFi - mf) / p["t_f"], (mFi - mm) / p["t_m"], (mFi - ms) / p["t_s"]
    # EXP-2
    a1, b1 = p["p_1"] * np.exp(p["p_2"] * V), p["p_3"] * np.exp(-p["p_4"] * V)
    a2, b2 = p["p_7"] * np.exp(p["p_8"] * V), p["p_9"] * np.exp(-p["p_10"] * V)
    ai, bi = p["p_11"] * np.exp(p["p_12"] * V), p["p_13"] * np.exp(-p["p_14"] * V)
    ai2 = p["p_15"] * np.exp(p["p_16"] * V)
    psi = b2 * bi * ai2 / (a2 * ai)
    Kf, Kb = p["p_5"], p["p_6"]
    dC1 = b1 * C2 - a1 * C1
    dC2 = a1 * C1 + Kb * C3 - (b1 + Kf) * C2
    dC3 = Kf * C2 + psi * I_i + b2 * O - (Kb + ai2 + a2) * C3
    dO = bi * I_i + a2 * C3 - (b2 + ai) * O
    return [dV, dmU, dhU, dmE, dhE, dmC, dhC, dmS, dhf, dhs, dmf, dmm, dms, dC1, dC2, dC3, dO]


def current_clamp(strain="wt", I_pA=10.0, blank_ms=10000.0, step_ms=5000.0, post_ms=2000.0, params=None, dt_out=0.1):
    p = params or load_params(strain)
    t_end = blank_ms + step_ms + post_ms
    I_of_t = lambda t: I_pA if blank_ms <= t < blank_ms + step_ms else 0.0
    y0 = [-60.0] + [0.0] * 12 + [1.0, 0.0, 0.0, 0.0]
    ts = np.arange(0, t_end, dt_out)
    # integrate piecewise so the step edges are exact
    segs, y = [], y0
    for a, b in [(0, blank_ms), (blank_ms, blank_ms + step_ms), (blank_ms + step_ms, t_end)]:
        tt = ts[(ts >= a) & (ts <= b)]
        sol = solve_ivp(_rhs, (a, b), y, t_eval=tt, args=(I_of_t if a != blank_ms + 0.0 else I_of_t, p), method="LSODA", rtol=1e-6, atol=1e-8)
        segs.append(sol)
        y = sol.y[:, -1]
    t = np.concatenate([segs[0].t] + [s.t[1:] for s in segs[1:]])
    V = np.concatenate([segs[0].y[0]] + [s.y[0][1:] for s in segs[1:]])
    return t, V


def spike_features(t, V, blank_ms=10000.0, step_ms=5000.0):
    """Rest, positive spike (threshold, peak, half width) and the following negative spike in a current-clamp run."""
    rest = float(np.mean(V[(t > blank_ms - 500) & (t < blank_ms)]))
    m = (t >= blank_ms) & (t < blank_ms + step_ms)
    tt, vv = t[m], V[m]
    dv = np.gradient(vv, tt)
    pk = int(np.argmax(vv))
    if pk < 10 or vv[pk] - rest < 10:
        return {"rest_mV": round(rest, 2), "spike": False, "max_V_mV": round(float(vv[pk]), 2)}
    imax = int(np.argmax(dv[: pk + 1]))
    i0 = imax
    while i0 > 0 and dv[i0] > 0.2 * dv[imax]:  # spike onset: upstroke rate falls below 20 percent of its maximum
        i0 -= 1
    thr = float(vv[i0])
    amp = float(vv[pk] - rest)
    half = thr + 0.5 * (vv[pk] - thr)
    up = i0 + int(np.argmax(vv[i0:] >= half))
    dn_rel = np.where(vv[pk:] < half)[0]
    width = float(tt[pk + dn_rel[0]] - tt[up]) if len(dn_rel) else float("nan")
    ahp = float(vv[pk:].min())
    return {"rest_mV": round(rest, 2), "spike": True, "threshold_mV": round(thr, 2), "peak_V_mV": round(float(vv[pk]), 2), "peak_above_rest_mV": round(amp, 2), "half_width_ms": round(width, 1), "trough_after_mV": round(ahp, 2)}


if __name__ == "__main__":
    import json
    out = {}
    for strain, I in [("wt", 10.0), ("exp-2(lf)", 8.0), ("exp-2(gf)", 12.0), ("shl-1", 8.0)]:
        t, V = current_clamp(strain, I)
        out[strain] = spike_features(t, V)
        print(strain, I, "pA", out[strain], flush=True)
