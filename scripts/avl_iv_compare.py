"""Compare model and recorded AVL whole-cell currents (hold -60 mV, 500 ms steps)."""

import os
import sys

import numpy as np
from scipy.integrate import solve_ivp

sys.path.insert(0, "/Users/carsonc/github/r-elegans/scripts")
import avl_hh_model as m

ROOT = os.path.expanduser("~/OneDrive/r-elegans/raw/physiology/ephys_papers_v1/jiang2022_mendeley/data/Fig_3/Fig 3a")


def recorded(strain="WT"):
    lines = open(f"{ROOT}/Fig 3a {strain}.txt", errors="replace").read().splitlines()[3:]
    arr = np.array([[float(x) if x else np.nan for x in ln.split("\t")] for ln in lines if ln.strip()])
    return arr[:, 0], arr[:, 1:] * 1e12  # s, pA (columns are -120 .. +70 mV in 10 mV steps)


def step_window(t, I):
    """Find the 500 ms step in the largest-step trace from the current change at its onset."""
    big = I[:, -1]
    base = np.nanmedian(big[: int(0.05 * len(big))])
    idx = np.where(np.abs(big - base) > 5 * np.nanstd(big[: int(0.05 * len(big))]) + 20)[0]
    return t[idx[0]], t[idx[0]] + 0.5


def model_current(p, Vstep, hold=-60.0, pre_ms=3000.0, dur_ms=500.0):
    """Total membrane current (outward positive, pA) at the end of a voltage step, gates integrated at fixed V."""
    def gates_rhs(t, g, V):
        y = np.concatenate([[V], g])
        d = np.array(m._rhs(t, y, lambda tt: 0.0, p))
        return d[1:]

    g0 = [0.0] * 12 + [1.0, 0.0, 0.0, 0.0]
    s = solve_ivp(gates_rhs, (0, pre_ms), g0, args=(hold,), method="LSODA", rtol=1e-6, atol=1e-9)
    s2 = solve_ivp(gates_rhs, (0, dur_ms), s.y[:, -1], args=(Vstep,), method="LSODA", rtol=1e-6, atol=1e-9, t_eval=[dur_ms - 25.0, dur_ms])
    g = s2.y[:, -1]
    mU, hU, mE, hE, mC, hC, mS, hf, hs, mf, mm, ms, C1, C2, C3, O = g
    V = Vstep
    comp = {
        "UNC2": p["g_UNC2"] * mU**2 * hU * (V - p["v_Ca"]),
        "EGL19": p["g_EGL19"] * mE * hE * (V - p["v_Ca"]),
        "CCA1": p["g_CCA1"] * mC**2 * hC * (V - p["v_Ca"]),
        "SHL1": p["g_SHL1"] * mS**3 * (0.7 * hf + 0.3 * hs) * (V - p["v_K"]),
        "EGL36": p["g_EGL36"] * (0.31 * mf + 0.36 * mm + 0.39 * ms) * (V - p["v_K"]),
        "EXP2": p["g_EXP2"] * O * (V - p["v_K"]),
        "NCA": p["g_NCA"] * (V - p["v_Na"]),
        "leak": p["g_L"] * (V - p["v_L"]),
    }
    return comp


if __name__ == "__main__":
    t, I = recorded("WT")
    t0, t1 = step_window(t, I)
    print("step window (s)", round(t0, 3), round(t1, 3), "n traces", I.shape[1])
    p = m.load_params("wt")
    Vs = np.arange(-120, 80, 10)
    pre = (t > t0 - 0.05) & (t < t0 - 0.005)
    end = (t > t1 - 0.05) & (t < t1 - 0.005)
    print("V   recorded_end(pA) recorded_base(pA)   model_total  K_total  Ca_total  EXP2  EGL36  SHL1")
    for j, V in enumerate(Vs):
        rec = float(np.nanmean(I[end, j]) - np.nanmean(I[pre, j]))
        c = model_current(p, float(V))
        tot = sum(c.values())
        K = c["SHL1"] + c["EGL36"] + c["EXP2"]
        Ca = c["UNC2"] + c["EGL19"] + c["CCA1"]
        print(f"{V:4d} {rec:10.1f} {float(np.nanmean(I[pre, j])):10.1f}   {tot:9.1f} {K:8.1f} {Ca:8.1f} {c['EXP2']:7.1f} {c['EGL36']:7.1f} {c['SHL1']:7.1f}")
