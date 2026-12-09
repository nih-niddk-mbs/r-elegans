"""AVL current-series features and loss, one extractor for recorded sweeps and simulated sweeps (Jiang 2022).

Protocol read from the recordings (Fig 1a/1b left, 10 sweeps, 11 s): -10 pA test pulse 300 to about 520 ms (input resistance),
step from 1000 to 6000 ms, amplitude increasing by sweep (amplitudes are not in the files). Jiang Methods: features were
measured by hand on the largest-amplitude spike, so threshold is not an algorithmic quantity and is not used here.

Features (identical for data and simulation):
  rest   mean V, 5 to 250 ms
  rin    (mean V over 440 to 500 ms - rest) / -10 pA   (test-pulse steady state)
  peak   max V during the step; a spike requires peak >= 0 mV
  width  time between the first rise above and the first fall below (base + peak)/2 around the peak
  ahp    min V in the 1500 ms after the peak, inside the step
Loss (squared z against the Jiang wild-type population mean and sd; rin reported, not scored, n=2 cells):
  rest, peak, width, ahp. A sweep without a spike scores rest and a peak term from its max V; width and ahp are scored as 0 z
  with a fixed penalty NOSPIKE_PENALTY added, so the loss is finite and compares across sweeps.
"""

import os
import sys

import numpy as np

STEP_ON, STEP_OFF = 1000.0, 6000.0
TARGET = {"rest": (-45.75, 4.56), "peak": (9.81, 3.44), "width": (394.25, 164.81), "ahp": (-64.83, 4.92)}
NOSPIKE_PENALTY = 16.0


def sweep_features(t, V, step_on=STEP_ON, step_off=STEP_OFF, with_rin=True):
    t, V = np.asarray(t, float), np.asarray(V, float)
    rest = float(np.mean(V[(t > 5) & (t < 250)]))
    rin = float((np.mean(V[(t > 440) & (t < 500)]) - rest) / -10.0) if with_rin else None
    m = (t >= step_on) & (t < step_off)
    tt, vv = t[m], V[m]
    k = int(np.argmax(vv))
    out = {"rest": rest, "rin": rin, "peak": float(vv[k]), "spike": bool(vv[k] >= 0.0), "width": None, "ahp": None, "t_peak": float(tt[k])}
    if out["spike"]:
        half = rest + 0.5 * (vv[k] - rest)
        up = np.where(vv[: k + 1] > half)[0]
        dn = np.where(vv[k:] < half)[0]
        if len(up) and len(dn):
            out["width"] = float(tt[k + dn[0]] - tt[up[0]])
        after = (tt >= tt[k]) & (tt <= tt[k] + 1500.0)
        out["ahp"] = float(np.min(vv[after]))
    return out


def chi2(f, scale=1.0, target=None):
    """Squared z over rest, peak, width, ahp; sd multiplied by scale; target defaults to the AVL wild-type table."""
    tgt = TARGET if target is None else target
    z = lambda key, x: ((x - tgt[key][0]) / (tgt[key][1] * scale)) ** 2
    s = z("rest", f["rest"]) + z("peak", f["peak"])
    if not f["spike"] or f["width"] is None or f["ahp"] is None:
        return s + NOSPIKE_PENALTY
    return s + z("width", f["width"]) + z("ahp", f["ahp"])


def load_sweeps(name):
    root = os.path.expanduser("~/OneDrive/r-elegans/raw/physiology/ephys_papers_v1/jiang2022_mendeley/data/Fig_1")
    lines = open(f"{root}/{name}", errors="replace").read().splitlines()
    rows = np.array([[float(x) if x.strip() else np.nan for x in ln.split("\t")] for ln in lines[3:] if ln.strip()])
    return rows[:, 0] * 1000.0, rows[:, 1:] * 1000.0


def sim_port(I_step, params):
    """Jiang port (scripts/avl_hh_model.py) with the recorded protocol; returns t (ms), V (mV)."""
    from scipy.integrate import solve_ivp

    import avl_hh_model as m

    def I_of_t(t):
        if 300.0 <= t < 520.0:
            return -10.0
        if STEP_ON <= t < STEP_OFF:
            return I_step
        return 0.0

    y = [-60.0] + [0.0] * 12 + [1.0, 0.0, 0.0, 0.0]
    # settle 3 s at 0 pA before the sweep so gates start near steady state
    s0 = solve_ivp(m._rhs, (-3000.0, 0.0), y, args=(lambda t: 0.0, params), method="LSODA", rtol=1e-6, atol=1e-8)
    y = s0.y[:, -1]
    T, V = [], []
    for a, b in [(0, 300), (300, 520), (520, STEP_ON), (STEP_ON, STEP_OFF), (STEP_OFF, 7000)]:
        tt = np.arange(a, b, 0.4)
        sol = solve_ivp(m._rhs, (a, b), y, t_eval=tt, args=(I_of_t, params), method="LSODA", rtol=1e-6, atol=1e-8)
        T.append(sol.t)
        V.append(sol.y[0])
        y = sol.y[:, -1]
    return np.concatenate(T), np.concatenate(V)


if __name__ == "__main__":
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import avl_hh_model as m

    print("=== (i) recorded sweeps")
    rheo = {}
    for name in ["Fig 1a left.txt", "Fig 1b left.txt"]:
        t, V = load_sweeps(name)
        print(name)
        fs = [sweep_features(t, V[:, c]) for c in range(V.shape[1])]
        for c, f in enumerate(fs):
            print(f"  sweep {c + 1:2d} rest {f['rest']:6.1f} rin {f['rin']:5.2f} peak {f['peak']:6.1f} spike {f['spike']!s:5} width {f['width']} ahp {f['ahp']}  chi2 {chi2(f):8.1f}")
        k = next(i for i, f in enumerate(fs) if f["spike"])
        rheo[name] = (k, fs[k])
        print(f"  rheobase sweep {k + 1}: chi2 (1x sd) {chi2(fs[k]):.2f}; chi2 (2x sd) {chi2(fs[k], 2.0):.2f}")
    print("=== (iii) Jiang port, wild type")
    p = m.load_params("wt")
    res = {}
    for I in [1, 2, 3, 4, 5, 6, 8, 10, 12, 15, 20]:
        t, V = sim_port(float(I), p)
        f = sweep_features(t, V)
        res[I] = f
        print(f"  I {I:2d} pA rest {f['rest']:6.1f} rin {f['rin']:5.2f} peak {f['peak']:6.1f} spike {f['spike']!s:5} width {f['width']} ahp {f['ahp']}  chi2 {chi2(f):8.1f}", flush=True)
