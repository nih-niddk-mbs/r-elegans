"""RMD ramp-response check (Mellem 2008): linear response from about -80 to -60 mV, then one regenerative event, no bursting.

Pre-registered rules, applied to each candidate and each ramp duration (the ramp rate in the paper is not in the text, so two are used):
  event      first time V exceeds -30 mV during the ramp (a regenerative event)
  solitary   exactly one upward crossing of -30 mV
  linear     R^2 >= 0.9 of V against injected current for the samples before the event with V < -60 mV (at least 10 samples)
A candidate passes a ramp if an event occurs at I <= RAMP_MAX_PA, it is solitary, and the pre-event response is linear.
"""

import argparse
import json
import math
import multiprocessing as mp
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import fit_neuron_class as fnc

RAMP_MAX_PA = 20.0
RAMP_S = [2.0, 10.0]
CHUNK_MS = 10.0
THR = -30.0


def ramp_metrics(I, V):
    I, V = np.asarray(I), np.asarray(V)
    up = np.where((V[1:] > THR) & (V[:-1] <= THR))[0]
    out = {"crossings": int(len(up)), "event_I_pA": None, "r2": None, "n_lin": 0, "slope_mV_per_pA": None, "v_end": float(V[-1])}
    if len(up):
        k = int(up[0]) + 1
        out["event_I_pA"] = float(I[k])
        m = (np.arange(len(V)) < k) & (V < -60.0)
        out["n_lin"] = int(m.sum())
        if m.sum() >= 10:
            a, b = np.polyfit(I[m], V[m], 1)
            res = V[m] - (a * I[m] + b)
            ss = float(np.sum((V[m] - V[m].mean()) ** 2))
            out["r2"] = float(1 - np.sum(res**2) / ss) if ss > 0 else None
            out["slope_mV_per_pA"] = float(a)
    return out


def passes(m):
    return bool(m["event_I_pA"] is not None and m["event_I_pA"] <= RAMP_MAX_PA and m["crossings"] == 1 and m["r2"] is not None and m["r2"] >= 0.9)


def positive_control():
    I = np.linspace(0, 20, 1000)
    V = -80 + 2.0 * I
    V = np.where(I >= 10, 20.0, V)
    a = ramp_metrics(I, V)
    assert passes(a) and abs(a["event_I_pA"] - 10.0) < 0.05 and a["crossings"] == 1, a
    V2 = -80 + 2.0 * I
    b = ramp_metrics(I, V2)
    assert b["event_I_pA"] is None and not passes(b), b
    V3 = np.where((I >= 8) & (I < 10), 20.0, np.where(I >= 12, 20.0, -80 + 1.0 * I))
    c = ramp_metrics(I, V3)
    assert c["crossings"] == 2 and not passes(c), c
    V4 = np.where(I >= 10, 20.0, -80 + 2.0 * I + 6.0 * np.sin(I * 3.0))
    d = ramp_metrics(I, V4)
    assert d["r2"] is not None and d["r2"] < 0.99, d
    print("positive control passed", a, flush=True)


def run_ramp(args):
    sample, use_kinetics = args
    if not hasattr(fnc, "_adv"):
        fnc._init()
    mod, jnp, pri = fnc.mod, fnc.jnp, fnc.pri_mod
    p = fnc._params(sample)
    sh, sl, ta = pri.kinetics_arrays(sample, mod.KINETIC_FAMILIES)
    kin = mod.KineticTweaks(jnp.asarray(sh), jnp.asarray(sl), jnp.asarray(ta))
    s = mod.initial_single_compartment_state(-60.0, p)
    for _ in range(60):
        s = fnc._adv(s, p, 0.0, 50.0, kin)
    out = {"rest": float(s.voltage_mV)}
    for T in RAMP_S:
        n = int(T * 1000.0 / CHUNK_MS)
        st, I, V = s, [], []
        for k in range(n):
            cur = RAMP_MAX_PA * (k + 0.5) / n
            st = fnc._adv(st, p, cur, CHUNK_MS, kin)
            I.append(cur)
            V.append(float(st.voltage_mV))
        out[f"{T:g}s"] = ramp_metrics(I, V)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fit", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=10)
    a = ap.parse_args()
    positive_control()
    d = json.load(open(a.fit))
    names, kinds, centers, sds = d["names"], d["kinds"], d["centers"], d["sds"]
    import r_elegans.brain.ephys_priors as pm

    center, ev = pm.center_from_preset(d["cls"])
    base = {p.name: p.center for p in pm.build_priors(center, ev)}
    sel = []
    for c in d["candidates"]:
        r = c["response"]
        if r and abs(r["rest"] + 73) < 5 and -25 < r["up"] < 0 and abs(r["down"] + 73) < 8:
            sample = dict(base)
            for zi, n, k, cc, sd in zip(c["z"], names, kinds, centers, sds):
                sample[n] = cc + zi * sd if k == "normal" else cc * math.exp(zi * sd)
            sel.append((sample, d["kinetics"]))
    print(f"{len(sel)} candidates", flush=True)
    t0 = time.time()
    res = []
    with mp.get_context("spawn").Pool(a.workers) as pool:
        for i, r in enumerate(pool.imap(run_ramp, sel)):
            res.append(r)
            print(f"{i + 1}/{len(sel)} t {time.time() - t0:.0f}s", flush=True)
    json.dump({"fit": a.fit, "ramp_s": RAMP_S, "ramp_max_pA": RAMP_MAX_PA, "results": res}, open(a.out, "w"))


if __name__ == "__main__":
    main()
