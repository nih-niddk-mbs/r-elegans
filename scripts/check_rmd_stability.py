"""Stability and pulse-protocol check of fitted RMD candidates (up-state persistence, pulse dependence, reset).

For each candidate from a fit file: rest 3 s; for each (amplitude, duration) pulse, hold at 0 pA for HOLD_MS and record V at
1.5 s and at the end; then a -10 pA, 200 ms reset and V after 1.5 s at 0 pA. A candidate is "persistent" for a pulse if the
end-of-hold V stays above -25 mV and the reset returns it below -55 mV.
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

AMPS = [3.0, 10.0, 30.0]
DURS = [50.0, 200.0]
HOLD_MS = 5000.0


def check(args):
    sample, use_kinetics = args
    if not hasattr(fnc, "_adv"):
        fnc._init()
    mod, jnp, pri = fnc.mod, fnc.jnp, fnc.pri_mod
    p = fnc._params(sample)
    if use_kinetics:
        sh, sl, ta = pri.kinetics_arrays(sample, mod.KINETIC_FAMILIES)
        kin = mod.KineticTweaks(jnp.asarray(sh), jnp.asarray(sl), jnp.asarray(ta))
    else:
        kin = mod.neutral_kinetics()

    def run(state, cur, dur, chunk):
        for _ in range(int(dur / chunk)):
            state = fnc._adv(state, p, cur, chunk, kin)
        return state

    s = mod.initial_single_compartment_state(-60.0, p)
    s = run(s, 0.0, 3000.0, 50.0)
    out = {"rest": float(s.voltage_mV), "pulses": {}}
    for a in AMPS:
        for d in DURS:
            u = run(s, a, d, 10.0)
            u = run(u, 0.0, 1500.0, 50.0)
            v15 = float(u.voltage_mV)
            u = run(u, 0.0, HOLD_MS - 1500.0, 50.0)
            vend = float(u.voltage_mV)
            r = run(u, -10.0, 200.0, 10.0)
            r = run(r, 0.0, 1500.0, 50.0)
            out["pulses"][f"{a:g}pA_{d:g}ms"] = {"v1500": v15, "vend": vend, "reset": float(r.voltage_mV)}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fit", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=10)
    a = ap.parse_args()
    d = json.load(open(a.fit))
    names, kinds, centers, sds = d["names"], d["kinds"], d["centers"], d["sds"]
    import r_elegans.brain.ephys_priors as pm

    center, ev = pm.center_from_preset(d["cls"])
    base = {p.name: p.center for p in pm.build_priors(center, ev)}
    sel = []
    for c in d["candidates"]:
        r = c["response"]
        if r is None:
            continue
        if abs(r["rest"] + 73) < 5 and -25 < r["up"] < 0 and abs(r["down"] + 73) < 8:
            sample = dict(base)
            for zi, n, k, cc, sd in zip(c["z"], names, kinds, centers, sds):
                sample[n] = cc + zi * sd if k == "normal" else cc * math.exp(zi * sd)
            sel.append((sample, d["kinetics"]))
    print(f"{len(sel)} candidates", flush=True)
    t0 = time.time()
    ctx = mp.get_context("spawn")
    res = []
    with ctx.Pool(a.workers) as pool:
        for i, r in enumerate(pool.imap(check, sel)):
            res.append(r)
            print(f"{i + 1}/{len(sel)} t {time.time() - t0:.0f}s", flush=True)
    json.dump({"fit": a.fit, "amps": AMPS, "durs": DURS, "hold_ms": HOLD_MS, "results": res}, open(a.out, "w"))


if __name__ == "__main__":
    main()
