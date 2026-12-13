"""Fit AVL or DVB (Jiang 2022 classes) with EXP-2, kinetics free for live channels, rheobase-scan loss (CMA-ES in prior z space).

Per candidate: settle 3 s at 0 pA; scan step currents LADDER (ascending, 1 s at 0 pA then a 3 s step, 5 ms chunks) and stop at the
first sweep whose peak reaches 0 mV (the rheobase sweep); features by scripts/avl_features.py (validated on the recorded
sweeps and on the Jiang port); loss = chi-square of rest, peak, width, AHP against the class population mean and sd
(Mendeley feature tables) + 0.5 sum z^2 (prior). Input resistance from a -10 pA, 220 ms test pulse is reported, not scored.
Prior centers: Jiang 2022 conductances for the channels of the repo (SHL1, EGL36, EGL19, UNC2, CCA1, NCA, LEAK) plus EXP-2
(3.1 nS); channels with zero center stay at zero; scalar priors from ephys_priors_v1.json; kinetic tweaks only for the live
families plus EXP-2 shift and tau scale.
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
import avl_features as af
import fit_neuron_class as fnc
from fit_avl import avl_center

LADDER = [1.0, 2.0, 3.0, 4.0, 6.0, 8.0, 12.0, 18.0, 25.0]
STEP_ON, STEP_OFF = 1000.0, 4000.0
LIVE = ("SHL1", "EGL36", "EGL19", "UNC2", "CCA1")
HERE = os.path.dirname(os.path.abspath(__file__))
RULES = os.path.join(HERE, "..", "experiments", "ephys_priors_v1.json")
TARGETS = os.path.join(HERE, "..", "experiments", "jiang_targets_v1.json")


def class_targets(cls):
    rec = json.load(open(TARGETS))["classes"][cls]
    return {k: (rec[k]["mean"], rec[k]["sd"]) for k in ("rest", "peak", "width", "ahp")}


def _init():
    fnc._init()
    import jax

    import r_elegans.brain.single_compartment_exp2 as x2

    @jax.jit
    def adv(state, params, cur, dur, kin, g2, tw):
        return x2.integrate_exp2(state, params, cur, dur, g2, kinetics=kin, tweaks=tw)

    globals()["_adv2"] = adv
    globals()["x2"] = x2


def build_priors_exp2(float_all=False, shl1_absent=False):
    from r_elegans.brain.ephys_priors import Prior, build_priors

    rules = json.load(open(RULES))
    center, ev = avl_center()
    pri = build_priors(center, ev, float_absent=float_all)
    if float_all:
        out = [p for p in pri if p.kind != "fixed"]
    else:
        out = [p for p in pri if p.kind != "fixed" and (not p.name.startswith(("shift_", "slope_scale_", "tau_scale_")) or any(p.name.endswith(f"_{f}_mV") or p.name.endswith(f"_{f}") for f in LIVE))]
    e = rules["exp2_rules"]
    out.append(Prior("g_EXP2", "lognormal", float(e["conductance_center_nS"]), float(e["sd_ln_conductance"]), 4))
    out.append(Prior("shift_EXP2_mV", "normal", 0.0, float(e["midpoint_shift_sd_mV"]), 3))
    out.append(Prior("tau_scale_EXP2", "lognormal", 1.0, float(e["tau_scale_sd_ln"]), 2))
    if float_all:
        out.append(Prior("slope_scale_EXP2", "lognormal", 1.0, float(e["slope_scale_sd_ln"]), 1))
    base = {p.name: p.center for p in pri}
    if shl1_absent:
        out = [Prior("g_SHL1", "halfnormal", 0.0, float(center["conductances_nS"]["SHL1"]), 4) if p.name == "g_SHL1" else p for p in out]
        base["g_SHL1"] = 0.0
    base.update({"g_EXP2": float(e["conductance_center_nS"]), "shift_EXP2_mV": 0.0, "tau_scale_EXP2": 1.0, "slope_scale_EXP2": 1.0})
    return out, base


def simulate(sample, target):
    jnp, mod, pri = fnc.jnp, fnc.mod, fnc.pri_mod
    p = fnc._params(sample)
    sh, sl, ta = pri.kinetics_arrays(sample, mod.KINETIC_FAMILIES)
    kin = mod.KineticTweaks(jnp.asarray(sh), jnp.asarray(sl), jnp.asarray(ta))
    tw = x2.Exp2Tweaks(jnp.asarray(sample["shift_EXP2_mV"]), jnp.asarray(sample["tau_scale_EXP2"]), jnp.asarray(sample["slope_scale_EXP2"]))
    g2 = jnp.asarray(sample["g_EXP2"])
    s = x2.initial_exp2_state(-60.0, p, tw, kin)
    for _ in range(60):
        s = _adv2(s, p, 0.0, 50.0, kin, g2, tw)
    rest = float(s.base.voltage_mV)
    st, vs = s, []
    for _ in range(22):
        st = _adv2(st, p, -10.0, 10.0, kin, g2, tw)
        vs.append(float(st.base.voltage_mV))
    rin = (float(np.mean(vs[-6:])) - rest) / -10.0
    f, I_used, last = None, None, None
    for I in LADDER:
        st, ts, vs, t = s, [], [], 0.0
        for cur, dur, chunk in ((0.0, STEP_ON, 50.0), (I, STEP_OFF - STEP_ON, 5.0)):
            for _ in range(int(dur / chunk)):
                st = _adv2(st, p, cur, chunk, kin, g2, tw)
                t += chunk
                ts.append(t)
                vs.append(float(st.base.voltage_mV))
        f = af.sweep_features(ts, vs, step_on=STEP_ON, step_off=STEP_OFF, with_rin=False)
        I_used = I
        if f["spike"]:
            break
    return f, I_used, rin


def evaluate(args):
    z, names, kinds, centers, sds, base, target = args
    sample = dict(base)
    for zi, n, k, c, sd in zip(z, names, kinds, centers, sds):
        sample[n] = c + zi * sd if k == "normal" else (sd * abs(zi) if k == "halfnormal" else c * math.exp(zi * sd))
    prior = 0.5 * float(np.sum(np.square(z)))
    try:
        f, I, rin = simulate(sample, target)
        chi = af.chi2(f, target=target)
        info = {"rheobase_pA": I, "spike": f["spike"], "rest": f["rest"], "peak": f["peak"], "width": f["width"], "ahp": f["ahp"], "rin_GOhm": rin, "chi2": chi}
        if not np.isfinite(chi):
            raise ValueError("nonfinite")
        return chi + prior, info, sample
    except Exception:
        return 1e4, None, sample


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cls", default="AVL", choices=["AVL", "DVB"])
    ap.add_argument("--popsize", type=int, default=30)
    ap.add_argument("--gens", type=int, default=40)
    ap.add_argument("--workers", type=int, default=5)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--out", required=True)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--fix-exp2", action="store_true", help="hold g_EXP2, shift_EXP2_mV and tau_scale_EXP2 at their prior center")
    ap.add_argument("--shl1-absent", action="store_true", help="H3.1: SHL-1 conductance floats with a half-normal prior (scale = the AVL value) instead of a lognormal prior around it; CeNGEN L4 does not detect shl-1 in DVB")
    ap.add_argument("--float-all", action="store_true", help="H3.1: zero-preset channels float (half-normal), kinetic tweaks for every family, EXP-2 slope scale")
    a = ap.parse_args()
    import cma

    _init()
    target = class_targets(a.cls)
    print("targets", target, flush=True)
    free, base = build_priors_exp2(a.float_all, a.shl1_absent)
    if a.fix_exp2:
        free = [p for p in free if not p.name.endswith("EXP2") and not p.name.endswith("EXP2_mV")]
    names = [p.name for p in free]
    kinds = [p.kind for p in free]
    centers = [p.center for p in free]
    sds = [p.sd for p in free]
    print(len(names), "free parameters", flush=True)
    if a.smoke:
        t0 = time.time()
        for label, over in (("prior center", {}), ("E_Ca 70", {"calcium_reversal_mV": 70.0}), ("no EXP-2, E_Ca 70", {"calcium_reversal_mV": 70.0, "g_EXP2": 0.0})):
            s = dict(base)
            s.update(over)
            f, I, rin = simulate(s, target)
            print(f"{label:22s} rheobase {I} pA  {f}  rin {rin:.2f}  chi2 {af.chi2(f, target=target):.1f}  ({time.time() - t0:.0f}s)", flush=True)
        return
    es = cma.CMAEvolutionStrategy([0.0] * len(free), 0.5, {"popsize": a.popsize, "bounds": [-3, 3], "seed": a.seed, "verbose": -9})
    os.makedirs(a.out, exist_ok=True)
    from experiment_records import capture_run_record

    capture_run_record(a.out, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."), a)
    path = f"{a.out}/fit_{a.cls}_exp2{'_fixexp2' if a.fix_exp2 else ''}{'_floatall' if a.float_all else ''}{'_shl1abs' if a.shl1_absent else ''}_seed{a.seed}.json"
    allc, t0 = [], time.time()
    with mp.get_context("spawn").Pool(a.workers, initializer=_init) as pool:
        for g in range(a.gens):
            zs = es.ask()
            res = pool.map(evaluate, [(z, names, kinds, centers, sds, base, target) for z in zs])
            es.tell(zs, [r[0] for r in res])
            for z, r in zip(zs, res):
                allc.append({"loss": r[0], "z": list(map(float, z)), "response": r[1]})
            best = min(res, key=lambda r: r[0])
            print(f"gen {g} best {best[0]:.2f} {best[1]} t {time.time() - t0:.0f}s", flush=True)
            json.dump({"names": names, "kinds": kinds, "centers": centers, "sds": sds, "targets": target, "cls": a.cls, "ladder": LADDER, "candidates": sorted(allc, key=lambda c: c["loss"])[:200], "generations_done": g + 1}, open(path, "w"))


if __name__ == "__main__":
    main()
