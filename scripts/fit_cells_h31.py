"""H3.1 fits for the remaining neuron classes (VA5, VB6, VD5, AVA, ASER), every parameter floating under its prior.

Class center: no class-specific preset exists, so the conductance center is the arithmetic mean over the bundled AWCON and RMD presets and the
Jiang-AVL center (every channel is present in at least one of them, so none is held at zero); scalars from the RMD preset, with the K+ reversal,
and capacitance where measured, set by experiments/h31_class_targets_v1.json. Targets and sources are in that file.

Motor neurons (Liu 2014): chi-square of rest (WT and shk-1, shk-1 as SHK1 set to zero) and the outward current density
at +70 mV (1200 ms step from -60 mV, mean of the last 100 ms) for WT and (VD5) shk-1; slo-2 and slo-2;shk-1 rest are computed but not scored. AVA: rest inside -30..-20 mV. ASER: input resistance 5 GOhm.
Loss = chi-square + 0.5 sum z^2 (CMA-ES in prior z space).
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
from fit_avl import avl_center

HERE = os.path.dirname(os.path.abspath(__file__))
TARGETS = os.path.join(HERE, "..", "experiments", "h31_class_targets_v1.json")
CHI2_LIMIT = {1: 3.84, 3: 7.81, 4: 9.49}
# The model's SLO2 is gated by Ca2+ entry through CaV (closed at rest, and no entry above E_Ca), so it cannot carry the slo-2 effects; those are reported, not scored.
SCORED_GENOS = ("wt", "shk1")


def _init():
    fnc._init()
    from r_elegans.brain import voltage_clamp

    globals()["vc"] = voltage_clamp


def class_center(cls, t=None):
    from r_elegans.brain.ephys_priors import center_from_preset

    t = t or json.load(open(TARGETS))
    cents = [center_from_preset(name)[0] for name in ("AWCON", "RMD")]
    cents.append(avl_center()[0])
    out = dict(cents[1])
    out["conductances_nS"] = {n: float(np.mean([c["conductances_nS"][n] for c in cents])) for n in cents[1]["conductances_nS"]}
    if cls in ("VA5", "VB6", "VD5"):
        out["potassium_reversal_mV"] = t["motor"]["e_k_center_mV"]
    elif cls == "AVA":
        out["capacitance_pF"] = t["AVA"]["capacitance_center_pF"]
    elif cls == "ASER":
        out["capacitance_pF"] = t["ASER"]["capacitance_center_pF"]
    elif cls == "AWA":
        a = t["AWA"]
        out = dict(cents[0])
        out["conductances_nS"] = {**cents[0]["conductances_nS"], **a["conductance_centers_nS"]}
        out["capacitance_pF"] = a["capacitance_center_pF"]
        out["potassium_reversal_mV"] = a["k_reversal_center_mV"]
    return out


def build(cls):
    from r_elegans.brain import ephys_priors as pm

    t = json.load(open(TARGETS))
    ev = {k: "whole_cell_fit" for k in t["AWA"]["conductance_centers_nS"]} if cls == "AWA" else {}
    pri = pm.build_priors(class_center(cls, t), ev, float_absent=True)
    return pri, t


def _rest(sample, geno_zero, kin_on=True):
    s = dict(sample)
    for ch in geno_zero:
        s[f"g_{ch}"] = 0.0
    p = fnc._params(s)
    sh, sl, ta = fnc.pri_mod.kinetics_arrays(s, fnc.mod.KINETIC_FAMILIES)
    kin = fnc.mod.KineticTweaks(fnc.jnp.asarray(sh), fnc.jnp.asarray(sl), fnc.jnp.asarray(ta))
    st = fnc.mod.initial_single_compartment_state(-60.0, p)
    for _ in range(60):
        st = fnc._adv(st, p, 0.0, 50.0, kin)
    return float(st.voltage_mV), st, p, kin


def simulate(sample, cls, t):
    if cls == "AWA":
        import awa_protocol

        return awa_protocol.simulate_awa(sample, t, fnc)
    resp, chi, terms = {}, 0.0, 0
    if cls in ("VA5", "VB6", "VD5"):
        m = t["motor"]
        c = m["classes"][cls]
        g2m = m["genotype_to_model"]
        for geno, (mean, se, n) in c["rest_mV"].items():
            rest = _rest(sample, g2m.get(geno, []))[0]
            sd = se * math.sqrt(n)
            resp[f"rest_{geno}"] = rest
            if geno in SCORED_GENOS:
                chi += ((rest - mean) / sd) ** 2
                terms += 1
        for geno, (mean, se) in c["current_pApF_at_plus70"].items():
            if geno not in SCORED_GENOS:
                continue
            n = c["rest_mV"][geno][2]
            s = dict(sample)
            for ch in g2m.get(geno, []):
                s[f"g_{ch}"] = 0.0
            p = fnc._params(s)
            sh, sl, ta = fnc.pri_mod.kinetics_arrays(s, fnc.mod.KINETIC_FAMILIES)
            kin = fnc.mod.KineticTweaks(fnc.jnp.asarray(sh), fnc.jnp.asarray(sl), fnc.jnp.asarray(ta))
            cur = vc.clamp_step_current_density(p, kin, -60.0, 70.0)
            resp[f"I70_{geno}"] = cur
            chi += ((cur - mean) / (se * math.sqrt(n))) ** 2
            terms += 1
    elif cls == "AVA":
        rest = _rest(sample, [])[0]
        lo, hi = t["AVA"]["rest_band_mV"]
        d = max(0.0, lo - rest, rest - hi) / t["AVA"]["band_sd_mV"]
        resp["rest"] = rest
        chi, terms = d * d, 1
    elif cls == "ASER":
        rest, st, p, kin = _rest(sample, [])
        r2 = st
        for _ in range(10):
            r2 = fnc._adv(r2, p, -2.0, 50.0, kin)
        rin = (float(r2.voltage_mV) - rest) / -2.0
        resp["rest"], resp["rin_GOhm"] = rest, rin
        chi = (math.log(max(rin, 1e-9) / t["ASER"]["input_resistance_GOhm"]) / t["ASER"]["input_resistance_ln_sd"]) ** 2
        terms = 1
    resp["chi2"], resp["chi2_limit"] = chi, CHI2_LIMIT[terms]
    return resp


def evaluate(args):
    z, names, kinds, centers, sds, base, cls = args
    sample = dict(base)
    for zi, n, k, c, sd in zip(z, names, kinds, centers, sds):
        sample[n] = c + zi * sd if k == "normal" else (sd * abs(zi) if k == "halfnormal" else c * math.exp(zi * sd))
    prior = 0.5 * float(np.sum(np.square(z)))
    try:
        t = json.load(open(TARGETS))
        r = simulate(sample, cls, t)
        if not np.isfinite(r["chi2"]):
            raise ValueError("nonfinite")
        return r["chi2"] + prior, r, sample
    except Exception:
        return 1e4, None, sample


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cls", required=True, choices=["VA5", "VB6", "VD5", "AVA", "ASER", "AWA"])
    ap.add_argument("--popsize", type=int, default=30)
    ap.add_argument("--gens", type=int, default=40)
    ap.add_argument("--workers", type=int, default=5)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--out", required=True)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--init-from", help="warm start: fit JSON whose best candidate sets the CMA-ES mean (same parameter names)")
    ap.add_argument("--init-sigma", type=float, default=0.5)
    a = ap.parse_args()
    import cma

    _init()
    pri, t = build(a.cls)
    free = [p for p in pri if p.kind != "fixed"]
    names = [p.name for p in free]
    kinds = [p.kind for p in free]
    centers = [p.center for p in free]
    sds = [p.sd for p in free]
    base = {p.name: p.center for p in pri}
    print(a.cls, len(names), "free parameters, none fixed", flush=True)
    if a.smoke:
        t0 = time.time()
        r = simulate(base, a.cls, t)
        print("prior center:", {k: round(v, 3) for k, v in r.items()}, f"({time.time() - t0:.0f}s)", flush=True)
        return
    x0, sigma0 = [0.0] * len(free), 0.5
    if a.init_from:
        prev = json.load(open(a.init_from))
        assert prev["names"] == names, "parameter names differ from the warm-start fit"
        x0, sigma0 = list(prev["candidates"][0]["z"]), a.init_sigma
        print(f"warm start from {a.init_from} (best loss {prev['candidates'][0]['loss']:.2f}), sigma0 {sigma0}", flush=True)
    es = cma.CMAEvolutionStrategy(x0, sigma0, {"popsize": a.popsize, "bounds": [-3, 3], "seed": a.seed, "verbose": -9})
    os.makedirs(a.out, exist_ok=True)
    from experiment_records import capture_run_record

    capture_run_record(a.out, os.path.join(HERE, ".."), a)
    path = f"{a.out}/fit_{a.cls}_h31_seed{a.seed}.json"
    allc, t0 = [], time.time()
    with mp.get_context("spawn").Pool(a.workers, initializer=_init) as pool:
        for g in range(a.gens):
            zs = es.ask()
            res = pool.map(evaluate, [(z, names, kinds, centers, sds, base, a.cls) for z in zs])
            es.tell(zs, [r[0] for r in res])
            for z, r in zip(zs, res):
                allc.append({"loss": r[0], "z": list(map(float, z)), "response": r[1]})
            best = min(res, key=lambda r: r[0])
            print(f"gen {g} best {best[0]:.2f} {None if best[1] is None else {k: round(v, 2) for k, v in best[1].items()}} t {time.time() - t0:.0f}s", flush=True)
            json.dump({"names": names, "kinds": kinds, "centers": centers, "sds": sds, "cls": a.cls, "candidates": sorted(allc, key=lambda c: c["loss"])[:200], "generations_done": g + 1}, open(path, "w"))


if __name__ == "__main__":
    main()
