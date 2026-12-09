"""Fit the AVL-like single compartment under the ranked priors (CMA-ES in prior-standardized coordinates, kinetics free).

Targets (Jiang 2022 wild type, recomputed from the Mendeley data, experiments/ephys_targets_v1.json): rest -45.75 mV, spike
peak +9.81 mV, spike threshold -23.34 mV, half width 394 ms. Stimulus: +10 pA step (the current at which the published
model spikes; the recorded stimulus amplitudes were not verified). Prior centers: Jiang's conductances for the channels the repo
has; the repo has no EXP-2 channel and zero-conductance channels stay fixed at zero.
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

T = {"rest": (-45.75, 3.0), "peak": (9.81, 5.0), "thr": (-23.34, 3.0), "width": (394.25, 100.0)}
BLANK, STEP = 4000.0, 3000.0


def avl_center():
    from neuron_ephys_battery import avl_like
    from r_elegans.brain import ephys_priors as pm

    p = avl_like()
    c = {k: float(getattr(p, k)) for k in pm.SCALARS}
    c["conductances_nS"] = {n: float(v) for n, v in zip(pm.CHANNEL_NAMES, np.asarray(p.conductances_nS))}
    return c, {}


def protocol(sample):
    from avl_hh_model import spike_features

    mod, jnp, pri = fnc.mod, fnc.jnp, fnc.pri_mod
    p = fnc._params(sample)
    sh, sl, ta = pri.kinetics_arrays(sample, mod.KINETIC_FAMILIES)
    kin = mod.KineticTweaks(jnp.asarray(sh), jnp.asarray(sl), jnp.asarray(ta))
    s = mod.initial_single_compartment_state(-60.0, p)
    ts, vs, t = [], [], 0.0
    for cur, dur, chunk in [(0.0, BLANK, 50.0), (10.0, STEP, 5.0)]:
        for _ in range(int(dur / chunk)):
            s = fnc._adv(s, p, cur, chunk, kin)
            t += chunk
            ts.append(t)
            vs.append(float(s.voltage_mV))
    return spike_features(np.array(ts), np.array(vs), blank_ms=BLANK, step_ms=STEP), float(max(vs))


def evaluate(args):
    z, names, kinds, centers, sds, base = args
    sample = dict(base)
    for zi, n, k, c, sd in zip(z, names, kinds, centers, sds):
        sample[n] = c + zi * sd if k == "normal" else c * math.exp(zi * sd)
    prior = 0.5 * float(np.sum(np.square(z)))
    try:
        f, vmax = protocol(sample)
        rest = f["rest_mV"]
        loss = ((rest - T["rest"][0]) / T["rest"][1]) ** 2
        if not f["spike"]:
            return loss + 50.0 + ((vmax - T["peak"][0]) / T["peak"][1]) ** 2 + prior, f, sample
        w = f["half_width_ms"]
        if not np.isfinite(w):
            w = 5000.0
        loss += ((f["peak_V_mV"] - T["peak"][0]) / T["peak"][1]) ** 2 + ((f["threshold_mV"] - T["thr"][0]) / T["thr"][1]) ** 2 + ((w - T["width"][0]) / T["width"][1]) ** 2
        return loss + prior, f, sample
    except Exception:
        return 1e4, None, sample


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--popsize", type=int, default=30)
    ap.add_argument("--gens", type=int, default=30)
    ap.add_argument("--workers", type=int, default=5)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    import cma

    fnc._init()
    center, ev = avl_center()
    pri = fnc.pri_mod.build_priors(center, ev)
    free = [p for p in pri if p.kind != "fixed"]
    names = [p.name for p in free]
    kinds = [p.kind for p in free]
    centers = [p.center for p in free]
    sds = [p.sd for p in free]
    base = {p.name: p.center for p in pri}
    es = cma.CMAEvolutionStrategy([0.0] * len(free), 0.5, {"popsize": a.popsize, "bounds": [-3, 3], "seed": a.seed, "verbose": -9})
    os.makedirs(a.out, exist_ok=True)
    ctx = mp.get_context("spawn")
    allc, t0 = [], time.time()
    path = f"{a.out}/fit_AVL_kin_seed{a.seed}.json"
    with ctx.Pool(a.workers, initializer=fnc._init) as pool:
        for g in range(a.gens):
            zs = es.ask()
            res = pool.map(evaluate, [(z, names, kinds, centers, sds, base) for z in zs])
            es.tell(zs, [r[0] for r in res])
            for z, r in zip(zs, res):
                allc.append({"loss": r[0], "z": list(map(float, z)), "response": r[1]})
            best = min(res, key=lambda r: r[0])
            print(f"gen {g} best {best[0]:.2f} resp {best[1]} t {time.time() - t0:.0f}s", flush=True)
            json.dump({"names": names, "kinds": kinds, "centers": centers, "sds": sds, "candidates": sorted(allc, key=lambda c: c["loss"])[:200], "kinetics": True, "cls": "AVL", "generations_done": g + 1}, open(path, "w"))


if __name__ == "__main__":
    main()
