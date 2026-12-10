"""Fit one cell class under the ranked priors (CMA-ES in prior-standardized coordinates).

Targets for RMD (Mellem 2008, verified on the page): rest about -73 mV; a depolarizing pulse switches the cell to a
depolarized state near -10 mV that persists after the pulse (bistability, an interpretation of the paper's wording);
a hyperpolarizing pulse returns it to about -73 mV. Input resistance is reported, not fitted (no verified RMD value).
"""

import argparse
import json
import math
import multiprocessing as mp
import os
import time

import numpy as np

TARGETS = {"RMD": {"rest": -73.0, "rest_sd": 3.0, "up": -10.0, "up_sd": 10.0, "down": -73.0, "down_sd": 5.0}}


def _init():
    global jax, jnp, mod, pri_mod, KT
    os.environ.setdefault("JAX_PLATFORMS", "cpu")
    import jax as _jax
    import jax.numpy as _jnp

    _jax.config.update("jax_enable_x64", True)
    import r_elegans.brain.single_compartment as m
    from r_elegans.brain import ephys_priors as pm

    jax, jnp, mod, pri_mod = _jax, _jnp, m, pm

    @_jax.jit
    def adv(state, params, cur, dur, kin):
        return m.integrate_single_compartment(state, params, cur, dur, kinetics=kin)

    globals()["_adv"] = adv


def _params(sample):
    m = mod
    return m.SingleCompartmentParams(
        capacitance_pF=jnp.asarray(sample["capacitance_pF"]),
        conductances_nS=jnp.asarray([sample[f"g_{n}"] for n in pri_mod.CHANNEL_NAMES]),
        potassium_reversal_mV=jnp.asarray(sample["potassium_reversal_mV"]),
        calcium_reversal_mV=jnp.asarray(sample["calcium_reversal_mV"]),
        sodium_reversal_mV=jnp.asarray(sample["sodium_reversal_mV"]),
        leak_reversal_mV=jnp.asarray(sample["leak_reversal_mV"]),
        cell_volume_um3=jnp.asarray(sample["cell_volume_um3"]),
        calcium_equilibrium_uM=jnp.asarray(sample["calcium_equilibrium_uM"]),
        calcium_removal_ms=jnp.asarray(sample["calcium_removal_ms"]),
        free_calcium_fraction=jnp.asarray(sample["free_calcium_fraction"]),
    )


def protocol(sample, use_kinetics):
    p = _params(sample)
    if use_kinetics:
        sh, sl, ta = pri_mod.kinetics_arrays(sample, mod.KINETIC_FAMILIES)
        kin = mod.KineticTweaks(jnp.asarray(sh), jnp.asarray(sl), jnp.asarray(ta))
    else:
        kin = mod.neutral_kinetics()

    def run(state, cur, dur, chunk):
        for _ in range(int(dur / chunk)):
            state = _adv(state, p, cur, chunk, kin)
        return state

    s = mod.initial_single_compartment_state(-60.0, p)
    s = run(s, 0.0, 3000.0, 50.0)
    rest = float(s.voltage_mV)
    r2 = run(s, -2.0, 500.0, 50.0)
    rin = (float(r2.voltage_mV) - rest) / -2.0
    u = run(s, 10.0, 200.0, 10.0)
    u = run(u, 0.0, 1500.0, 50.0)
    up = float(u.voltage_mV)
    d = run(u, -10.0, 200.0, 10.0)
    d = run(d, 0.0, 1500.0, 50.0)
    return {"rest": rest, "up": up, "down": float(d.voltage_mV), "rin_GOhm": rin}


def evaluate(args):
    z, names, kinds, centers, sds, base, cls, use_kinetics = args
    sample = dict(base)
    for zi, n, k, c, sd in zip(z, names, kinds, centers, sds):
        sample[n] = c + zi * sd if k == "normal" else (sd * abs(zi) if k == "halfnormal" else c * math.exp(zi * sd))
    t = TARGETS[cls]
    try:
        r = protocol(sample, use_kinetics)
        if not all(np.isfinite(list(r.values()))):
            raise ValueError("nonfinite")
    except Exception:
        return 1e4, None, sample
    data = ((r["rest"] - t["rest"]) / t["rest_sd"]) ** 2 + ((r["up"] - t["up"]) / t["up_sd"]) ** 2 + ((r["down"] - t["down"]) / t["down_sd"]) ** 2
    return data + 0.5 * float(np.sum(np.square(z))), r, sample


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cls", default="RMD")
    ap.add_argument("--kinetics", action="store_true")
    ap.add_argument("--float-absent", action="store_true", help="H3.1: zero-preset channels float (half-normal)")
    ap.add_argument("--popsize", type=int, default=24)
    ap.add_argument("--gens", type=int, default=40)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    import cma

    _init()
    center, ev = pri_mod.center_from_preset(a.cls)
    pri = pri_mod.build_priors(center, ev, float_absent=a.float_absent)
    free = [p for p in pri if p.kind != "fixed" and (a.kinetics or not p.name.startswith(("shift_", "slope_scale_", "tau_scale_")))]
    names = [p.name for p in free]
    kinds = [p.kind for p in free]
    centers = [p.center for p in free]
    sds = [p.sd for p in free]
    base = {p.name: p.center for p in pri}
    es = cma.CMAEvolutionStrategy([0.0] * len(free), 0.5, {"popsize": a.popsize, "bounds": [-3, 3], "seed": a.seed, "verbose": -9})
    os.makedirs(a.out, exist_ok=True)
    from experiment_records import capture_run_record

    capture_run_record(a.out, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."), a)
    ctx = mp.get_context("spawn")
    allc, t0 = [], time.time()
    with ctx.Pool(a.workers, initializer=_init) as pool:
        for g in range(a.gens):
            zs = es.ask()
            res = pool.map(evaluate, [(z, names, kinds, centers, sds, base, a.cls, a.kinetics) for z in zs])
            es.tell(zs, [r[0] for r in res])
            for z, r in zip(zs, res):
                allc.append({"loss": r[0], "z": list(map(float, z)), "response": r[1]})
            best = min(res, key=lambda r: r[0])
            print(f"gen {g} best {best[0]:.2f} resp {None if best[1] is None else {k: round(v, 2) for k, v in best[1].items()}} t {time.time() - t0:.0f}s", flush=True)
            json.dump({"names": names, "kinds": kinds, "centers": centers, "sds": sds, "candidates": sorted(allc, key=lambda c: c["loss"])[:200], "kinetics": a.kinetics, "cls": a.cls, "generations_done": g + 1}, open(f"{a.out}/fit_{a.cls}_{'kin' if a.kinetics else 'nokin'}{'_floatabs' if a.float_absent else ''}.json", "w"))


if __name__ == "__main__":
    main()
