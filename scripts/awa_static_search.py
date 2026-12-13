"""Static surrogate search for an AWA-like delayed rise (H3.1), then verification with the full protocol.

Per parameter set, from steady-state net outward current curves only (milliseconds per evaluation):
  relaxed curve  I_rel(V): all gates at steady state at V;
  frozen curve   I_fro(V): the slow gates (SHL1 slow inactivation, SHK1 inactivation, EGL36 g3, KQT3 g2 and slow) held at their steady state at the rest level.
Terms: rest = lowest stable balance of I_rel at 0 pA, near -75.3 mV (sd 5); 1 pA has a stable balance below -50 mV; at 6 pA the frozen curve has a stable
balance near -40 mV (the pre-spike level, sd 5) and the relaxed curve is net inward (I_rel - 6 <= -0.5 pA) from that level up to -25 mV, so the
voltage must creep once the slow gates relax. Loss = terms + 0.5 sum z^2 (same priors and parameterization as the fits, so the output JSON can warm-start
scripts/fit_cells_h31.py --init-from). The surrogate does not model the Ca2+ spike, the 20 pA block, or the plateau at high current; winners
are checked with the full protocol (--verify).
"""

import argparse
import json
import math
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import fit_cells_h31 as f

SLOW = [2, 4, 10, 12, 14]
VOLTS = np.arange(-90.0, 1.0, 1.0)


def make_curves():
    import jax
    import jax.numpy as jnp

    mod = f.fnc.mod
    slow = jnp.asarray(SLOW)

    @jax.jit
    def relaxed(p, kin, volts):
        def one(v):
            s = mod.initial_single_compartment_state(v, p, kin)
            return jnp.sum(mod.ionic_currents(s, p))

        return jax.vmap(one)(volts)

    @jax.jit
    def frozen(p, kin, rest_gates, volts):
        def one(v):
            s = mod.initial_single_compartment_state(v, p, kin)
            g = s.gates.at[slow].set(rest_gates[slow])
            return jnp.sum(mod.ionic_currents(mod.SingleCompartmentState(s.voltage_mV, g, s.calcium_uM), p))

        return jax.vmap(one)(volts)

    return relaxed, frozen


def stable_roots(curve, i0):
    out = []
    for k in range(len(VOLTS) - 1):
        a0, a1 = curve[k] - i0, curve[k + 1] - i0
        if a0 < 0 <= a1:
            out.append(VOLTS[k] + (VOLTS[k + 1] - VOLTS[k]) * (-a0) / (a1 - a0))
    return out


def sample_from_z(z, names, kinds, centers, sds, base):
    s = dict(base)
    for zi, n, k, c, sd in zip(z, names, kinds, centers, sds):
        s[n] = c + zi * sd if k == "normal" else (sd * abs(zi) if k == "halfnormal" else c * math.exp(zi * sd))
    return s


def static_terms(sample, relaxed, frozen):
    import jax.numpy as jnp

    fnc = f.fnc
    mod = fnc.mod
    p = fnc._params(sample)
    sh, sl, ta = fnc.pri_mod.kinetics_arrays(sample, mod.KINETIC_FAMILIES)
    kin = mod.KineticTweaks(jnp.asarray(sh), jnp.asarray(sl), jnp.asarray(ta))
    volts = jnp.asarray(VOLTS)
    ir = np.asarray(relaxed(p, kin, volts))
    info = {"v_rest": None, "v_1pA": None, "v_pre6": None, "margin6": None}
    if not np.all(np.isfinite(ir)):
        return 1e4, info
    r0 = stable_roots(ir, 0.0)
    if not r0:
        return 1e3, info
    info["v_rest"] = float(r0[0])
    t = ((r0[0] + 75.3) / 5.0) ** 2
    r1 = stable_roots(ir, 1.0)
    if r1:
        info["v_1pA"] = float(r1[0])
        t += (max(0.0, r1[0] + 50.0) / 5.0) ** 2
    else:
        t += 100.0
    rest_gates = mod.initial_single_compartment_state(float(r0[0]), p, kin).gates
    ifz = np.asarray(frozen(p, kin, rest_gates, volts))
    if not np.all(np.isfinite(ifz)):
        return 1e4, info
    rp = stable_roots(ifz, 6.0)
    if not rp:
        return t + 100.0, info
    vpre = float(rp[0])
    info["v_pre6"] = vpre
    t += ((vpre + 40.0) / 5.0) ** 2
    mask = (VOLTS >= vpre) & (VOLTS <= -25.0)
    if mask.any():
        m = float(np.max(ir[mask] - 6.0))
        info["margin6"] = m
        t += max(0.0, m + 0.5) ** 2
    return t, info


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--gens", type=int, default=300)
    a.add_argument("--pop", type=int, default=40)
    a.add_argument("--seed", type=int, default=1)
    a.add_argument("--sigma0", type=float, default=0.5)
    a.add_argument("--verify", type=int, default=0, help="run the full protocol on this many top candidates")
    a.add_argument("--out", required=True, help="output JSON (fit-file format, usable with --init-from)")
    args = a.parse_args()
    import cma

    f._init()
    pri, targets_pri = f.build("AWA")
    free = [p for p in pri if p.kind != "fixed"]
    names, kinds = [p.name for p in free], [p.kind for p in free]
    centers, sds = [p.center for p in free], [p.sd for p in free]
    base = {p.name: p.center for p in pri}
    relaxed, frozen = make_curves()
    es = cma.CMAEvolutionStrategy([0.0] * len(free), args.sigma0, {"popsize": args.pop, "bounds": [-3, 3], "seed": args.seed, "verbose": -9})
    allc, t0 = [], time.time()
    for g in range(args.gens):
        zs = es.ask()
        res = []
        for z in zs:
            terms, info = static_terms(sample_from_z(z, names, kinds, centers, sds, base), relaxed, frozen)
            res.append((terms + 0.5 * float(np.sum(np.square(z))), info))
        es.tell(zs, [r[0] for r in res])
        for z, r in zip(zs, res):
            allc.append({"loss": r[0], "z": list(map(float, z)), "response": r[1]})
        if g % 25 == 0 or g == args.gens - 1:
            b = min(res, key=lambda r: r[0])
            print(f"gen {g} best {b[0]:.2f} {b[1]} t {time.time() - t0:.0f}s", flush=True)
    top = sorted(allc, key=lambda c: c["loss"])[:200]
    json.dump({"names": names, "kinds": kinds, "centers": centers, "sds": sds, "cls": "AWA", "static_surrogate": True, "candidates": top, "generations_done": args.gens}, open(args.out, "w"))
    print("wrote", args.out, flush=True)
    if args.verify:
        import awa_protocol as ap

        targets = json.load(open(f.TARGETS))
        for i, c in enumerate(top[: args.verify]):
            s = sample_from_z(c["z"], names, kinds, centers, sds, base)
            r = ap.simulate_awa(s, targets, f.fnc)
            keep = ("rest", "plateau", "state1", "state6", "state20", "early6", "n6", "latency_s", "threshold", "amplitude", "half_width", "ahp", "window_ok", "chi2")
            print(f"candidate {i} static loss {c['loss']:.2f} {c['response']}\n   protocol: " + str({k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items() if k in keep}), flush=True)


if __name__ == "__main__":
    main()
