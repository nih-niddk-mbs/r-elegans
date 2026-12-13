"""Read-only slow-current analysis: do the model's slow gates remove enough outward current to turn a stable sub-threshold level into a delayed rise?

Slow gates: SHL1 slow inactivation (2), SHK1 inactivation (4), EGL36 gate 3 (10), KQT3 gates 2 and slow (12, 14). For each voltage on a grid the net
outward current is computed with all gates at their steady state at that voltage ("slow relaxed") and with the slow gates held at their steady
state at the resting level ("slow frozen", the instantaneous curve). For an injected current I0 a stable balance point exists where the net
outward current equals I0 with a positive slope; the script lists those for both curves. A delayed rise needs a stable balance point on the frozen
curve that is absent from the relaxed curve (or lies far above it), with the relaxed point depolarized past threshold.
"""

import argparse
import json
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import fit_cells_h31 as f

SLOW = [2, 4, 10, 12, 14]
CURRENT_OWNER = {0: "SHL1", 1: "SHK1", 4: "EGL36", 5: "KQT3"}


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--fit")
    a.add_argument("--index", type=int, default=0)
    a.add_argument("--i0", type=float, nargs="*", default=[2.0, 4.0, 6.0, 8.0, 12.0])
    a.add_argument("--rest", type=float, default=-75.0)
    a.add_argument("--v-from", type=float, default=-80.0)
    a.add_argument("--v-to", type=float, default=0.0)
    a.add_argument("--v-step", type=float, default=1.0)
    a.add_argument("--set", nargs="*", default=[], help="parameter overrides name=value, for example shift_SHL1_mV=-25 g_SHL1=4")
    args = a.parse_args()
    f._init()
    fnc = f.fnc
    mod = fnc.mod
    jnp = fnc.jnp
    pri, _ = f.build("AWA")
    sample = {p.name: p.center for p in pri}
    label = "AWA prior center"
    if args.fit:
        d = json.load(open(args.fit))
        cand = d["candidates"][args.index]
        for zi, n, k, c, sd in zip(cand["z"], d["names"], d["kinds"], d["centers"], d["sds"]):
            sample[n] = c + zi * sd if k == "normal" else (sd * abs(zi) if k == "halfnormal" else c * math.exp(zi * sd))
        label = f"{args.fit} candidate {args.index} loss {cand['loss']:.2f}"
    for item in args.set:
        name, value = item.split("=")
        assert name in sample, name
        sample[name] = float(value)
        label += f" | {name}={value}"
    p = fnc._params(sample)
    sh, sl, ta = fnc.pri_mod.kinetics_arrays(sample, mod.KINETIC_FAMILIES)
    kin = mod.KineticTweaks(jnp.asarray(sh), jnp.asarray(sl), jnp.asarray(ta))
    rest_gates = mod.initial_single_compartment_state(args.rest, p, kin).gates
    vs = np.arange(args.v_from, args.v_to + 1e-9, args.v_step)
    i_relaxed, i_frozen, per_family = [], [], []
    for v in vs:
        s = mod.initial_single_compartment_state(v, p, kin)
        i_relaxed.append(float(jnp.sum(mod.ionic_currents(s, p))))
        g = s.gates
        for k in SLOW:
            g = g.at[k].set(rest_gates[k])
        sf = mod.SingleCompartmentState(s.voltage_mV, g, s.calcium_uM)
        cf = mod.ionic_currents(sf, p)
        i_frozen.append(float(jnp.sum(cf)))
        cr = mod.ionic_currents(s, p)
        per_family.append({name: float(cr[k] - cf[k]) for k, name in CURRENT_OWNER.items()})
    i_relaxed, i_frozen = np.array(i_relaxed), np.array(i_frozen)
    print(label)
    print(f"net outward current (pA) at selected voltages; slow-gate contribution = relaxed - frozen")
    print(f"{'V mV':>6} {'frozen':>9} {'relaxed':>9} {'slow part':>10} | slow part by current: " + " ".join(CURRENT_OWNER.values()))
    for k in range(0, len(vs), 5):
        print(f"{vs[k]:6.0f} {i_frozen[k]:9.1f} {i_relaxed[k]:9.1f} {i_relaxed[k] - i_frozen[k]:10.1f} | " + " ".join(f"{per_family[k][n]:7.1f}" for n in CURRENT_OWNER.values()))

    def roots(curve, i0):
        out = []
        for k in range(len(vs) - 1):
            a0, a1 = curve[k] - i0, curve[k + 1] - i0
            if a0 == 0 or a0 * a1 < 0:
                v = vs[k] + (vs[k + 1] - vs[k]) * (-a0) / (a1 - a0) if a1 != a0 else vs[k]
                out.append((v, "stable" if a1 > a0 else "unstable"))
        return out

    print("balance points (V mV, stability) for injected current I0, slow gates frozen vs relaxed:")
    for i0 in args.i0:
        fz = ", ".join(f"{v:.1f} {s}" for v, s in roots(i_frozen, i0)) or "none"
        rl = ", ".join(f"{v:.1f} {s}" for v, s in roots(i_relaxed, i0)) or "none"
        print(f"  I0 {i0:5.1f} pA | frozen: {fz} | relaxed: {rl}")


if __name__ == "__main__":
    main()
