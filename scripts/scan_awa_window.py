"""Read-only AWA window scan: classify the top candidates of an AWA fit at a ladder of step currents.

For each candidate prints, per current, q (quiet), s (spike) or p (plateau) and the peak voltage of the sweep.
"""

import argparse
import json
import math
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import awa_protocol as ap
import fit_cells_h31 as f

CURRENTS = [1.0, 2.0, 3.0, 4.0, 6.0, 8.0, 10.0, 12.0, 16.0, 20.0, 25.0, 35.0]


def main():
    a = argparse.ArgumentParser()
    a.add_argument("fit")
    a.add_argument("--top", type=int, default=3)
    a.add_argument("--indices", type=int, nargs="*", default=None)
    a.add_argument("--features", action="store_true", help="also print the full AWA protocol response (threshold, amplitude, width, AHP, latency, chi2)")
    a.add_argument("--trace", action="store_true", help="also print voltage every 10 ms for the first 400 ms of the 6 pA step")
    a.add_argument("--currents", type=float, nargs="*", default=CURRENTS)
    args = a.parse_args()
    f._init()
    fnc = f.fnc
    pri, _ = f.build("AWA")
    targets = json.load(open(f.TARGETS))
    base = {p.name: p.center for p in pri}
    d = json.load(open(args.fit))
    print(f"{args.fit}: generations done {d['generations_done']}", flush=True)
    for idx in (args.indices if args.indices else range(args.top)):
        cand = d["candidates"][idx]
        sample = dict(base)
        for zi, n, k, c, sd in zip(cand["z"], d["names"], d["kinds"], d["centers"], d["sds"]):
            sample[n] = c + zi * sd if k == "normal" else (sd * abs(zi) if k == "halfnormal" else c * math.exp(zi * sd))
        p = fnc._params(sample)
        sh, sl, ta = fnc.pri_mod.kinetics_arrays(sample, fnc.mod.KINETIC_FAMILIES)
        kin = fnc.mod.KineticTweaks(fnc.jnp.asarray(sh), fnc.jnp.asarray(sl), fnc.jnp.asarray(ta))
        s = fnc.mod.initial_single_compartment_state(-75.0, p)
        for _ in range(60):
            s = fnc._adv(s, p, 0.0, 50.0, kin)
        cells = []
        for current in args.currents:
            sw = ap._sweep(fnc, p, kin, s, current)
            cells.append(f"{current:g}pA {'qsp'[sw['kind']]} {max(sw['vs']):6.1f}")
        print(f"candidate {idx} loss {cand['loss']:.2f} rest {float(s.voltage_mV):.1f}: " + " | ".join(cells), flush=True)
        if args.trace:
            sw = ap._sweep(fnc, p, kin, s, 6.0)
            print("   6 pA trace (ms:mV):", " ".join(f"{t:.0f}:{v:.0f}" for t, v in zip(sw["ts"][:120], sw["vs"][:120])), flush=True)
        if args.features:
            r = ap.simulate_awa(sample, targets, fnc)
            print("   protocol response:", {k: round(v, 3) for k, v in r.items()}, flush=True)


if __name__ == "__main__":
    main()
