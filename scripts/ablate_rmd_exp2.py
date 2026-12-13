"""Read-only: ablate EXP-2 in the best candidates of an RMD fit (fit_neuron_class.py --exp2).

For each of the top candidates re-simulates the RMD protocol with EXP-2 as fitted, removed (g_EXP2 = 0) and reset to the prior center (3.1 nS, shift 0,
tau scale 1, slope scale 1), and prints rest, up-state and down-state with the RMD pass rule (rest within 5 mV of -73, up-state in [-25, 0] mV,
down-state within 8 mV of -73). The first variant must reproduce the stored response or the others are not interpretable.
"""

import argparse
import json
import math
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import fit_neuron_class as fnc


def passes(r):
    return abs(r["rest"] + 73.0) < 5.0 and -25.0 < r["up"] < 0.0 and abs(r["down"] + 73.0) < 8.0


def main():
    a = argparse.ArgumentParser()
    a.add_argument("fit")
    a.add_argument("--top", type=int, default=5)
    args = a.parse_args()
    fnc._init()
    d = json.load(open(args.fit))
    center, ev = fnc.pri_mod.center_from_preset("RMD")
    base = {p.name: p.center for p in fnc.pri_mod.build_priors(center, ev, float_absent=True)}
    base.update({"g_EXP2": 3.1, "shift_EXP2_mV": 0.0, "tau_scale_EXP2": 1.0, "slope_scale_EXP2": 1.0})
    print(f"{args.fit}: generations done {d['generations_done']}")
    for idx in range(args.top):
        cand = d["candidates"][idx]
        sample = dict(base)
        for zi, n, k, c, sd in zip(cand["z"], d["names"], d["kinds"], d["centers"], d["sds"]):
            sample[n] = c + zi * sd if k == "normal" else (sd * abs(zi) if k == "halfnormal" else c * math.exp(zi * sd))
        stored = cand["response"]
        variants = [
            ("as fitted", {}),
            ("EXP-2 removed (g = 0)", {"g_EXP2": 0.0}),
            ("EXP-2 at prior center", {"g_EXP2": 3.1, "shift_EXP2_mV": 0.0, "tau_scale_EXP2": 1.0, "slope_scale_EXP2": 1.0}),
        ]
        print(f"candidate {idx} loss {cand['loss']:.2f}; fitted g_EXP2 {sample['g_EXP2']:.2f} nS, shift {sample['shift_EXP2_mV']:.1f} mV, tau x{sample['tau_scale_EXP2']:.2f}, slope x{sample['slope_scale_EXP2']:.2f}")
        for label, over in variants:
            s = dict(sample)
            s.update(over)
            r = fnc.protocol(s, True, True)
            note = ""
            if label == "as fitted":
                same = all(abs(r[k] - stored[k]) < 1e-3 for k in ("rest", "up", "down"))
                note = "  REPRODUCES stored" if same else f"  DIFFERS from stored ({stored['rest']:.2f}, {stored['up']:.2f}, {stored['down']:.2f})"
            print(f"   {label:24s} rest {r['rest']:7.2f} up {r['up']:7.2f} down {r['down']:7.2f}  {'PASS' if passes(r) else 'fail'}{note}", flush=True)


if __name__ == "__main__":
    main()
