"""Read-only probe: can slowing or shifting one K+ family's slow gates give a delayed spike at 6 pA?

Takes the best candidate of an AWA fit, grids the conductance multiplier, midpoint shift and tau scale of one family (SHL1 by default) around that
candidate's values, and for each combination runs the protocol-v5 6 pA sweep (5 s, spikes counted to 2 s). Prints the sweep class (q quiet,
s spike, p plateau), the crossing time in ms after the 300 ms onset window, the early maximum (first 300 ms), the spike count and the peak.
"""

import argparse
import itertools
import json
import math
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import awa_protocol as ap
import fit_cells_h31 as f


def main():
    a = argparse.ArgumentParser()
    a.add_argument("fit")
    a.add_argument("--index", type=int, default=0)
    a.add_argument("--family", default="SHL1")
    a.add_argument("--g-mult", type=float, nargs="*", default=[0.5, 1.0, 2.0])
    a.add_argument("--shift", type=float, nargs="*", default=[-20.0, 0.0, 20.0])
    a.add_argument("--tau", type=float, nargs="*", default=[0.5, 1.0, 2.5])
    a.add_argument("--current", type=float, default=6.0)
    args = a.parse_args()
    f._init()
    fnc = f.fnc
    pri, _ = f.build("AWA")
    base = {p.name: p.center for p in pri}
    d = json.load(open(args.fit))
    cand = d["candidates"][args.index]
    sample = dict(base)
    for zi, n, k, c, sd in zip(cand["z"], d["names"], d["kinds"], d["centers"], d["sds"]):
        sample[n] = c + zi * sd if k == "normal" else (sd * abs(zi) if k == "halfnormal" else c * math.exp(zi * sd))
    g0 = sample[f"g_{args.family}"]
    print(f"{args.fit} candidate {args.index} loss {cand['loss']:.2f}; {args.family}: g {g0:.3f} nS, shift {sample[f'shift_{args.family}_mV']:.1f} mV, tau_scale {sample[f'tau_scale_{args.family}']:.2f}", flush=True)
    print(f"{'g x':>5} {'shift':>6} {'tau':>5} | class crossing_ms early_max n_spikes peak", flush=True)
    for gm, sh, ts in itertools.product(args.g_mult, args.shift, args.tau):
        s = dict(sample)
        s[f"g_{args.family}"] = g0 * gm
        s[f"shift_{args.family}_mV"] = sample[f"shift_{args.family}_mV"] + sh
        s[f"tau_scale_{args.family}"] = sample[f"tau_scale_{args.family}"] * ts
        p = fnc._params(s)
        sh_a, sl_a, ta_a = fnc.pri_mod.kinetics_arrays(s, fnc.mod.KINETIC_FAMILIES)
        kin = fnc.mod.KineticTweaks(fnc.jnp.asarray(sh_a), fnc.jnp.asarray(sl_a), fnc.jnp.asarray(ta_a))
        st = fnc.mod.initial_single_compartment_state(-75.0, p)
        for _ in range(60):
            st = fnc._adv(st, p, 0.0, 50.0, kin)
        sw = ap._sweep(fnc, p, kin, st, args.current, count_to=ap.BURST_MS)
        lat = f"{sw['ts'][sw['i']]:.0f}" if sw["i"] is not None else "-"
        print(f"{gm:5.2f} {sh:6.1f} {ts:5.2f} | {'qsp'[sw['kind']]}     {lat:>6}   {sw['early_max']:8.1f} {sw['n']:6d} {max(sw['vs']):7.1f}", flush=True)


if __name__ == "__main__":
    main()
