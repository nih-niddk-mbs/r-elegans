"""Re-simulate the best candidate of an AVL/DVB fit and ablate it (read-only; writes only the optional --out JSON).

First variant is the unmodified candidate: its chi-square must reproduce the stored value, otherwise the ablations are not
interpretable and a warning is printed. Variants: EXP-2 removed; E_Ca +20, +60, +100 mV; EXP-2 reset to the prior center
(3.1 nS, no shift, no tau scale) to test whether a fitted weaker EXP-2 matters.
"""

import argparse
import json
import math
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import avl_features as af
import fit_avl2 as fa


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("fit")
    ap.add_argument("--index", type=int, default=0)
    ap.add_argument("--out")
    a = ap.parse_args()
    fa._init()
    d = json.load(open(a.fit))
    names, kinds, centers, sds, target = d["names"], d["kinds"], d["centers"], d["sds"], d["targets"]
    free, base = fa.build_priors_exp2("halfnormal" in kinds)
    cand = d["candidates"][a.index]
    sample = dict(base)
    for zi, n, k, c, sd in zip(cand["z"], names, kinds, centers, sds):
        sample[n] = c + zi * sd if k == "normal" else (sd * abs(zi) if k == "halfnormal" else c * math.exp(zi * sd))
    stored = cand["response"]["chi2"]
    variants = [
        ("unmodified (must reproduce)", {}),
        ("EXP-2 removed (g=0)", {"g_EXP2": 0.0}),
        ("E_Ca = +20 mV", {"calcium_reversal_mV": 20.0}),
        ("E_Ca = +60 mV", {"calcium_reversal_mV": 60.0}),
        ("E_Ca = +100 mV", {"calcium_reversal_mV": 100.0}),
        ("EXP-2 at prior center (3.1 nS, shift 0, tau 1)", {"g_EXP2": 3.1, "shift_EXP2_mV": 0.0, "tau_scale_EXP2": 1.0, "slope_scale_EXP2": 1.0}),
    ]
    zero = [n for n, k in zip(names, kinds) if k == "halfnormal"]
    if zero:
        variants.append(("all formerly-zero channels = 0", {n: 0.0 for n in zero}))
        variants += [(f"{n} = 0", {n: 0.0}) for n in zero if sample[n] > 0.02]
    out = {"fit": a.fit, "class": d["cls"], "index": a.index, "stored_chi2": stored, "variants": []}
    print(f"{d['cls']} candidate {a.index} of {a.fit}; stored chi-square {stored:.4f}", flush=True)
    for label, over in variants:
        s = dict(sample)
        s.update(over)
        f, I, rin = fa.simulate(s, target)
        chi = af.chi2(f, target=target)
        row = {"label": label, "rheobase_pA": I, "rest": f["rest"], "peak": f["peak"], "spike": f["spike"], "width": f["width"], "ahp": f["ahp"], "rin_GOhm": rin, "chi2": chi}
        out["variants"].append(row)
        print(f"{label:48s} rheobase {I:>4} pA rest {f['rest']:7.2f} peak {f['peak']:7.2f} width {f['width']} ahp {f['ahp']} rin {rin:.2f} chi2 {chi:8.3f}", flush=True)
    rep = out["variants"][0]["chi2"]
    out["reproduced"] = abs(rep - stored) < 1e-3
    print("REPRODUCTION OK" if out["reproduced"] else f"WARNING: unmodified chi-square {rep:.4f} differs from stored {stored:.4f}; ablations not interpretable", flush=True)
    if a.out:
        json.dump(out, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
