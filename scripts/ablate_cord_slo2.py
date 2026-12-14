"""Read-only ablation and reproduction check for H3.1 cord SLO2_FREE + GHK fits (scripts/fit_cord_slo2_ghk.py).

For each fit JSON, re-simulates candidate 0 (or requested indices) as fitted (checking reproduction of the
stored chi-square) and with SLO2_FREE removed or reset to the prior center. No refit.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import fit_cord_slo2_ghk as fc


def _sample_from_fit(d: dict, idx: int) -> dict:
    pri, _ = fc.build(d["cls"])
    sample = {p.name: p.center for p in pri}
    cand = d["candidates"][idx]
    for zi, n, k, c, sd in zip(cand["z"], d["names"], d["kinds"], d["centers"], d["sds"]):
        sample[n] = c + zi * sd if k == "normal" else (sd * abs(zi) if k == "halfnormal" else c * math.exp(zi * sd))
    return sample


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("files", nargs="+")
    ap.add_argument("--indices", type=int, nargs="+", default=[0])
    a = ap.parse_args()
    fc._init()
    _, targets = fc.build("CORD")
    rules = json.load(open(fc.PRIORS_PATH))
    sr = rules["slo2_free_rules"]

    out = []
    for path in a.files:
        d = json.load(open(path))
        cls = d["cls"]
        for idx in a.indices:
            cand = d["candidates"][idx]
            base = _sample_from_fit(d, idx)
            r_fit = fc.simulate(base, cls, targets)

            # Remove SLO2_FREE across all modeled class(es)
            no_s = dict(base)
            for k in list(no_s):
                if k.endswith("g_SLO2_FREE"):
                    no_s[k] = 0.0
            r_no_slo2 = fc.simulate(no_s, cls, targets)

            # Reset SLO2_FREE gating and conductance to prior center
            cen_s = dict(base)
            for k in list(cen_s):
                if k.endswith("g_SLO2_FREE"):
                    cen_s[k] = float(sr["conductance_center_nS"])
            cen_s["v_half_SLO2_FREE_mV"] = float(sr["v_half_center_mV"])
            cen_s["slope_SLO2_FREE_mV"] = float(sr["slope_center_mV"])
            cen_s["tau_SLO2_FREE_ms"] = float(sr["tau_center_ms"])
            r_cen = fc.simulate(cen_s, cls, targets)

            row = {
                "file": path,
                "cls": cls,
                "index": idx,
                "stored_chi2": round(float(cand["response"]["chi2"]), 4),
                "reproduced_chi2": round(float(r_fit["chi2"]), 4),
                "repro_diff": round(abs(float(r_fit["chi2"]) - float(cand["response"]["chi2"])), 6),
                "no_slo2_free_chi2": round(float(r_no_slo2["chi2"]), 4),
                "prior_center_slo2_free_chi2": round(float(r_cen["chi2"]), 4),
                "chi2_limit": float(r_fit["chi2_limit"]),
            }
            if cls == "CORD":
                row["slo2_free_g_nS"] = {c: round(float(base[f"{c}__g_SLO2_FREE"]), 3) for c in fc.CORD_CLASSES}
                row["shk1_g_nS"] = {c: round(float(base[f"{c}__g_SHK1"]), 3) for c in fc.CORD_CLASSES}
                row["slo2_shk1_I70_diag"] = {c: round(float(r_fit[f"{c}__I70_slo2_shk1"]), 2) for c in fc.CORD_CLASSES}
            else:
                row["slo2_free_g_nS"] = round(float(base["g_SLO2_FREE"]), 3)
                row["shk1_g_nS"] = round(float(base["g_SHK1"]), 3)
                row["slo2_shk1_I70_diag"] = round(float(r_fit["I70_slo2_shk1"]), 2)
            row["slo2_free_gating"] = {
                "v_half_mV": round(float(base["v_half_SLO2_FREE_mV"]), 2),
                "slope_mV": round(float(base["slope_SLO2_FREE_mV"]), 2),
                "tau_ms": round(float(base["tau_SLO2_FREE_ms"]), 2),
            }
            out.append(row)
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
