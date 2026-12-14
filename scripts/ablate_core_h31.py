"""Read-only reproduction, held-out I-V check, and SLO2_FREE ablation for H3.1 CORE fits (scripts/fit_core_h31.py)."""

from __future__ import annotations

import argparse
import json
import math
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import fit_core_h31 as fc


def sample_from_fit(d: dict, idx: int = 0) -> dict:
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
    _, targets = fc.build("CORE")

    rows = []
    for path in a.files:
        d = json.load(open(path))
        cls = d["cls"]
        for idx in a.indices:
            cand = d["candidates"][idx]
            base = sample_from_fit(d, idx)
            r_fit = fc.simulate(base, cls, targets)
            no_s = dict(base)
            for k in list(no_s):
                if k.endswith("g_SLO2_FREE"):
                    no_s[k] = 0.0
            r_no_slo2 = fc.simulate(no_s, cls, targets)
            row = {
                "file": path,
                "cls": cls,
                "index": idx,
                "stored_chi2": round(float(cand["response"]["chi2"]), 4),
                "reproduced_chi2": round(float(r_fit["chi2"]), 4),
                "repro_diff": round(abs(float(r_fit["chi2"]) - float(cand["response"]["chi2"])), 6),
                "no_slo2_free_chi2": round(float(r_no_slo2["chi2"]), 4),
                "chi2_limit": float(r_fit["chi2_limit"]),
                "all_classes_ok": int(r_fit["all_classes_ok"]),
                "slo2_free_gating": {
                    "v_half_mV": round(float(base["v_half_SLO2_FREE_mV"]), 2),
                    "slope_mV": round(float(base["slope_SLO2_FREE_mV"]), 2),
                    "tau_ms": round(float(base["tau_SLO2_FREE_ms"]), 2),
                },
            }
            if cls == "CORE":
                row["per_class_chi2"] = {c: round(float(r_fit[f"{c}__chi2"]), 3) for c in fc.ALL_CLASSES}
                row["slo2_free_g_nS"] = {c: round(float(base[f"{c}__g_SLO2_FREE"]), 3) for c in fc.ALL_CLASSES}
                row["shk1_g_nS"] = {c: round(float(base[f"{c}__g_SHK1"]), 3) for c in fc.ALL_CLASSES}
                row["vd5_slo2_shk1_I70"] = round(float(r_fit["VD5__I70_slo2_shk1"]), 2)
                row["vd05_heldout_rmse_pA"] = round(float(r_fit["VD5__vd05_heldout_rmse_pA"]), 2)
                row["ava_heldout_rmse_mV"] = round(float(r_fit["AVA__heldout_rmse_mV"]), 2)
                row["rmd_states_mV"] = [round(float(r_fit["RMD__rest"]), 2), round(float(r_fit["RMD__up"]), 2), round(float(r_fit["RMD__down"]), 2)]
                row["aser_rin_GOhm"] = round(float(r_fit["ASER__rin_GOhm"]), 2)
            elif cls == "VD5_IV":
                row["vd5_slo2_shk1_I70"] = round(float(r_fit["I70_slo2_shk1"]), 2)
                row["vd05_heldout_rmse_pA"] = round(float(r_fit["vd05_heldout_rmse_pA"]), 2)
            elif cls == "AVA_IV":
                row["ava_heldout_rmse_mV"] = round(float(r_fit["heldout_rmse_mV"]), 2)
            elif cls == "RMD_GHK":
                row["rmd_states_mV"] = [round(float(r_fit["rest"]), 2), round(float(r_fit["up"]), 2), round(float(r_fit["down"]), 2)]
            rows.append(row)
    print(json.dumps(rows, indent=2))


if __name__ == "__main__":
    main()
