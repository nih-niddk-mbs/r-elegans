"""Read-only report of the 67 circuit block scalars (z[:67]) and 4 pathway release shifts (z[84:88]) of unified 93-D checkpoints.

Prints, per parameter: prior kind/center/sd, z (prior-sd units), decoded value, and a flag when |z| >= 1
(beyond 1 sd) or |z| >= 3.0 (at the optimizer bound region). No simulation, no edits, CPU only.

Usage: python scripts/report_h32_circuit_params.py CKPT.json [CKPT2.json ...]
"""

from __future__ import annotations

import json
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from r_elegans.body.h31_worm import circuit_priors_bidir

ROUTING = (
    "chem_global", "chem_sens_to_inter", "chem_inter_to_cmd", "chem_inter_to_head", "chem_cmd_mutual",
    "chem_head_to_cord", "chem_AVB_to_B", "chem_B_to_D", "chem_D_to_B", "gap_sens_inter", "gap_cmd_mutual",
    "rel_off_sensory", "rel_off_inter", "rel_off_AVB", "rel_off_AVA_RIM", "chemical_gain_nS", "chemo_tonic_logit",
)
PATHWAY_SHIFTS = ("AWA", "AIY", "ASE", "AIB")


def decode(z: float, kind: str, center: float, sd: float) -> float:
    return center + z * sd if kind == "normal" else center * math.exp(z * sd)


def report(path: str) -> None:
    d = json.load(open(path))
    z = np.asarray(d["z"], dtype=np.float64)
    priors = circuit_priors_bidir()
    print(f"\n=== {path}  (len z = {len(z)}) ===")
    print(f"{'param':<22}{'kind':<10}{'center':>9}{'sd':>7}{'z':>8}{'value':>11}  flag  routing")
    n_gt1 = n_gt3 = 0
    for i, p in enumerate(priors):
        zi = float(z[i])
        flag = "B" if abs(zi) >= 3.0 else ("*" if abs(zi) >= 1.0 else " ")
        n_gt1 += abs(zi) >= 1.0
        n_gt3 += abs(zi) >= 3.0
        r = "R" if p.name in ROUTING else ""
        print(f"{p.name:<22}{p.kind:<10}{p.center:>9.3f}{p.sd:>7.2f}{zi:>8.2f}{decode(zi, p.kind, p.center, p.sd):>11.3f}  {flag:<5} {r}")
    print(f"beyond 1 sd: {n_gt1}/{len(priors)}; |z|>=3.0: {n_gt3}/{len(priors)}")
    rs = [float(z[i]) for i, p in enumerate(priors) if p.name in ROUTING]
    print(f"routing scalars (17): {sum(abs(v) >= 1 for v in rs)} beyond 1 sd, {sum(abs(v) >= 3 for v in rs)} with |z|>=3")
    if len(z) >= 88:
        print("pathway release-threshold shifts (mV = 35*clip(z,+-3.5)/3.5):")
        for k, zi in zip(PATHWAY_SHIFTS, z[84:88]):
            print(f"  {k:<4} z={zi:+.2f}  shift={35.0 * float(np.clip(zi, -3.5, 3.5)) / 3.5:+.1f} mV")
    if len(z) >= 93:
        print(f"rel_off_awc (mV) = {-2.0 + 10.0 * float(np.clip(z[92], -3.5, 3.5)):+.1f}")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    for p in sys.argv[1:]:
        report(p)
