"""Read-only: list the gates of the single-compartment model whose time constant exceeds a threshold, at several voltages (AWA prior center)."""

import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import fit_cells_h31 as f

OWNER = {0: "SHL1 a", 1: "SHL1 fast-inact", 2: "SHL1 slow-inact", 3: "SHK1 act", 4: "SHK1 inact", 5: "KVS1 act", 6: "KVS1 inact", 7: "EGL2 act",
         8: "EGL36 g1", 9: "EGL36 g2", 10: "EGL36 g3", 11: "KQT3 g1", 12: "KQT3 g2", 13: "KQT3 g3", 14: "KQT3 slow", 15: "EGL19 m", 16: "EGL19 h",
         17: "UNC2 m", 18: "UNC2 h", 19: "CCA1 m", 20: "CCA1 h", 33: "KCNL", 34: "IRK"}
for i in range(21, 33):
    OWNER[i] = ["SLO1_EGL19", "SLO1_UNC2", "SLO2_EGL19", "SLO2_UNC2"][(i - 21) // 3] + " " + ["bk", "cav_m", "cav_h"][(i - 21) % 3]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--min-tau", type=float, default=50.0)
    a = ap.parse_args()
    f._init()
    fn = f.fnc
    mod = fn.mod
    pri, _ = f.build("AWA")
    base = {p.name: p.center for p in pri}
    p = fn._params(base)
    volts = [-75.0, -60.0, -45.0, -30.0, -10.0]
    rows = {}
    for v in volts:
        s = mod.initial_single_compartment_state(v, p)
        tgt, tau = mod._gate_targets_and_taus(s.voltage_mV, s.calcium_uM, s.gates, None)
        for i in range(35):
            rows.setdefault(i, []).append((float(tau[i]), float(tgt[i])))
    print(f"gates with a time constant of at least {a.min_tau:g} ms at some voltage in {volts}")
    print(f"{'gate':>4} {'owner':<22} " + " ".join(f"tau@{v:>4.0f}" for v in volts) + "  |  steady state at the same voltages")
    for i in sorted(rows, key=lambda k: -max(x[0] for x in rows[k])):
        if max(x[0] for x in rows[i]) >= a.min_tau:
            print(f"{i:>4} {OWNER.get(i, '?'):<22} " + " ".join(f"{x[0]:8.1f}" for x in rows[i]) + "  |  " + " ".join(f"{x[1]:5.2f}" for x in rows[i]))


if __name__ == "__main__":
    main()
