"""Single-scalar prior-reset replay on the 24 s H1.2 sequence (read-only, no training).

Replays UNI_h2_esc while resetting ONE scalar at a time toward its prior (half-way: 0.5*z, prior: 0.0):
  - chem_sens_to_inter
  - rel_off_AVA_RIM
  - release_slope_mV
  - chem_head_to_cord, chem_AVB_to_B, chem_inter_to_head, gap_AVA_A (prior center)

Reports for each: n_depol_gt_20mV at t=23 s, hub V_mV at t=23 s, and live forage1/stop1/escape/stop2/forage2 metrics.
"""

from __future__ import annotations

import argparse
import json
import os
import sys

import jax
import jax.numpy as jnp
import numpy as np

jax.config.update("jax_enable_x64", True)

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ablate_core_h31 import sample_from_fit
from r_elegans.body.h31_worm import build_worm_static_assets, circuit_priors_bidir
from r_elegans.brain.conductance_network_h31 import H31NetworkConfig, build_h31_network_from_core_sample
from r_elegans.brain.molecular_modulators import load_molecular_modulator_assets
from train_h31_realistic_agar import window_bio_agar_metrics
from train_h32_unified_93d import rollout_h32_unified
from r_elegans.body.embodied_sensory import ChemicalBathSchedule


def _seq_world() -> ChemicalBathSchedule:
    return ChemicalBathSchedule(
        times_s=jnp.asarray([0.0, 2.0, 6.0, 9.0, 14.0, 17.0], dtype=jnp.float64),
        concentration_um=jnp.asarray([
            [0.0, 0.0, 50000.0],
            [5.0, 0.0, 50000.0],
            [0.0, 0.0, 50000.0],
            [0.0, 0.0, 250000.0],
            [0.0, 0.0, 50000.0],
            [5.0, 0.0, 50000.0],
        ], dtype=jnp.float64),
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("ckpt")
    a = ap.parse_args()

    d = json.load(open(a.ckpt))
    z0 = np.asarray(d["z"], dtype=np.float64)
    dt_s = float(d["dt_s"])
    sub = int(d["brain_substeps"])
    stride = int(d["stride"])
    sdt = dt_s * stride
    n_24 = int(round(24.0 / dt_s))

    d_core = json.load(open(d["core_fit"]))
    base_net, _ = build_h31_network_from_core_sample(sample_from_fit(d_core, 0), H31NetworkConfig())
    ast = build_worm_static_assets(base_net, medium="agar", proprio_mode="boyle2012")
    mod_ast = load_molecular_modulator_assets()
    w_seq = _seq_world()
    priors = circuit_priors_bidir()
    idx = {p.name: i for i, p in enumerate(priors)}

    run_jit = jax.jit(
        lambda zz: rollout_h32_unified(zz, ast, mod_ast, w_seq, dt_s=dt_s, n_steps=n_24, brain_substeps=sub, stride=stride)
    )

    specs: list[tuple[str, str | None, float]] = [
        ("intact", None, 1.0),
        ("chem_sens_to_inter_half", "chem_sens_to_inter", 0.5),
        ("chem_sens_to_inter_z0", "chem_sens_to_inter", 0.0),
        ("rel_off_AVA_RIM_half", "rel_off_AVA_RIM", 0.5),
        ("rel_off_AVA_RIM_z0", "rel_off_AVA_RIM", 0.0),
        ("release_slope_mV_half", "release_slope_mV", 0.5),
        ("release_slope_mV_z0", "release_slope_mV", 0.0),
        ("chem_head_to_cord_z0", "chem_head_to_cord", 0.0),
        ("chem_AVB_to_B_z0", "chem_AVB_to_B", 0.0),
        ("chem_inter_to_head_z0", "chem_inter_to_head", 0.0),
        ("gap_AVA_A_z0", "gap_AVA_A", 0.0),
    ]

    def _win(r, t0: float, t1: float) -> dict:
        i0 = int(round(t0 / sdt))
        i1 = min(int(round(t1 / sdt)), int(r["angles"].shape[0]))
        m = window_bio_agar_metrics(r["angles"], r["pos"], r["head"], r["cord_v"], r["head_v"], r["dv_cmd"], i0, i1, sdt)
        return {
            "fwd": round(float(m["fwd_bl_s"]), 4),
            "wq": round(float(m["adj_wquad"]), 4),
            "rng": round(float(jnp.max(jnp.abs(r["angles"][i0:i1]))), 4),
            "rim_mV": round(float(jnp.mean(r["rim_v"][i0:i1])), 2),
            "ta": round(float(jnp.mean(r["ta_level"][i0:i1])), 4),
        }

    out = []
    for label, name, scale in specs:
        z = z0.copy()
        new_z = None
        if name is not None:
            z[idx[name]] = z0[idx[name]] * scale
            new_z = round(float(z[idx[name]]), 3)
        r = run_jit(jnp.asarray(z, dtype=jnp.float64))
        out.append({
            "case": label,
            "param": name,
            "z_after": new_z,
            "forage1_3_6s": _win(r, 3.0, 6.0),
            "stop1_7_9s": _win(r, 7.0, 9.0),
            "escape_10_14s": _win(r, 10.0, 14.0),
            "stop2_15_17s": _win(r, 15.0, 17.0),
            "forage2_19_24s": _win(r, 19.0, 24.0),
        })
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
