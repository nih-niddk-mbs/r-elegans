"""Fine read-only sweep of chem_sens_to_inter (uniform & AIB vs non-AIB) on the 24 s H1.2 sequence.

No training. Accepts one or more unified 93-D checkpoints (e.g. UNI_h2_esc and UNI_seq_h1).
Reports live forage1 / stop1 / escape / stop2 / forage2 metrics (fwd BL/s, max |angle| rad, mean RIM mV, mean ta).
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
from r_elegans.body.embodied_sensory import ChemicalBathSchedule
from r_elegans.body.h31_worm import build_worm_static_assets, circuit_priors_bidir
from r_elegans.brain.conductance_network_h31 import H31NetworkConfig, build_h31_network_from_core_sample
from r_elegans.brain.molecular_modulators import load_molecular_modulator_assets
from r_elegans.model import load_builtin_model
from train_h31_realistic_agar import window_bio_agar_metrics
from train_h32_unified_93d import rollout_h32_unified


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


def _sweep_one(ckpt_path: str) -> dict:
    d = json.load(open(ckpt_path))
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
    i_s2i = idx["chem_sens_to_inter"]
    p_s2i = priors[i_s2i]
    z_intact = float(z0[i_s2i])
    sd_s2i = float(p_s2i.sd)

    ids = list(load_builtin_model().neuron_ids)
    mask_s2i = np.asarray(ast.chem_block_masks[0], dtype=np.float64) > 0.5
    base_g = np.asarray(base_net.chemical_g_nS, dtype=np.float64)
    aib_rows = np.array([i for i, n in enumerate(ids) if n in ("AIBL", "AIBR")], dtype=np.int32)
    mask_aib = np.zeros_like(mask_s2i)
    mask_aib[aib_rows, :] = mask_s2i[aib_rows, :]
    mask_non_aib = mask_s2i & (~mask_aib)

    # Summarize targets inside chem_block_masks[0]
    g_s2i = base_g * mask_s2i
    row_sums = g_s2i.sum(axis=1)
    top_rows = np.argsort(-row_sums)[:10]
    mask_info = {
        "n_edges_total": int(mask_s2i.sum()),
        "n_edges_to_AIB": int(mask_aib.sum()),
        "n_edges_to_non_AIB": int(mask_non_aib.sum()),
        "base_g_to_AIB_nS": round(float((base_g * mask_aib).sum()), 3),
        "base_g_to_non_AIB_nS": round(float((base_g * mask_non_aib).sum()), 3),
        "top_targets": [[ids[i], round(float(row_sums[i]), 3)] for i in top_rows if row_sums[i] > 0],
    }

    run_jit = jax.jit(
        lambda zz, chem_g: rollout_h32_unified(
            zz,
            ast._replace(base_net=ast.base_net._replace(chemical_g_nS=chem_g)),
            mod_ast,
            w_seq,
            dt_s=dt_s,
            n_steps=n_24,
            brain_substeps=sub,
            stride=stride,
        )
    )

    def _win(r, t0: float, t1: float) -> dict:
        i0 = int(round(t0 / sdt))
        i1 = min(int(round(t1 / sdt)), int(r["angles"].shape[0]))
        m = window_bio_agar_metrics(r["angles"], r["pos"], r["head"], r["cord_v"], r["head_v"], r["dv_cmd"], i0, i1, sdt)
        return {
            "fwd": round(float(m["fwd_bl_s"]), 4),
            "rng": round(float(jnp.max(jnp.abs(r["angles"][i0:i1]))), 4),
            "rim_mV": round(float(jnp.mean(r["rim_v"][i0:i1])), 2),
            "ta": round(float(jnp.mean(r["ta_level"][i0:i1])), 4),
        }

    def _eval(group: str, label: str, z_aib: float, z_non_aib: float, use_native_z: bool = False) -> dict:
        z = z0.copy()
        if use_native_z:
            cg = base_g
        else:
            # Set chem_sens_to_inter z=0.0 and apply exact per-subset multiplier to base_g.
            z[i_s2i] = 0.0
            cg = base_g.copy()
            cg[mask_aib] = base_g[mask_aib] * np.exp(sd_s2i * z_aib)
            cg[mask_non_aib] = base_g[mask_non_aib] * np.exp(sd_s2i * z_non_aib)
        r = run_jit(jnp.asarray(z, dtype=jnp.float64), jnp.asarray(cg, dtype=jnp.float64))
        f1 = _win(r, 3.0, 6.0)
        s1 = _win(r, 7.0, 9.0)
        es = _win(r, 10.0, 14.0)
        s2 = _win(r, 15.0, 17.0)
        f2 = _win(r, 19.0, 24.0)
        switch_ok = bool(
            f1["fwd"] > 0.05 and s1["rng"] < 0.15 and es["fwd"] < -0.05 and s2["rng"] < 0.15 and f2["fwd"] > 0.05
        )
        return {
            "group": group,
            "label": label,
            "z_aib": round(float(z_aib), 3),
            "z_non_aib": round(float(z_non_aib), 3),
            "switch_ok": switch_ok,
            "forage1": f1,
            "stop1": s1,
            "escape": es,
            "stop2": s2,
            "forage2": f2,
        }

    rows = []
    # Part A: uniform sweep
    uniform_zs = [0.0, 0.5, 1.0, 1.5, 2.0, 2.3, 2.5, 2.7, 2.9, 3.1]
    for zv in uniform_zs:
        rows.append(_eval("uniform", f"z={zv:.1f}", zv, zv))
    rows.append(_eval("uniform", f"intact({z_intact:.3f})", z_intact, z_intact, use_native_z=True))

    # Part B: sens -> AIB varied, non-AIB held intact
    split_zs = [0.0, 1.0, 1.5, 2.0, 2.5]
    for zv in split_zs:
        rows.append(_eval("aib_only", f"aib={zv:.1f},non=intact", zv, z_intact))

    # Part C: sens -> non-AIB varied, AIB held intact
    for zv in split_zs:
        rows.append(_eval("non_aib_only", f"aib=intact,non={zv:.1f}", z_intact, zv))

    return {
        "file": ckpt_path,
        "z_intact_sens_to_inter": round(z_intact, 3),
        "val_intact_sens_to_inter": round(float(p_s2i.center * np.exp(sd_s2i * z_intact)), 3),
        "mask_info": mask_info,
        "n_switch_ok": sum(1 for r in rows if r["switch_ok"]),
        "rows": rows,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("ckpts", nargs="+")
    a = ap.parse_args()
    out = [_sweep_one(p) for p in a.ckpts]
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
