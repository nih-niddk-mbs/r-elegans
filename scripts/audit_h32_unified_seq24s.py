"""Live 24 s H1.2 switching & control audit for H3.2 unified 93-D checkpoints.

Runs ONE static 93-D parameter vector through:
  1. Live 24 s sequence: rest(0-2) -> forage1(2-6) -> stop1(6-9) -> escape(9-14) -> stop2(14-17) -> forage2(17-24 s)
  2. 24 s no-cue control (0 uM diacetyl, 50 mM NaCl)
  3. 24 s sensory-blocked control (zero_chemical=True on the 24 s switching sequence)
  4. Causal peptide ablation (enable_peptides=False) on the SAME live 24 s sequence
"""

from __future__ import annotations

import argparse
import json
import os
import sys

import jax
import jax.numpy as jnp

jax.config.update("jax_enable_x64", True)

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ablate_core_h31 import sample_from_fit
from r_elegans.body.embodied_sensory import ChemicalBathSchedule
from r_elegans.body.h31_worm import build_worm_static_assets
from r_elegans.brain.conductance_network_h31 import H31NetworkConfig, build_h31_network_from_core_sample
from r_elegans.brain.molecular_modulators import load_molecular_modulator_assets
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


def _nocue_world() -> ChemicalBathSchedule:
    return ChemicalBathSchedule(
        times_s=jnp.asarray([0.0], dtype=jnp.float64),
        concentration_um=jnp.asarray([[0.0, 0.0, 50000.0]], dtype=jnp.float64),
    )


def audit_one(path: str) -> dict:
    d = json.load(open(path))
    z = jnp.asarray(d["z"], dtype=jnp.float64)
    dt_s = float(d["dt_s"])
    sub = int(d["brain_substeps"])
    stride = int(d["stride"])
    sdt = dt_s * stride
    n_24 = int(round(24.0 / dt_s))

    d_core = json.load(open(d["core_fit"]))
    base_net, _ = build_h31_network_from_core_sample(sample_from_fit(d_core, 0), H31NetworkConfig())
    ast_agar = build_worm_static_assets(base_net, medium="agar", proprio_mode="boyle2012")
    mod_ast = load_molecular_modulator_assets()
    w_seq = _seq_world()
    w_nc = _nocue_world()

    def _run(world, **kw):
        return jax.jit(
            lambda zz: rollout_h32_unified(zz, ast_agar, mod_ast, world, dt_s=dt_s, n_steps=n_24, brain_substeps=sub, stride=stride, **kw)
        )(z)

    def _win(r, t0: float, t1: float) -> dict:
        i0 = int(round(t0 / sdt))
        i1 = min(int(round(t1 / sdt)), int(r["angles"].shape[0]))
        m = window_bio_agar_metrics(r["angles"], r["pos"], r["head"], r["cord_v"], r["head_v"], r["dv_cmd"], i0, i1, sdt)
        return {
            "fwd": round(float(m["fwd_bl_s"]), 4),
            "wq": round(float(m["adj_wquad"]), 4),
            "rng": round(float(jnp.max(jnp.abs(r["angles"][i0:i1]))), 4),
            "ta": round(float(jnp.mean(r["ta_level"][i0:i1])), 4),
            "rim_mV": round(float(jnp.mean(r["rim_v"][i0:i1])), 2),
        }

    def _phases(r) -> dict:
        return {
            "rest0_1_2s": _win(r, 1.0, 2.0),
            "forage1_3_6s": _win(r, 3.0, 6.0),
            "stop1_7_9s": _win(r, 7.0, 9.0),
            "escape_10_14s": _win(r, 10.0, 14.0),
            "stop2_15_17s": _win(r, 15.0, 17.0),
            "forage2_19_24s": _win(r, 19.0, 24.0),
        }

    r_seq = _run(w_seq)
    r_nc = _run(w_nc)
    r_blk = _run(w_seq, zero_chemical=True)
    r_np = _run(w_seq, enable_peptides=False)

    return {
        "file": path,
        "live_24s_intact": _phases(r_seq),
        "live_24s_no_peptides": _phases(r_np),
        "nocue_3_24s": _win(r_nc, 3.0, 24.0),
        "blocked_3_24s": _win(r_blk, 3.0, 24.0),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("files", nargs="+")
    a = ap.parse_args()
    print(json.dumps([audit_one(f) for f in a.files], indent=2))


if __name__ == "__main__":
    main()
