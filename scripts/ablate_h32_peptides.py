"""Causal neuropeptide-GPCR ablation for H3.2 88-D checkpoints (P1_pep_s1, Q1b_from_P1, Q2b_from_P2, ...).

Compares intact 88-D checkpoint vs. exact peptide-zeroed (enable_peptides=False on the same z[:70], z[84:88]
vector — i.e., identical fast synapses, gap junctions, release thresholds, muscles, and RIM->LGC-55 tyramine)
across Forage, Escape, Stop, ta_e, and zero-shot Liquid Swim.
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
from r_elegans.body.h31_worm import build_worm_static_assets
from r_elegans.brain.conductance_network_h31 import H31NetworkConfig, build_h31_network_from_core_sample
from r_elegans.brain.molecular_modulators import load_molecular_modulator_assets
from train_h32_biounify import make_train_worlds, rollout_h32_biounify, window_bio_agar_metrics


def ablate_one(ckpt_path: str) -> dict:
    d = json.load(open(ckpt_path))
    assert bool(d.get("enable_peptides", False)), f"{ckpt_path} does not have enable_peptides=True"
    z_full = jnp.asarray(d["z"], dtype=jnp.float64)
    # Peptide-ablated vector: keep circuit (0:67), tyramine (67:70), pathway_rel (84:88) identical
    z_nopep = jnp.concatenate([z_full[:70], z_full[84:88]])
    dt_s = float(d.get("dt_s", 0.004))
    substeps = int(d.get("brain_substeps", 20))
    stride = int(d.get("stride", 5))
    n_steps = int(d.get("n_steps", 2500))
    sample_dt = dt_s * stride
    i0 = int(round(3.0 / sample_dt))
    i1 = int(round(10.0 / sample_dt))

    d_core = json.load(open(d["core_fit"]))
    base_net, _ = build_h31_network_from_core_sample(sample_from_fit(d_core, 0), H31NetworkConfig())
    ast_agar = build_worm_static_assets(base_net, medium="agar", proprio_mode="boyle2012")
    ast_liq = build_worm_static_assets(base_net, medium="liquid", proprio_mode="boyle2012")
    mod_ast = load_molecular_modulator_assets()
    w_forage, w_escape, w_stop = make_train_worlds()

    # Pure-JAX rollouts (avoid Python float conversion inside jit)
    def _eval_fast(zz, use_pep: bool) -> dict:
        def _single(z, ast, world):
            r = rollout_h32_biounify(
                z, ast, mod_ast, world,
                enable_tyramine=bool(d.get("enable_tyramine", True)),
                enable_peptides=use_pep,
                enable_pathway_rel=bool(d.get("enable_pathway_rel", True)),
                probe_avb_ava_inh=bool(d.get("probe_avb_ava_inh", False)),
                dt_s=dt_s, n_steps=n_steps, brain_substeps=substeps, stride=stride,
            )
            m = window_bio_agar_metrics(r["angles"], r["pos"], r["head"], r["cord_v"], r["head_v"], r["dv_cmd"], i0, i1, sample_dt)
            return m["fwd_bl_s"], m["adj_wquad"], jnp.max(jnp.abs(r["angles"][i0:i1])), jnp.mean(r["ta_level"][i0:i1])

        ff, wqf, _, taf = [float(x) for x in jax.jit(lambda z: _single(z, ast_agar, w_forage))(zz)]
        fe, wqe, _, tae = [float(x) for x in jax.jit(lambda z: _single(z, ast_agar, w_escape))(zz)]
        _, _, sr, _ = [float(x) for x in jax.jit(lambda z: _single(z, ast_agar, w_stop))(zz)]
        fl, wql, _, _ = [float(x) for x in jax.jit(lambda z: _single(z, ast_liq, w_forage))(zz)]
        return {
            "fwd_f": round(ff, 4), "wq_f": round(wqf, 4), "ta_f": round(taf, 4),
            "fwd_e": round(fe, 4), "wq_e": round(wqe, 4), "ta_e": round(tae, 4),
            "stop_rng": round(sr, 4),
            "fwd_liq": round(fl, 4), "wq_liq": round(wql, 4),
        }

    intact = _eval_fast(z_full, True)
    ablated = _eval_fast(z_nopep, False)
    deltas = {k: round(ablated[k] - intact[k], 4) for k in intact}
    peps = [(n, round(z, 3)) for n, z in zip(d["param_names"], d["z"]) if n.startswith("pep_")]
    peps.sort(key=lambda x: abs(x[1]), reverse=True)
    return {"file": ckpt_path, "intact": intact, "ablated_no_peptides": ablated, "delta_abl_minus_intact": deltas, "top_peptides": peps[:6]}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("ckpts", nargs="+")
    a = ap.parse_args()
    out = [ablate_one(p) for p in a.ckpts]
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
