"""Post-run validator for H3.2 single-vector biological forage + stop + escape checkpoints.

Validates:
  1. Trained conditions: Forage (5 uM diacetyl), Escape (250 mM NaCl), Neutral Stop (50 mM NaCl).
  2. H1.2 controls: repeated/varied sequence (forage -> stop -> escape -> stop -> forage),
     21 s no-cue control, sensory-blocked control, and RIM tyramine LGC-55 ablation control.
  3. Strictly held-out test (never trained on): SI liquid swimming (changing ONLY fluid drag).
  4. Numerical checks: reproduction error and dt/2 + substeps*2 refinement check.
  5. H3.1 parameter-shift report: exact count & list of free parameters with |z| > 1.0.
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
from r_elegans.body.h31_worm import build_worm_static_assets
from r_elegans.brain.conductance_network_h31 import H31NetworkConfig, build_h31_network_from_core_sample
from r_elegans.brain.molecular_modulators import load_molecular_modulator_assets
from train_h31_realistic_agar import window_bio_agar_metrics
from train_h32_biounify import make_train_worlds, rollout_h32_biounify, score_biounify_jax


def validate_one(path: str) -> dict:
    d = json.load(open(path))
    z = jnp.asarray(d["z"], dtype=jnp.float64)
    enable_ta = bool(d["enable_tyramine"])
    enable_pep = bool(d.get("enable_peptides", False))
    enable_pr = bool(d.get("enable_pathway_rel", False))
    probe_inh = bool(d.get("probe_avb_ava_inh", False))
    bn_loss = bool(d.get("bottleneck_loss", False))
    seq_loss = bool(d.get("include_seq_loss", False))
    barrier = bool(d.get("preserve_7of7_barrier", False))
    liq_loss = bool(d.get("include_liquid_loss", False))
    seq_weight = float(d.get("seq_weight", 40.0))
    liquid_weight = float(d.get("liquid_weight", 20.0))
    dt_s = float(d.get("dt_s", 0.004))
    substeps = int(d.get("brain_substeps", 20))
    stride = int(d.get("stride", 5))
    n_steps = int(d.get("n_steps", 2500))
    sample_dt = dt_s * stride

    d_core = json.load(open(d["core_fit"]))
    hub_samples = json.load(open(d["hub_fits_json"])) if d.get("hub_fits_json") else None
    base_net, _ = build_h31_network_from_core_sample(
        sample_from_fit(d_core, 0), H31NetworkConfig(), hub_samples=hub_samples
    )
    ast_agar = build_worm_static_assets(base_net, medium="agar", proprio_mode="boyle2012")
    ast_liq = build_worm_static_assets(base_net, medium="liquid", proprio_mode="boyle2012")
    mod_ast = load_molecular_modulator_assets()
    worlds = make_train_worlds()
    w_forage, w_escape, w_stop = worlds

    rk = dict(
        enable_tyramine=enable_ta,
        enable_peptides=enable_pep,
        enable_pathway_rel=enable_pr,
        probe_avb_ava_inh=probe_inh,
        dt_s=dt_s, brain_substeps=substeps, stride=stride,
    )
    repro_loss, repro_m = jax.jit(
        lambda zz: score_biounify_jax(
            zz, ast_agar, mod_ast, worlds,
            bottleneck_loss=bn_loss, include_seq_loss=seq_loss,
            preserve_7of7_barrier=barrier, include_liquid_loss=liq_loss,
            assets_liquid=ast_liq if liq_loss else None,
            seq_weight=seq_weight, liquid_weight=liquid_weight,
            n_steps=n_steps,
            stop_weight=float(d.get("stop_weight", 120.0)),
            amp_weight=float(d.get("amp_weight", 15.0)),
            ta_min_weight=float(d.get("ta_min_weight", 0.0)),
            ta_target=float(d.get("ta_target", 0.10)),
            liquid_speed_bonus=float(d.get("liquid_speed_bonus", 0.0)),
            **rk,
        )
    )(z)
    repro_diff = abs(float(repro_loss) - float(d["best_loss"]))

    # H1.2 repeated/varied timing sequence (24 s: stop -> forage -> stop -> escape -> stop -> forage)
    w_seq = ChemicalBathSchedule(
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
    ix = lambda s: int(round(s / sample_dt))
    r_seq = jax.jit(lambda: rollout_h32_biounify(z, ast_agar, mod_ast, w_seq, n_steps=int(round(24.0 / dt_s)), **rk))()
    r_nc = jax.jit(lambda: rollout_h32_biounify(z, ast_agar, mod_ast, w_stop, n_steps=int(round(21.0 / dt_s)), **rk))()
    r_blk = jax.jit(lambda: rollout_h32_biounify(z, ast_agar, mod_ast, w_forage, zero_chemical=True, n_steps=n_steps, **rk))()
    r_e_nota = jax.jit(lambda: rollout_h32_biounify(z, ast_agar, mod_ast, w_escape, zero_tyramine=True, n_steps=n_steps, **rk))()
    r_liq = jax.jit(lambda: rollout_h32_biounify(z, ast_liq, mod_ast, w_forage, n_steps=n_steps, **rk))()
    r_fine = jax.jit(lambda: rollout_h32_biounify(z, ast_agar, mod_ast, w_forage, enable_tyramine=enable_ta, enable_peptides=enable_pep, enable_pathway_rel=enable_pr, probe_avb_ava_inh=probe_inh, dt_s=dt_s * 0.5, n_steps=n_steps * 2, brain_substeps=substeps * 2, stride=stride * 2))()
    r_coarse = jax.jit(lambda: rollout_h32_biounify(z, ast_agar, mod_ast, w_forage, n_steps=n_steps, **rk))()

    mf_seq = window_bio_agar_metrics(r_seq["angles"], r_seq["pos"], r_seq["head"], r_seq["cord_v"], r_seq["head_v"], r_seq["dv_cmd"], ix(3.0), ix(6.0), sample_dt)
    me_seq = window_bio_agar_metrics(r_seq["angles"], r_seq["pos"], r_seq["head"], r_seq["cord_v"], r_seq["head_v"], r_seq["dv_cmd"], ix(10.0), ix(14.0), sample_dt)
    mr_seq = window_bio_agar_metrics(r_seq["angles"], r_seq["pos"], r_seq["head"], r_seq["cord_v"], r_seq["head_v"], r_seq["dv_cmd"], ix(19.0), ix(24.0), sample_dt)
    m_nota = window_bio_agar_metrics(r_e_nota["angles"], r_e_nota["pos"], r_e_nota["head"], r_e_nota["cord_v"], r_e_nota["head_v"], r_e_nota["dv_cmd"], ix(3.0), ix(10.0), sample_dt)
    m_liq = window_bio_agar_metrics(r_liq["angles"], r_liq["pos"], r_liq["head"], r_liq["cord_v"], r_liq["head_v"], r_liq["dv_cmd"], ix(3.0), ix(10.0), sample_dt)
    m_c = window_bio_agar_metrics(r_coarse["angles"], r_coarse["pos"], r_coarse["head"], r_coarse["cord_v"], r_coarse["head_v"], r_coarse["dv_cmd"], ix(3.0), ix(10.0), sample_dt)
    m_f = window_bio_agar_metrics(r_fine["angles"], r_fine["pos"], r_fine["head"], r_fine["cord_v"], r_fine["head_v"], r_fine["dv_cmd"], ix(3.0), ix(10.0), sample_dt)

    return {
        "file": path,
        "enable_tyramine": enable_ta,
        "enable_peptides": enable_pep,
        "enable_pathway_rel": enable_pr,
        "probe_avb_ava_inh": probe_inh,
        "bottleneck_loss": bn_loss,
        "include_seq_loss": seq_loss,
        "preserve_7of7_barrier": barrier,
        "include_liquid_loss": liq_loss,
        "seq_weight": seq_weight,
        "liquid_weight": liquid_weight,
        "generations_done": d["generations_done"],
        "elapsed_s": d["elapsed_s"],
        "stored_loss": d["best_loss"],
        "reproduced_loss": round(float(repro_loss), 5),
        "repro_diff": round(repro_diff, 6),
        "n_shifted_gt_1sd": d["n_shifted_gt_1sd"],
        "shifted_gt_1sd": d["shifted_gt_1sd"],
        "nominal": {k: round(float(v), 4) for k, v in repro_m.items()},
        "h12_sequence_24s": {
            "rest0_rng": round(float(jnp.max(jnp.abs(r_seq["angles"][:ix(2.0)]))), 4),
            "forage1_fwd": round(float(mf_seq["fwd_bl_s"]), 4),
            "stop1_rng": round(float(jnp.max(jnp.abs(r_seq["angles"][ix(7.0):ix(9.0)]))), 4),
            "escape_fwd": round(float(me_seq["fwd_bl_s"]), 4),
            "stop2_rng": round(float(jnp.max(jnp.abs(r_seq["angles"][ix(15.0):ix(17.0)]))), 4),
            "forage2_fwd": round(float(mr_seq["fwd_bl_s"]), 4),
            "nocue_21s_rng": round(float(jnp.max(jnp.abs(r_nc["angles"][ix(3.0):]))), 4),
            "sensory_blocked_rng": round(float(jnp.max(jnp.abs(r_blk["angles"][ix(3.0):]))), 4),
        },
        "tyramine_ablation": {
            "escape_fwd_no_tyramine": round(float(m_nota["fwd_bl_s"]), 4),
            "escape_wquad_no_tyramine": round(float(m_nota["adj_wquad"]), 4),
        },
        "held_out_liquid_swim": {
            "fwd_bl_s": round(float(m_liq["fwd_bl_s"]), 4),
            "dom_freq_hz": round(float(m_liq["dom_freq"]), 4),
            "adj_wquad": round(float(m_liq["adj_wquad"]), 4),
        },
        "dt_half_check": {
            "coarse_fwd": round(float(m_c["fwd_bl_s"]), 4),
            "fine_fwd": round(float(m_f["fwd_bl_s"]), 4),
            "abs_diff_fwd": round(abs(float(m_c["fwd_bl_s"] - m_f["fwd_bl_s"])), 4),
        },
        "checks": {
            "repro_ok": repro_diff < 1e-3,
            "forage_fwd_ok": float(repro_m["fwd_f"]) >= 0.12 and float(repro_m["wq_f"]) >= 0.35,
            "escape_rev_ok": float(repro_m["fwd_e"]) <= -0.12 and float(repro_m["wq_e"]) <= -0.35,
            "stop_silent_ok": float(repro_m["stop_rng"]) <= 0.04,
            "nocue_21s_silent": float(jnp.max(jnp.abs(r_nc["angles"][ix(3.0):]))) <= 0.04,
            "sensory_blocked_silent": float(jnp.max(jnp.abs(r_blk["angles"][ix(3.0):]))) <= 0.04,
            "dt_half_ok": abs(float(m_c["fwd_bl_s"] - m_f["fwd_bl_s"])) <= 0.05,
        },
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("files", nargs="+")
    a = ap.parse_args()
    print(json.dumps([validate_one(f) for f in a.files], indent=2))


if __name__ == "__main__":
    main()
