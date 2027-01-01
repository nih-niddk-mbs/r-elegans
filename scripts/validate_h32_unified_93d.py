"""Untruncated validator for H3.2 Unified 93-D Biological Worm checkpoints.

Tests ONE static 93-D parameter vector across:
  1. H3.2 7/7 strict agar gates (Forage, Escape, Stop, NoCue, Sensory-Blocked, dt/2, repro)
  2. 2D spatial benzaldehyde chemotaxis (LEFT, RIGHT, FLAT, FAR_LEFT/FAR_RIGHT, zero_chem, held_V, zero_RIA, dt/2)
  3. Zero-shot liquid swimming wave (wq_liq, fwd_liq)
  4. Exact causal neuropeptide-GPCR ablation (enable_peptides=False)
  5. Exact causal RIM->LGC-55 tyramine ablation (zero_tyramine=True)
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
from r_elegans.body.h31_worm import build_worm_static_assets
from r_elegans.brain.conductance_network_h31 import H31NetworkConfig, build_h31_network_from_core_sample
from r_elegans.brain.molecular_modulators import load_molecular_modulator_assets
from train_h31_chemotaxis_2d import make_2d_plume, make_chemotaxis_worlds
from train_h31_realistic_agar import window_bio_agar_metrics
from train_h32_biounify import make_train_worlds
from train_h32_unified_93d import rollout_h32_unified, score_unified_93d_jax


def _chemo_summary(r, src_x_mm: float | None, src_y_mm: float | None, sample_dt: float = 0.02) -> dict:
    pm = np.asarray(r["pos"]) * 1e3
    hh = np.asarray(r["head"])
    ang = np.asarray(r["angles"])
    i_settle = min(int(round(1.0 / sample_dt)), max(ang.shape[0] - 1, 0))
    out = {
        "end_x_mm": round(float(pm[-1, 0]), 4),
        "end_y_mm": round(float(pm[-1, 1]), 4),
        "d_heading_rad": round(float(hh[-1] - hh[0]), 4),
        "max_rng": round(float(np.max(np.abs(ang[i_settle:]))), 4),
    }
    if src_x_mm is not None and src_y_mm is not None:
        tgt = np.array([src_x_mm, src_y_mm], dtype=np.float64)
        d0 = float(np.linalg.norm(tgt))
        dists = np.linalg.norm(pm - tgt[None, :], axis=1)
        out["ci_end"] = round((d0 - float(dists[-1])) / d0, 4)
        out["ci_best"] = round((d0 - float(np.min(dists))) / d0, 4)
    return out


def validate_one(path: str) -> dict:
    d = json.load(open(path))
    z = jnp.asarray(d["z"], dtype=jnp.float64)
    dt_s = float(d["dt_s"])
    nb = int(d["n_steps_bath"])
    nc = int(d["n_steps_chemo"])
    sub = int(d["brain_substeps"])
    stride = int(d["stride"])
    sdt = dt_s * stride
    i0 = int(round(3.0 / sdt))
    i1 = int(round((nb * dt_s) / sdt))
    arena = d["arena"]
    sx, sy, pk, wd = float(arena["src_x_mm"]), float(arena["src_y_mm"]), float(arena["peak_um"]), float(arena["width_mm"])

    d_core = json.load(open(d["core_fit"]))
    base_net, _ = build_h31_network_from_core_sample(sample_from_fit(d_core, 0), H31NetworkConfig())
    ast_agar = build_worm_static_assets(base_net, medium="agar", proprio_mode="boyle2012")
    ast_liq = build_worm_static_assets(base_net, medium="liquid", proprio_mode="boyle2012")
    mod_ast = load_molecular_modulator_assets()
    bath_worlds = make_train_worlds()
    w_forage, w_escape, w_stop = bath_worlds
    chemo_worlds = make_chemotaxis_worlds(sx, sy, pk, wd, plume_mode="awc_benzaldehyde", awc_pre_adapted=True)
    w_left, w_right, w_flat, w_zero = chemo_worlds

    # 1. Exact reproduction
    repro_loss, _ = jax.jit(
        lambda zz: score_unified_93d_jax(
            zz, ast_agar, ast_liq, mod_ast, bath_worlds, chemo_worlds,
            src_x_mm=sx, src_y_mm=sy,
            chemo_weight=float(d["chemo_weight"]), liquid_weight=float(d["liquid_weight"]),
            escape_weight=float(d.get("escape_weight", 1.0)),
            include_seq_loss=bool(d.get("include_seq_loss", False)),
            seq_weight=float(d.get("seq_weight", 30.0)),
            seq_include_forage1=bool(d.get("seq_include_forage1", False)),
            ta_min_weight=float(d["ta_min_weight"]), ta_target=float(d["ta_target"]),
            dt_s=dt_s, n_steps_bath=nb, n_steps_chemo=nc, brain_substeps=sub, stride=stride,
        )
    )(z)
    repro_diff = abs(float(repro_loss) - float(d["best_loss"]))

    def _run(ast, world, n_st, dt=dt_s, st=stride, **kw):
        return jax.jit(
            lambda zz: rollout_h32_unified(zz, ast, mod_ast, world, dt_s=dt, n_steps=n_st, brain_substeps=sub, stride=st, **kw)
        )(z)

    def _bm(r, a0=i0, a1=i1):
        m = window_bio_agar_metrics(r["angles"], r["pos"], r["head"], r["cord_v"], r["head_v"], r["dv_cmd"], a0, a1, sdt)
        return {
            "fwd": round(float(m["fwd_bl_s"]), 4),
            "wq": round(float(m["adj_wquad"]), 4),
            "freq": round(float(m["dom_freq"]), 4),
            "rng": round(float(jnp.max(jnp.abs(r["angles"][a0:a1]))), 4),
            "ta": round(float(jnp.mean(r["ta_level"][a0:a1])), 4),
        }

    # 2. H3.2 7/7 agar + liquid
    rf = _run(ast_agar, w_forage, nb)
    re = _run(ast_agar, w_escape, nb)
    rs = _run(ast_agar, w_stop, nb)
    rb = _run(ast_agar, w_forage, nb, zero_chemical=True)
    rlq = _run(ast_liq, w_forage, nb)
    rf_dt = _run(ast_agar, w_forage, nb * 2, dt=dt_s * 0.5, st=stride * 2)
    mf, me, ms, mb, mlq, mdt = _bm(rf), _bm(re), _bm(rs), _bm(rb), _bm(rlq), _bm(rf_dt)
    dt_diff_fwd = abs(mf["fwd"] - mdt["fwd"])

    gates_7 = {
        "repro_ok": repro_diff < 1e-2,
        "forage_fwd_ok": mf["fwd"] >= 0.12 and mf["wq"] >= 0.35,
        "escape_rev_ok": me["fwd"] <= -0.12 and me["wq"] <= -0.35,
        "stop_silent_ok": ms["rng"] <= 0.04,
        "blocked_silent_ok": mb["rng"] <= 0.04,
        "dt_half_ok": dt_diff_fwd <= 0.02,
        "liquid_wave_ok": mlq["wq"] >= 0.45,
    }

    # 3. 2D spatial benzaldehyde chemotaxis + controls
    rl = _run(ast_agar, w_left, nc)
    rr = _run(ast_agar, w_right, nc)
    rfl = _run(ast_agar, w_flat, nc)
    rz = _run(ast_agar, w_zero, 1500)
    rh = _run(ast_agar, w_left, nc, hold_voltage=True)
    r_noria_l = _run(ast_agar, w_left, nc, zero_ria_compartments=True)
    w_far_l = make_2d_plume(2.6, +2.0, peak_um=pk, width_mm=2.0, plume_mode="awc_benzaldehyde", awc_pre_adapted=True)
    w_far_r = make_2d_plume(2.6, -2.0, peak_um=pk, width_mm=2.0, plume_mode="awc_benzaldehyde", awc_pre_adapted=True)
    r_far_l = _run(ast_agar, w_far_l, int(round(24.0 / dt_s)))
    r_far_r = _run(ast_agar, w_far_r, int(round(24.0 / dt_s)))

    ch_l = _chemo_summary(rl, sx, +sy)
    ch_r = _chemo_summary(rr, sx, -sy)
    ch_f = _chemo_summary(rfl, None, None)
    ch_z = _chemo_summary(rz, None, None)
    ch_h = _chemo_summary(rh, sx, +sy)
    ch_noria_l = _chemo_summary(r_noria_l, sx, +sy)
    ch_far_l = _chemo_summary(r_far_l, 2.6, +2.0)
    ch_far_r = _chemo_summary(r_far_r, 2.6, -2.0)
    sep = round(ch_l["end_y_mm"] - ch_r["end_y_mm"], 4)

    gates_chemo = {
        "left_ok": ch_l["ci_end"] >= 0.45 and ch_l["end_y_mm"] >= 0.45,
        "right_ok": ch_r["ci_end"] >= 0.45 and ch_r["end_y_mm"] <= -0.45,
        "bilateral_sep_ok": sep >= 0.90,
        "flat_ok": abs(ch_f["end_y_mm"]) <= 0.40 and ch_f["end_x_mm"] >= 1.50,
        "unseen_far_ok": ch_far_l["ci_best"] >= 0.40 and ch_far_r["ci_best"] >= 0.40 and (ch_far_l["end_y_mm"] - ch_far_r["end_y_mm"]) >= 0.80,
        "zero_chem_ok": ch_z["max_rng"] < 0.05 and abs(ch_z["end_y_mm"]) < 0.05,
        "held_v_ok": ch_h["max_rng"] < 0.02,
    }

    # 4. Causal ablations: neuropeptide-GPCR + RIM->LGC-55 tyramine
    mf_np = _bm(_run(ast_agar, w_forage, nb, enable_peptides=False))
    me_np = _bm(_run(ast_agar, w_escape, nb, enable_peptides=False))
    mlq_np = _bm(_run(ast_liq, w_forage, nb, enable_peptides=False))
    me_nt = _bm(_run(ast_agar, w_escape, nb, zero_tyramine=True))

    peps = sorted([(n, round(float(zv), 3)) for n, zv in zip(d["param_names"], d["z"]) if n.startswith("pep_")], key=lambda x: -abs(x[1]))
    steers = [(n, round(float(zv), 3)) for n, zv in zip(d["param_names"], d["z"]) if n in ("ria_steer_gain_nS", "ria_tau_s", "ria_gate_slope", "awc_phasic_gain_nS", "rel_off_AWC_mV")]

    return {
        "file": path,
        "generations_done": d["generations_done"],
        "elapsed_s": d["elapsed_s"],
        "stored_loss": round(float(d["best_loss"]), 5),
        "repro_diff": round(repro_diff, 6),
        "score_7": f"{sum(gates_7.values())}/7",
        "gates_7": gates_7,
        "score_chemo": f"{sum(gates_chemo.values())}/7",
        "gates_chemo": gates_chemo,
        "agar_liquid": {"forage": mf, "escape": me, "stop": ms, "blocked": mb, "liquid": mlq, "dt_diff_fwd": round(dt_diff_fwd, 5)},
        "chemo_15s": {"LEFT": ch_l, "RIGHT": ch_r, "bilateral_sep_mm": sep, "FLAT": ch_f, "ZERO": ch_z, "HELD_V": ch_h, "ZERO_RIA_L": ch_noria_l},
        "unseen_24s": {"FAR_LEFT": ch_far_l, "FAR_RIGHT": ch_far_r},
        "ablations": {
            "no_peptides": {"forage_fwd": mf_np["fwd"], "escape_fwd": me_np["fwd"], "liquid_wq": mlq_np["wq"], "escape_ta": me_np["ta"]},
            "no_tyramine": {"escape_fwd": me_nt["fwd"], "escape_wq": me_nt["wq"]},
        },
        "top_peptides": peps[:6],
        "steer_params_z": steers,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("files", nargs="+")
    a = ap.parse_args()
    print(json.dumps([validate_one(f) for f in a.files], indent=2))


if __name__ == "__main__":
    main()
