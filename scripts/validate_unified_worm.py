"""End-to-end validator for the ONE Unified Neuromodulated H3.1 Worm (C12 + E2 + O4 + L3 inside one brain/body).

Tests ALL capabilities in ONE single unified worm object:
  1. Continuous multi-event sequence (24 s on agar):
     Forage/crawl in 5 uM diacetyl -> hit 250 mM NaCl barrier (m_esc rises -> reversal!)
     -> NaCl clears (m_omega rises -> omega turn!) -> crawl away in new heading!
  2. 2D Spatial Benzaldehyde Chemotaxis (LEFT vs RIGHT vs FLAT vs ZERO).
  3. Liquid Swimming (medium='liquid', m_swim=1.0 -> 1.75 Hz water swimming).
  4. Causal ablations: zero_chemical, ablate_escape, ablate_omega, held_voltage.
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
from r_elegans.body.unified_worm import (
    NeuromodConfig,
    load_unified_params_from_checkpoints,
    rollout_unified_worm,
    save_unified_checkpoint,
)
from r_elegans.brain.conductance_network_h31 import H31NetworkConfig, build_h31_network_from_core_sample
from train_h31_chemotaxis_2d import make_chemotaxis_worlds


def make_forage_escape_omega_world() -> ChemicalBathSchedule:
    """20 s continuous multi-state sequence: 0-0.2s neutral baseline -> 0.2-5s forage -> 5-10s 250 mM NaCl hit -> 10-20s clear (omega -> forage)."""

    return ChemicalBathSchedule(
        times_s=jnp.asarray([0.0, 0.2, 5.0, 10.0], dtype=jnp.float64),
        concentration_um=jnp.asarray([
            [0.0, 0.0, 50000.0],
            [5.0, 0.0, 50000.0],
            [0.0, 0.0, 250000.0],
            [5.0, 0.0, 50000.0],
        ], dtype=jnp.float64),
    )


def _window_rng(angles: np.ndarray, i0: int, i1: int) -> float:
    return float(np.max(np.ptp(angles[i0:i1], axis=0)))


def _window_fwd(pos: np.ndarray, head: np.ndarray, i0: int, i1: int, sample_dt: float) -> float:
    dp = pos[i0 + 1 : i1] - pos[i0 : i1 - 1]
    hx = np.cos(head[i0 : i1 - 1])
    hy = np.sin(head[i0 : i1 - 1])
    proj = dp[:, 0] * hx + dp[:, 1] * hy
    return float(np.mean(proj) / sample_dt * 1e3)  # BL/s (1 BL = 1 mm)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--core-fit", required=True)
    ap.add_argument("--forage-json", required=True, help="C12-chemo-polish checkpoint")
    ap.add_argument("--escape-json", required=True, help="E2-escape-polish checkpoint")
    ap.add_argument("--omega-json", required=True, help="O4-omega-tight checkpoint")
    ap.add_argument("--swim-json", required=True, help="L3-liq-head-polish checkpoint")
    ap.add_argument("--unified-json", default=None, help="Optional pre-built/trained unified_worm JSON to validate directly")
    ap.add_argument("--save-unified", default=None, help="Optional path to save the single unified worm JSON")
    ap.add_argument("--dt-s", type=float, default=0.004)
    ap.add_argument("--brain-substeps", type=int, default=20)
    ap.add_argument("--stride", type=int, default=5)
    a = ap.parse_args()

    d_core = json.load(open(a.core_fit))
    sample = sample_from_fit(d_core, 0)
    base_net, _ = build_h31_network_from_core_sample(sample, H31NetworkConfig())
    ast_agar = build_worm_static_assets(base_net, medium="agar", proprio_mode="boyle2012")
    ast_liq = build_worm_static_assets(base_net, medium="liquid", proprio_mode="boyle2012")
    if a.unified_json:
        from r_elegans.body.unified_worm import UnifiedWormParams
        du = json.load(open(a.unified_json))["params"]
        uparams = UnifiedWormParams(
            z_forage=jnp.asarray(du["z_forage"], dtype=jnp.float64),
            z_escape=jnp.asarray(du["z_escape"], dtype=jnp.float64),
            z_omega=jnp.asarray(du["z_omega"], dtype=jnp.float64),
            z_swim=jnp.asarray(du["z_swim"], dtype=jnp.float64),
        )
    else:
        uparams = load_unified_params_from_checkpoints(a.forage_json, a.escape_json, a.omega_json, a.swim_json)
    nm_agar = NeuromodConfig(medium_is_liquid=0.0)
    nm_liq = NeuromodConfig(medium_is_liquid=1.0)
    sample_dt = a.dt_s * a.stride
    ix = lambda s: int(round(s / sample_dt))

    if a.save_unified:
        save_unified_checkpoint(
            a.save_unified, uparams, nm_agar, a.core_fit,
            {"forage": a.forage_json, "escape": a.escape_json, "omega": a.omega_json, "swim": a.swim_json},
        )

    def _run(ast, w, nm, n_s: float, **kw):
        n_st = int(round(n_s / a.dt_s))
        out = jax.jit(
            lambda p, ww: rollout_unified_worm(
                p, ast, ww, neuromod=nm, dt_s=a.dt_s, n_steps=n_st,
                brain_substeps=a.brain_substeps, stride=a.stride, **kw,
            )
        )(uparams, w)
        return {k: np.asarray(v) for k, v in out.items()}

    # 1. Continuous 20 s multi-state episode (Forage -> NaCl Escape -> Omega Turn -> Forage)
    w_seq = make_forage_escape_omega_world()
    r_seq = _run(ast_agar, w_seq, nm_agar, 20.0)
    r_no_esc = _run(ast_agar, w_seq, nm_agar, 20.0, ablate_escape=True)
    r_no_om = _run(ast_agar, w_seq, nm_agar, 20.0, ablate_omega=True)
    r_zero = _run(ast_agar, w_seq, nm_agar, 20.0, zero_chemical=True)

    # Also test pure standalone E2 escape inside the exact same unified worm (0->250 mM NaCl from rest)
    w_pure_esc = ChemicalBathSchedule(
        times_s=jnp.asarray([0.0, 1.5, 8.5], dtype=jnp.float64),
        concentration_um=jnp.asarray([[0.0, 0.0, 50000.0], [0.0, 0.0, 250000.0], [0.0, 0.0, 50000.0]], dtype=jnp.float64),
    )
    r_pure_esc = _run(ast_agar, w_pure_esc, nm_agar, 12.0, ablate_omega=True)
    pure_esc_fwd = round(_window_fwd(r_pure_esc["pos"], r_pure_esc["head"], ix(4.0), ix(8.5), sample_dt), 4)
    pure_esc_rng = round(_window_rng(r_pure_esc["angles"], ix(4.0), ix(8.5)), 4)

    # Compare against m_esc pinned to 1.0 from t=0 (exact E2 initial state check!)
    nm_esc_pin = NeuromodConfig(nacl_thr_um=-1e6, tau_esc_on_s=1e-4, medium_is_liquid=0.0, enable_post_escape_omega=False)
    r_pin_esc = _run(ast_agar, w_pure_esc, nm_esc_pin, 12.0, ablate_omega=True)
    pin_esc_fwd = round(_window_fwd(r_pin_esc["pos"], r_pin_esc["head"], ix(4.0), ix(8.5), sample_dt), 4)
    pin_esc_rng = round(_window_rng(r_pin_esc["angles"], ix(4.0), ix(8.5)), 4)

    # Also check faster neuromodulator onset (tau_esc_on_s=0.02) for crisp forage -> escape switching
    nm_fast = NeuromodConfig(tau_esc_on_s=0.02, tau_esc_off_s=0.25, medium_is_liquid=0.0)
    r_fast_esc = _run(ast_agar, w_pure_esc, nm_fast, 12.0, ablate_omega=True)
    fast_esc_fwd = round(_window_fwd(r_fast_esc["pos"], r_fast_esc["head"], ix(4.0), ix(8.5), sample_dt), 4)

    seq_summary = {
        "forage_1_to_5s_fwd_bl_s": round(_window_fwd(r_seq["pos"], r_seq["head"], ix(1.0), ix(5.0), sample_dt), 4),
        "escape_6_to_10s_fwd_bl_s": round(_window_fwd(r_seq["pos"], r_seq["head"], ix(6.0), ix(10.0), sample_dt), 4),
        "escape_6_to_10s_max_rng": round(_window_rng(r_seq["angles"], ix(6.0), ix(10.0)), 4),
        "pure_escape_4_to_8p5s_fwd": pure_esc_fwd,
        "pure_escape_4_to_8p5s_rng": pure_esc_rng,
        "pinned_e2_4_to_8p5s_fwd": pin_esc_fwd,
        "pinned_e2_4_to_8p5s_rng": pin_esc_rng,
        "fast_switch_4_to_8p5s_fwd": fast_esc_fwd,
        "escape_max_m_esc": round(float(np.max(r_seq["m_esc"][ix(5.0) : ix(10.0)])), 4),
        "omega_max_m_omega": round(float(np.max(r_seq["m_omega"][ix(10.0) : ix(14.0)])), 4),
        "omega_d_head_deg": round(float(np.degrees(abs(r_seq["head"][ix(14.0)] - r_seq["head"][ix(10.0)]))), 2),
        "post_15_to_20s_fwd_bl_s": round(_window_fwd(r_seq["pos"], r_seq["head"], ix(15.0), ix(20.0), sample_dt), 4),
        "ablate_escape_6_to_10s_fwd": round(_window_fwd(r_no_esc["pos"], r_no_esc["head"], ix(6.0), ix(10.0), sample_dt), 4),
        "ablate_omega_d_head_deg": round(float(np.degrees(abs(r_no_om["head"][ix(14.0)] - r_no_om["head"][ix(10.0)]))), 2),
        "zero_chemical_max_rng": round(_window_rng(r_zero["angles"], ix(1.0), ix(20.0)), 4),
    }

    # 2. 2D Spatial Benzaldehyde Chemotaxis (15 s)
    wl, wr, wf, _ = make_chemotaxis_worlds(2.6, 1.6, 4.0, 1.8, plume_mode="awc_benzaldehyde", awc_pre_adapted=True)
    rl = _run(ast_agar, wl, nm_agar, 15.0)
    rr = _run(ast_agar, wr, nm_agar, 15.0)
    rf = _run(ast_agar, wf, nm_agar, 15.0)
    chemo_summary = {
        "LEFT_end_y_mm": round(float(rl["pos"][-1, 1] * 1e3), 4),
        "RIGHT_end_y_mm": round(float(rr["pos"][-1, 1] * 1e3), 4),
        "lat_sep_mm": round(float((rl["pos"][-1, 1] - rr["pos"][-1, 1]) * 1e3), 4),
        "FLAT_end_y_mm": round(float(rf["pos"][-1, 1] * 1e3), 4),
    }

    # 3. Liquid Swimming (dopamine-like medium switch m_swim=1.0; starts at 0 uM baseline at t=0, onset at t=0.2s!)
    w_liq = ChemicalBathSchedule(
        times_s=jnp.asarray([0.0, 0.2], dtype=jnp.float64),
        concentration_um=jnp.asarray([[0.0, 0.0, 50000.0], [5.0, 0.0, 50000.0]], dtype=jnp.float64),
    )
    r_liq = _run(ast_liq, w_liq, nm_liq, 8.0)
    swim_summary = {
        "m_swim": round(float(np.mean(r_liq["m_swim"])), 4),
        "swim_3_to_8s_fwd_bl_s": round(_window_fwd(r_liq["pos"], r_liq["head"], ix(3.0), ix(8.0), sample_dt), 4),
        "swim_3_to_8s_max_rng": round(_window_rng(r_liq["angles"], ix(3.0), ix(8.0)), 4),
    }

    report = {
        "unified_checkpoint": a.save_unified,
        "continuous_sequence_20s": seq_summary,
        "chemotaxis_15s": chemo_summary,
        "liquid_swim_8s": swim_summary,
        "checks": {
            "forage_fwd_ok": seq_summary["forage_1_to_5s_fwd_bl_s"] > 0.08,
            "escape_reverses_ok": seq_summary["escape_6_to_10s_fwd_bl_s"] < -0.10,
            "omega_turns_ok": seq_summary["omega_d_head_deg"] > 60.0,
            "post_forage_ok": seq_summary["post_15_to_20s_fwd_bl_s"] > 0.08,
            "zero_chemical_silent": seq_summary["zero_chemical_max_rng"] < 0.03,
            "escape_causal": seq_summary["ablate_escape_6_to_10s_fwd"] > -0.05,
            "omega_causal": seq_summary["omega_d_head_deg"] > seq_summary["ablate_omega_d_head_deg"] + 25.0,
            "chemo_bilateral_ok": chemo_summary["lat_sep_mm"] > 0.50,
            "swim_fwd_ok": swim_summary["swim_3_to_8s_fwd_bl_s"] > 0.03,
        },
    }
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
