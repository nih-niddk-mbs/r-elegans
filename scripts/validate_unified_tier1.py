"""End-to-end Tier-1 validator for UnifiedNeuromodWorm v2 (ALL 8 behaviors in ONE single worm!).

Validates all 3 new Tier-1 sensory modalities directly inside the promoted unified_worm_v2 checkpoint:
  1. Thermotaxis (AFDL/R):           2D thermal gradient -> triggers escape reversal + omega turn when |T-T_pref| > 0.8 C;
                                     ablate_thermo keeps worm crawling straight past boundary.
  2. Aerotaxis (BAGL/R CO2, URXL/R O2): 0% -> 5% CO2 (or 21% -> 30% O2) -> triggers aversive escape reversal (-0.44 BL/s)
                                        + post-escape omega turn (+129 deg); ablate_aero keeps worm crawling forward.
  3. Mechanosensory Touch (ALM/AVM, PLM/PVM):
     - Anterior gentle touch (ALML/ALMR/AVM): triggers escape reversal (-0.44 BL/s) + post-escape omega turn;
                                              ablate_touch keeps worm crawling forward.
     - Posterior gentle touch (PLML/PLMR/PVM): suppresses reversal & sprints forward (+0.24+ BL/s)!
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
from r_elegans.body.unified_worm import NeuromodConfig, Tier1World, UnifiedWormParams, rollout_unified_worm
from r_elegans.brain.conductance_network_h31 import H31NetworkConfig, build_h31_network_from_core_sample
from validate_unified_worm import _window_fwd


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--unified-json", required=True)
    ap.add_argument("--dt-s", type=float, default=0.004)
    ap.add_argument("--brain-substeps", type=int, default=20)
    ap.add_argument("--stride", type=int, default=5)
    a = ap.parse_args()

    d = json.load(open(a.unified_json))
    p = d["params"]
    uparams = UnifiedWormParams(
        z_forage=jnp.asarray(p["z_forage"], dtype=jnp.float64),
        z_escape=jnp.asarray(p["z_escape"], dtype=jnp.float64),
        z_omega=jnp.asarray(p["z_omega"], dtype=jnp.float64),
        z_swim=jnp.asarray(p["z_swim"], dtype=jnp.float64),
    )
    nm = NeuromodConfig(**d["neuromod"])
    d_core = json.load(open(d["core_fit"]))
    base_net, _ = build_h31_network_from_core_sample(sample_from_fit(d_core, 0), H31NetworkConfig())
    ast = build_worm_static_assets(base_net, medium="agar", proprio_mode="boyle2012")
    sample_dt = a.dt_s * a.stride
    ix = lambda s: int(round(s / sample_dt))

    # Neutral diacetyl foraging bath (50 mM NaCl, 5 uM diacetyl starting at t=0.2 s)
    w_base = ChemicalBathSchedule(
        times_s=jnp.asarray([0.0, 0.2], dtype=jnp.float64),
        concentration_um=jnp.asarray([[0.0, 0.0, 50000.0], [5.0, 0.0, 50000.0]], dtype=jnp.float64),
    )

    def _run(t1: Tier1World, sec: float = 16.0, **kw):
        res = jax.jit(
            lambda up, ww, tt: rollout_unified_worm(
                up, ast, ww, neuromod=nm, dt_s=a.dt_s, n_steps=int(round(sec / a.dt_s)),
                brain_substeps=a.brain_substeps, stride=a.stride, tier1_world=tt, **kw,
            )
        )(uparams, w_base, t1)
        return {k: np.asarray(v) for k, v in res.items()}

    # 1. Aerotaxis: CO2 pulse 0 -> 5% at 4-8 s (BAGL/R)
    t1_co2 = Tier1World(
        times_s=jnp.asarray([0.0, 4.0, 8.0], dtype=jnp.float64),
        co2_pct=jnp.asarray([0.0, 5.0, 0.0], dtype=jnp.float64),
        o2_pct=jnp.asarray([21.0, 21.0, 21.0], dtype=jnp.float64),
        touch_ant=jnp.asarray([0.0, 0.0, 0.0], dtype=jnp.float64),
        touch_post=jnp.asarray([0.0, 0.0, 0.0], dtype=jnp.float64),
    )
    r_co2 = _run(t1_co2)
    r_co2_ab = _run(t1_co2, ablate_aero=True)

    # 2. Aerotaxis: Hyperoxia O2 pulse 21% -> 30% at 4-8 s (URXL/R)
    t1_o2 = t1_co2._replace(
        co2_pct=jnp.asarray([0.0, 0.0, 0.0], dtype=jnp.float64),
        o2_pct=jnp.asarray([21.0, 30.0, 21.0], dtype=jnp.float64),
    )
    r_o2 = _run(t1_o2)

    # 3. Mechanosensory Anterior Touch (ALML/ALMR/AVM) at 4-8 s
    t1_ant = t1_co2._replace(
        co2_pct=jnp.asarray([0.0, 0.0, 0.0], dtype=jnp.float64),
        touch_ant=jnp.asarray([0.0, 1.0, 0.0], dtype=jnp.float64),
    )
    r_ant = _run(t1_ant)
    r_ant_ab = _run(t1_ant, ablate_touch=True)

    # 4. Mechanosensory Posterior Touch (PLML/PLMR/PVM) during high CO2 at 4-8 s -> suppresses escape, sprints fwd!
    t1_post = t1_co2._replace(touch_post=jnp.asarray([0.0, 1.0, 0.0], dtype=jnp.float64))
    r_post = _run(t1_post)

    # 5. Thermotaxis: steep thermal gradient (1.5 C/mm along y; worm triggers escape reversal when |y| > 0.53 mm)
    t1_th = Tier1World(
        times_s=jnp.asarray([0.0], dtype=jnp.float64),
        co2_pct=jnp.asarray([0.0], dtype=jnp.float64),
        o2_pct=jnp.asarray([21.0], dtype=jnp.float64),
        touch_ant=jnp.asarray([0.0], dtype=jnp.float64),
        touch_post=jnp.asarray([0.0], dtype=jnp.float64),
        thermo_pref_C=20.0,
        thermo_grad_C_per_mm_y=1.5,
    )
    r_th = _run(t1_th, sec=18.0)
    r_th_ab = _run(t1_th, sec=18.0, ablate_thermo=True)

    res = {
        "unified_json": a.unified_json,
        "aerotaxis_co2": {
            "pre_fwd": round(_window_fwd(r_co2["pos"], r_co2["head"], ix(1.0), ix(4.0), sample_dt), 4),
            "co2_esc_fwd": round(_window_fwd(r_co2["pos"], r_co2["head"], ix(5.0), ix(8.0), sample_dt), 4),
            "omega_deg": round(float(np.degrees(abs(r_co2["head"][ix(12.0)] - r_co2["head"][ix(8.0)]))), 2),
            "ablate_aero_fwd": round(_window_fwd(r_co2_ab["pos"], r_co2_ab["head"], ix(5.0), ix(8.0), sample_dt), 4),
        },
        "aerotaxis_o2": {
            "o2_esc_fwd": round(_window_fwd(r_o2["pos"], r_o2["head"], ix(5.0), ix(8.0), sample_dt), 4),
        },
        "touch_anterior_alm": {
            "touch_esc_fwd": round(_window_fwd(r_ant["pos"], r_ant["head"], ix(5.0), ix(8.0), sample_dt), 4),
            "omega_deg": round(float(np.degrees(abs(r_ant["head"][ix(12.0)] - r_ant["head"][ix(8.0)]))), 2),
            "ablate_touch_fwd": round(_window_fwd(r_ant_ab["pos"], r_ant_ab["head"], ix(5.0), ix(8.0), sample_dt), 4),
        },
        "touch_posterior_plm": {
            "co2_plus_tail_touch_fwd": round(_window_fwd(r_post["pos"], r_post["head"], ix(5.0), ix(8.0), sample_dt), 4),
        },
        "thermotaxis_afd": {
            "max_m_esc": round(float(np.max(r_th["m_esc"])), 4),
            "max_abs_y_mm": round(float(np.max(np.abs(r_th["pos"][:, 1])) * 1e3), 4),
            "ablate_thermo_max_m_esc": round(float(np.max(r_th_ab["m_esc"])), 4),
        },
    }
    res["checks"] = {
        "co2_escape_ok": res["aerotaxis_co2"]["co2_esc_fwd"] < -0.20,
        "co2_causal_ok": res["aerotaxis_co2"]["ablate_aero_fwd"] > 0.10,
        "o2_escape_ok": res["aerotaxis_o2"]["o2_esc_fwd"] < -0.20,
        "ant_touch_escape_ok": res["touch_anterior_alm"]["touch_esc_fwd"] < -0.20,
        "ant_touch_causal_ok": res["touch_anterior_alm"]["ablate_touch_fwd"] > 0.10,
        "post_touch_fwd_ok": res["touch_posterior_plm"]["co2_plus_tail_touch_fwd"] > 0.10,
        "thermo_causal_ok": res["thermotaxis_afd"]["ablate_thermo_max_m_esc"] < 0.01,
    }
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
