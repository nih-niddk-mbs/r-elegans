"""End-to-end Tier-2 validator for UnifiedNeuromodWorm v2 (ALL 12 behaviors in ONE single worm!).

Validates all 4 Tier-2 internal-state & physiological behaviors directly inside unified_v2_omega_seed304.json:
  1. Dwelling vs. Roaming (NSML/R serotonin): food_present=1.0 slows forward locomotion vs roaming; ablate_dwelling restores speed.
  2. Sleep / Lethargus (RIS/ALA):             sleep_drive=1.0 causes behavioral quiescence + suppresses pumping; ablate_sleep restores motion.
  3. Defecation Motor Program (AVL/DVB):      periodic pBoc -> aBoc -> Exp burst; ablate_dmp silences it.
  4. Feeding / Pharyngeal Pumping (MC/M3):    ~4.2 Hz pumping on food, suppressed during sleep; ablate_feeding silences it.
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
from r_elegans.body.unified_worm import Tier2Config, NeuromodConfig, UnifiedWormParams, rollout_unified_worm
from r_elegans.brain.conductance_network_h31 import H31NetworkConfig, build_h31_network_from_core_sample
from validate_unified_worm import _window_fwd, _window_rng


def _count_pulses(sig: np.ndarray, thr: float = 0.5) -> int:
    above = (sig >= thr).astype(np.int32)
    return int(np.sum((above[1:] == 1) & (above[:-1] == 0)))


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

    w_base = ChemicalBathSchedule(
        times_s=jnp.asarray([0.0, 0.2], dtype=jnp.float64),
        concentration_um=jnp.asarray([[0.0, 0.0, 50000.0], [5.0, 0.0, 50000.0]], dtype=jnp.float64),
    )

    def _run(t2: Tier2Config, sec: float = 12.0, **kw):
        res = jax.jit(
            lambda up, ww: rollout_unified_worm(
                up, ast, ww, neuromod=nm, dt_s=a.dt_s, n_steps=int(round(sec / a.dt_s)),
                brain_substeps=a.brain_substeps, stride=a.stride, tier2_config=t2, **kw,
            )
        )(uparams, w_base)
        return {k: np.asarray(v) for k, v in res.items()}

    # 1. Roaming (off food) vs Dwelling (on food, NSML/R serotonin) + Feeding (~4.2 Hz MC/M3)
    t2_roam = Tier2Config(food_present=0.0, feeding_enabled=True)
    t2_dwell = Tier2Config(food_present=1.0, feeding_enabled=True, dmp_enabled=True, dmp_period_s=6.0)
    r_roam = _run(t2_roam, sec=12.0)
    r_dwell = _run(t2_dwell, sec=12.0)
    r_dwell_ab = _run(t2_dwell, sec=12.0, ablate_dwelling=True, ablate_dmp=True, ablate_feeding=True)

    # 2. Sleep / Lethargus (RIS/ALA): off-food isolates sleep causality from dwelling; on-food checks pumping suppression
    t2_sleep_off = Tier2Config(food_present=0.0, sleep_drive=1.0, feeding_enabled=True)
    r_sleep_off = _run(t2_sleep_off, sec=10.0)
    r_sleep_off_ab = _run(t2_sleep_off, sec=10.0, ablate_sleep=True)
    t2_sleep_on = Tier2Config(food_present=1.0, sleep_drive=1.0, feeding_enabled=True)
    r_sleep_on = _run(t2_sleep_on, sec=10.0)

    # 3. Quick dwelling slowing curve diagnostic (finds exact partial-slowing gain above oscillator threshold)
    dwell_curve = {}
    for sc in (0.55, 0.70, 0.80, 0.85, 0.90):
        rc = _run(Tier2Config(food_present=1.0, dwell_speed_scale=sc), sec=8.0)
        dwell_curve[f"scale_{sc:.2f}"] = round(_window_fwd(rc["pos"], rc["head"], ix(3.0), ix(8.0), sample_dt), 4)

    res = {
        "unified_json": a.unified_json,
        "dwelling_roaming_nsm": {
            "roam_fwd_bl_s": round(_window_fwd(r_roam["pos"], r_roam["head"], ix(3.0), ix(12.0), sample_dt), 4),
            "dwell_fwd_bl_s": round(_window_fwd(r_dwell["pos"], r_dwell["head"], ix(3.0), ix(12.0), sample_dt), 4),
            "ablate_dwell_fwd_bl_s": round(_window_fwd(r_dwell_ab["pos"], r_dwell_ab["head"], ix(3.0), ix(12.0), sample_dt), 4),
            "dwell_curve_bl_s": dwell_curve,
        },
        "sleep_ris_ala": {
            "sleep_max_rng": round(_window_rng(r_sleep_off["angles"], ix(3.0), ix(10.0)), 4),
            "sleep_fwd_bl_s": round(_window_fwd(r_sleep_off["pos"], r_sleep_off["head"], ix(3.0), ix(10.0), sample_dt), 4),
            "ablate_sleep_fwd_bl_s": round(_window_fwd(r_sleep_off_ab["pos"], r_sleep_off_ab["head"], ix(3.0), ix(10.0), sample_dt), 4),
            "sleep_on_food_pumps_7s": _count_pulses(r_sleep_on["pharynx_act"][ix(3.0):]),
        },
        "dmp_avl_dvb": {
            "exp_pulses_12s_at_6s_period": _count_pulses(r_dwell["dmp_exp"]),
            "ablate_dmp_pulses": _count_pulses(r_dwell_ab["dmp_exp"]),
        },
        "feeding_mc_m3": {
            "pumps_off_food_9s": _count_pulses(r_roam["pharynx_act"][ix(3.0):]),
            "pumps_on_food_9s": _count_pulses(r_dwell["pharynx_act"][ix(3.0):]),
            "pump_hz_on_food": round(_count_pulses(r_dwell["pharynx_act"][ix(3.0):]) / 9.0, 2),
            "ablate_feeding_pumps": _count_pulses(r_dwell_ab["pharynx_act"][ix(3.0):]),
        },
    }
    res["checks"] = {
        "dwelling_slows_vs_roaming": res["dwelling_roaming_nsm"]["dwell_fwd_bl_s"] < 0.70 * res["dwelling_roaming_nsm"]["roam_fwd_bl_s"],
        "dwelling_causal_ok": res["dwelling_roaming_nsm"]["ablate_dwell_fwd_bl_s"] > res["dwelling_roaming_nsm"]["dwell_fwd_bl_s"] + 0.05,
        "sleep_quiescent_ok": abs(res["sleep_ris_ala"]["sleep_fwd_bl_s"]) < 0.015 and res["sleep_ris_ala"]["sleep_max_rng"] < 0.05,
        "sleep_causal_ok": res["sleep_ris_ala"]["ablate_sleep_fwd_bl_s"] > 0.05,
        "dmp_periodic_ok": res["dmp_avl_dvb"]["exp_pulses_12s_at_6s_period"] >= 1,
        "dmp_causal_ok": res["dmp_avl_dvb"]["ablate_dmp_pulses"] == 0,
        "feeding_on_food_ok": res["feeding_mc_m3"]["pump_hz_on_food"] >= 3.0 and res["feeding_mc_m3"]["pumps_off_food_9s"] == 0,
        "feeding_sleep_suppressed": res["sleep_ris_ala"]["sleep_on_food_pumps_7s"] <= 2,
    }
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
