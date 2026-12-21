"""End-to-end Tier-3 validator for UnifiedNeuromodWorm v2 (ALL 14 behaviors in ONE single worm!).

Validates both Tier-3 plasticity & learning modules directly inside unified_v2_omega_seed304.json:
  1. Sensory Adaptation / Habituation: prolonged 5% CO2 first triggers strong escape reversal, then habituates;
     ablate_adaptation preserves full unhabituated escape reversal throughout.
  2. Associative Learning (valence flip): pairing attractive odor CS with aversive US (starvation/shock) builds
     m_assoc and flips recall response from forward foraging to escape reversal; both unpaired (US=0) and
     ablate_learning stay foraging forward.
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
    Tier1World,
    Tier3Config,
    UnifiedWormParams,
    rollout_unified_worm,
)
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

    w_base = ChemicalBathSchedule(
        times_s=jnp.asarray([0.0, 0.2], dtype=jnp.float64),
        concentration_um=jnp.asarray([[0.0, 0.0, 50000.0], [5.0, 0.0, 50000.0]], dtype=jnp.float64),
    )
    t1_co2 = Tier1World(
        times_s=jnp.asarray([0.0, 1.0], dtype=jnp.float64),
        co2_pct=jnp.asarray([0.0, 5.0], dtype=jnp.float64),
        o2_pct=jnp.asarray([21.0, 21.0], dtype=jnp.float64),
        touch_ant=jnp.asarray([0.0, 0.0], dtype=jnp.float64),
        touch_post=jnp.asarray([0.0, 0.0], dtype=jnp.float64),
    )

    def _run(t1: Tier1World | None, t3: Tier3Config, sec: float, **kw):
        res = jax.jit(
            lambda up, ww: rollout_unified_worm(
                up, ast, ww, neuromod=nm, dt_s=a.dt_s, n_steps=int(round(sec / a.dt_s)),
                brain_substeps=a.brain_substeps, stride=a.stride,
                tier1_world=t1, tier3_config=t3, **kw,
            )
        )(uparams, w_base)
        return {k: np.asarray(v) for k, v in res.items()}

    # 1. Sensory Adaptation / Habituation (16 s sustained 5% CO2)
    t3_adapt = Tier3Config(adapt_enabled=True, adapt_strength=0.90, tau_adapt_s=2.0, tau_deadapt_s=8.0)
    r_ad = _run(t1_co2, t3_adapt, sec=16.0)
    r_ad_ab = _run(t1_co2, t3_adapt, sec=16.0, ablate_adaptation=True)

    # 2. Associative Learning (0-6 s CS+US pairing -> 6-12 s recall test)
    t3_assoc = Tier3Config(
        assoc_enabled=True, assoc_cs_present=1.0, assoc_us_aversive=1.0,
        assoc_cond_end_s=6.0, assoc_test_start_s=6.0, tau_assoc_learn_s=1.5, tau_assoc_forget_s=30.0,
    )
    t3_unpaired = t3_assoc._replace(assoc_us_aversive=0.0)
    r_as = _run(None, t3_assoc, sec=12.0)
    r_as_unp = _run(None, t3_unpaired, sec=12.0)
    r_as_ab = _run(None, t3_assoc, sec=12.0, ablate_learning=True)

    res = {
        "unified_json": a.unified_json,
        "adaptation_habituation": {
            "early_co2_1p5_to_4s_fwd": round(_window_fwd(r_ad["pos"], r_ad["head"], ix(1.5), ix(4.0), sample_dt), 4),
            "late_co2_12_to_16s_fwd": round(_window_fwd(r_ad["pos"], r_ad["head"], ix(12.0), ix(16.0), sample_dt), 4),
            "late_m_adapt": round(float(np.mean(r_ad["m_adapt"][ix(12.0):])), 4),
            "ablate_adapt_late_fwd": round(_window_fwd(r_ad_ab["pos"], r_ad_ab["head"], ix(12.0), ix(16.0), sample_dt), 4),
        },
        "associative_learning": {
            "recall_7_to_12s_fwd": round(_window_fwd(r_as["pos"], r_as["head"], ix(7.0), ix(12.0), sample_dt), 4),
            "recall_max_m_assoc": round(float(np.max(r_as["m_assoc"])), 4),
            "unpaired_7_to_12s_fwd": round(_window_fwd(r_as_unp["pos"], r_as_unp["head"], ix(7.0), ix(12.0), sample_dt), 4),
            "ablate_learn_7_to_12s_fwd": round(_window_fwd(r_as_ab["pos"], r_as_ab["head"], ix(7.0), ix(12.0), sample_dt), 4),
        },
    }
    res["checks"] = {
        "adapt_initially_escapes": res["adaptation_habituation"]["early_co2_1p5_to_4s_fwd"] < -0.10,
        "adapt_habituates_late": res["adaptation_habituation"]["late_co2_12_to_16s_fwd"] > res["adaptation_habituation"]["early_co2_1p5_to_4s_fwd"] + 0.25,
        "adapt_causal_ok": res["adaptation_habituation"]["ablate_adapt_late_fwd"] < -0.15,
        "assoc_flips_to_avoid": res["associative_learning"]["recall_7_to_12s_fwd"] < -0.15 and res["associative_learning"]["recall_max_m_assoc"] > 0.60,
        "assoc_unpaired_stays_fwd": res["associative_learning"]["unpaired_7_to_12s_fwd"] > 0.10,
        "assoc_causal_ok": res["associative_learning"]["ablate_learn_7_to_12s_fwd"] > 0.10,
    }
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
