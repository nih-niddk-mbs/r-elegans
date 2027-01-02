"""H3.1 CORE shared-kinetics fitter across 6 locomotion/chemosensory classes under SLO2_FREE + GHK Ca2+.

Modes:
- ``--cls CORE``: joint fit of VA5 + VB6 + VD5 + AVA + RMD + ASER sharing one global channel-kinetics
  vector (39 base tweaks + 3 SLO2_FREE gating params = 42) and shared Liu 2014 bath reversals (E_K, E_Na)
  for VA5/VB6/VD5, with per-class scalars and 18 conductances (194 free parameters, 0 fixed; 46 scored
  targets + 8 held-out I-V targets on VD05 [0, 30 mV] and AVAL [-15, 10 pA]).
- ``--cls VD5_IV``: independent VD5 control (68 free params; 16 train + 4 held-out targets).
- ``--cls AVA_IV``: independent AVA control (68 free params; 14 train + 4 held-out targets).
- ``--cls RMD_GHK``: independent RMD control under SLO2_FREE + GHK (68 free params; 3 Mellem 2008 targets).

Targets: ``experiments/h31_core_targets_v1.json`` (self-contained inside Git, no R_ELEGANS_DATA_DIR needed).
"""

from __future__ import annotations

import argparse
import json
import math
import multiprocessing as mp
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from fit_avl import avl_center

HERE = os.path.dirname(os.path.abspath(__file__))
TARGETS_PATH = os.path.join(HERE, "..", "experiments", "h31_core_targets_v1.json")
TARGETS_V2_PATH = os.path.join(HERE, "..", "experiments", "h31_core_v2_targets.json")
TARGETS_V3_PATH = os.path.join(HERE, "..", "experiments", "h31_core_v3_targets.json")
PRIORS_PATH = os.path.join(HERE, "..", "experiments", "ephys_priors_v1.json")

MOTOR_CLASSES = ("VA5", "VB6", "VD5")
OTHER_CLASSES = ("AVA", "RMD", "ASER")
HUB_V2_CLASSES = ("ASEL", "AVB", "RIM")
HUB_V3_CLASSES = ("ASEL", "AVB", "RIM", "AIY")
ALL_CLASSES = MOTOR_CLASSES + OTHER_CLASSES
ALL_CLASSES_V2 = ALL_CLASSES + HUB_V2_CLASSES
ALL_CLASSES_V3 = ALL_CLASSES + HUB_V3_CLASSES
GENOS = ("wt", "slo2", "shk1", "slo2_shk1")

SHARED_REVERSALS = ("potassium_reversal_mV", "sodium_reversal_mV")
CELL_SCALARS = (
    "capacitance_pF",
    "leak_reversal_mV",
    "cell_volume_um3",
    "calcium_equilibrium_uM",
    "calcium_removal_ms",
    "free_calcium_fraction",
)
# Exact 95% chi-square thresholds for df = 1, 2, 3, 6, 14, 16, 18, 46, 50, 85
CHI2_LIMIT = {1: 3.84, 2: 5.99, 3: 7.81, 6: 12.59, 14: 23.68, 16: 26.30, 18: 28.87, 46: 62.83, 50: 67.50, 85: 107.52}


def _init():
    import jax
    import jax.numpy as jnp

    jax.config.update("jax_enable_x64", True)
    from r_elegans.brain import ephys_priors as pri_mod
    from r_elegans.brain import single_compartment as base_mod
    from r_elegans.brain import single_compartment_slo2_ghk as mod

    idx_slo2 = (base_mod.CHANNEL_INDEX["SLO2_EGL19"], base_mod.CHANNEL_INDEX["SLO2_UNC2"])
    idx_shk1 = base_mod.CHANNEL_INDEX["SHK1"]

    g_masks = np.ones((4, len(base_mod.CHANNEL_NAMES)), dtype=np.float64)
    g_masks[1, idx_slo2[0]] = 0.0
    g_masks[1, idx_slo2[1]] = 0.0
    g_masks[2, idx_shk1] = 0.0
    g_masks[3, idx_slo2[0]] = 0.0
    g_masks[3, idx_slo2[1]] = 0.0
    g_masks[3, idx_shk1] = 0.0
    s_masks = np.array([1.0, 0.0, 1.0, 0.0], dtype=np.float64)
    g_masks_j = jnp.asarray(g_masks)
    s_masks_j = jnp.asarray(s_masks)

    vd_steps_j = jnp.asarray([-10.0, 0.0, 10.0, 20.0, 30.0, 40.0], dtype=jnp.float64)
    ava_curs_j = jnp.asarray([-20.0, -15.0, -10.0, -5.0, 0.0, 5.0, 10.0, 15.0, 20.0], dtype=jnp.float64)

    def _eval_motor(params, slo2, kinetics):
        def _run_geno(gm, sm):
            p_g = params._replace(conductances_nS=params.conductances_nS * gm)
            s_g = slo2._replace(g_nS=slo2.g_nS * sm)
            rest = mod.settle_rest_slo2_ghk(p_g, s_g, kinetics, v0_mV=-60.0, duration_ms=3000.0, ca_out_mM=5.0)
            i70 = mod.clamp_step_current_density_slo2_ghk(
                p_g, s_g, kinetics, -60.0, 70.0, hold_ms=300.0, step_ms=1200.0, window_ms=100.0, n_samples=10, ca_out_mM=5.0
            )
            return rest, i70

        return jax.vmap(_run_geno)(g_masks_j, s_masks_j)

    def _eval_vd05_iv(params, slo2, kinetics):
        return mod.voltage_clamp_iv_summary_slo2_ghk(params, slo2, kinetics, -60.0, vd_steps_j, hold_ms=300.0, step_ms=1200.0, ca_out_mM=5.0)

    def _eval_ava_iv(params, slo2, kinetics):
        return mod.current_clamp_iv_summary_slo2_ghk(params, slo2, kinetics, ava_curs_j, v0_mV=-30.0, settle_ms=2000.0, step_ms=5000.0, ca_out_mM=2.0)

    def _eval_rmd(params, slo2, kinetics):
        st = mod.initial_slo2_ghk_state(-73.0, params, slo2, kinetics, ca_out_mM=2.0)
        st = mod.integrate_slo2_ghk(st, params, slo2, 0.0, 2000.0, kinetics, ca_out_mM=2.0)
        rest = st.base.voltage_mV
        st = mod.integrate_slo2_ghk(st, params, slo2, 10.0, 200.0, kinetics, ca_out_mM=2.0)
        st = mod.integrate_slo2_ghk(st, params, slo2, 0.0, 1000.0, kinetics, ca_out_mM=2.0)
        up = st.base.voltage_mV
        st = mod.integrate_slo2_ghk(st, params, slo2, -10.0, 200.0, kinetics, ca_out_mM=2.0)
        st = mod.integrate_slo2_ghk(st, params, slo2, 0.0, 1000.0, kinetics, ca_out_mM=2.0)
        down = st.base.voltage_mV
        return rest, up, down

    def _eval_aser(params, slo2, kinetics):
        st = mod.initial_slo2_ghk_state(-60.0, params, slo2, kinetics, ca_out_mM=2.0)
        st = mod.integrate_slo2_ghk(st, params, slo2, 0.0, 2000.0, kinetics, ca_out_mM=2.0)
        rest = st.base.voltage_mV
        st2 = mod.integrate_slo2_ghk(st, params, slo2, -2.0, 500.0, kinetics, ca_out_mM=2.0)
        rin = (st2.base.voltage_mV - rest) / -2.0
        return rest, rin

    globals().update(
        jnp=jnp,
        pri_mod=pri_mod,
        base_mod=base_mod,
        mod=mod,
        _eval_motor_jit=jax.jit(_eval_motor),
        _eval_vd05_iv_jit=jax.jit(_eval_vd05_iv),
        _eval_ava_iv_jit=jax.jit(_eval_ava_iv),
        _eval_rmd_jit=jax.jit(_eval_rmd),
        _eval_aser_jit=jax.jit(_eval_aser),
    )


def _class_center_and_ev(cls: str, targets: dict) -> tuple[dict, dict]:
    from r_elegans.brain.ephys_priors import center_from_preset

    awc_c, _ = center_from_preset("AWCON")
    rmd_c, rmd_ev = center_from_preset("RMD")
    avl_c = avl_center()[0]
    if cls == "RMD":
        return dict(rmd_c), dict(rmd_ev)
    out = dict(rmd_c)
    out["conductances_nS"] = {n: float(np.mean([c["conductances_nS"][n] for c in (awc_c, rmd_c, avl_c)])) for n in rmd_c["conductances_nS"]}
    if cls in MOTOR_CLASSES:
        out["potassium_reversal_mV"] = float(targets["motor"]["e_k_center_mV"])
    elif cls == "AVA":
        out["capacitance_pF"] = float(targets["aval_baaiworm_cc"]["capacitance_center_pF"])
    elif cls == "ASER":
        out["capacitance_pF"] = float(targets["ASER"]["capacitance_center_pF"])
    elif cls in HUB_V3_CLASSES and cls in targets:
        out["capacitance_pF"] = float(targets[cls]["capacitance_center_pF"])
    return out, {}


def _slo2_g_prior(rules: dict, cls: str, prefix: str = ""):
    from r_elegans.brain.ephys_priors import Prior

    sr = rules["slo2_free_rules"]
    if cls in MOTOR_CLASSES:
        return Prior(f"{prefix}g_SLO2_FREE", "lognormal", float(sr["conductance_center_nS"]), float(sr["sd_ln_conductance"]), 4)
    # Non-motor classes (AVA, RMD, ASER): half-normal so SLO2_FREE can reach 0 if not needed (e.g. RMD up-state)
    return Prior(f"{prefix}g_SLO2_FREE", "halfnormal", 0.0, float(sr["conductance_center_nS"]), 4)


def _slo2_kin_priors(rules: dict) -> list:
    from r_elegans.brain.ephys_priors import Prior

    sr = rules["slo2_free_rules"]
    return [
        Prior("v_half_SLO2_FREE_mV", "normal", float(sr["v_half_center_mV"]), float(sr["v_half_sd_mV"]), 3),
        Prior("slope_SLO2_FREE_mV", "lognormal", float(sr["slope_center_mV"]), float(sr["slope_sd_ln"]), 1),
        Prior("tau_SLO2_FREE_ms", "lognormal", float(sr["tau_center_ms"]), float(sr["tau_sd_ln"]), 2),
    ]


def build(cls: str):
    """Build H3.1 float-all priors: CORE (194 params) or independent controls VD5_IV/AVA_IV/RMD_GHK (68 each)."""

    from r_elegans.brain import ephys_priors as pm

    tpath = TARGETS_V3_PATH if cls == "CORE_V3" else (TARGETS_V2_PATH if cls == "CORE_V2" else TARGETS_PATH)
    targets = json.load(open(tpath))
    rules = json.load(open(PRIORS_PATH))
    if cls in ("VD5_IV", "AVA_IV", "RMD_GHK"):
        base_cls = {"VD5_IV": "VD5", "AVA_IV": "AVA", "RMD_GHK": "RMD"}[cls]
        c, ev = _class_center_and_ev(base_cls, targets)
        base_pri = [p for p in pm.build_priors(c, ev, rules=rules, float_absent=True) if p.name != "calcium_reversal_mV"]
        return base_pri + [_slo2_g_prior(rules, base_cls), *_slo2_kin_priors(rules)], targets
    if cls not in ("CORE", "CORE_V2", "CORE_V3"):
        raise ValueError(f"Unsupported cls: {cls}")

    # Shared channel kinetics (42) + shared motor bath reversals (2)
    mc, _ = _class_center_and_ev("VA5", targets)
    m_base = {p.name: p for p in pm.build_priors(mc, {}, rules=rules, float_absent=True) if p.name != "calcium_reversal_mV"}
    shared: list[pm.Prior] = []
    for fam in rules["kinetic_rules"]["families"]:
        for nm in (f"shift_{fam}_mV", f"slope_scale_{fam}", f"tau_scale_{fam}"):
            shared.append(m_base[nm])
    shared.extend(_slo2_kin_priors(rules))
    for rev in SHARED_REVERSALS:
        p = m_base[rev]
        shared.append(pm.Prior(f"motor__{p.name}", p.kind, p.center, p.sd, p.tier))

    per_class: list[pm.Prior] = []
    class_list = ALL_CLASSES_V3 if cls == "CORE_V3" else (ALL_CLASSES_V2 if cls == "CORE_V2" else ALL_CLASSES)
    for c in class_list:
        cc, ev = _class_center_and_ev(c, targets)
        by_name = {p.name: p for p in pm.build_priors(cc, ev, rules=rules, float_absent=True) if p.name != "calcium_reversal_mV"}
        scalars = CELL_SCALARS if c in MOTOR_CLASSES else (SHARED_REVERSALS + CELL_SCALARS)
        for k in scalars:
            p = by_name[k]
            per_class.append(pm.Prior(f"{c}__{p.name}", p.kind, p.center, p.sd, p.tier))
        for ch in pm.CHANNEL_NAMES:
            p = by_name[f"g_{ch}"]
            per_class.append(pm.Prior(f"{c}__{p.name}", p.kind, p.center, p.sd, p.tier))
        per_class.append(_slo2_g_prior(rules, c, prefix=f"{c}__"))
    return shared + per_class, targets


def _params_for(sample: dict, prefix: str = "", rev_prefix: str = ""):
    def _get(name: str):
        if f"{prefix}{name}" in sample:
            return sample[f"{prefix}{name}"]
        if rev_prefix and f"{rev_prefix}{name}" in sample:
            return sample[f"{rev_prefix}{name}"]
        return sample[name]

    g = jnp.asarray([_get(f"g_{ch}") for ch in pri_mod.CHANNEL_NAMES], dtype=jnp.float64)
    p = base_mod.SingleCompartmentParams(
        capacitance_pF=jnp.asarray(_get("capacitance_pF"), dtype=jnp.float64),
        conductances_nS=g,
        potassium_reversal_mV=jnp.asarray(_get("potassium_reversal_mV"), dtype=jnp.float64),
        calcium_reversal_mV=jnp.asarray(40.0, dtype=jnp.float64),  # unused by GHK
        sodium_reversal_mV=jnp.asarray(_get("sodium_reversal_mV"), dtype=jnp.float64),
        leak_reversal_mV=jnp.asarray(_get("leak_reversal_mV"), dtype=jnp.float64),
        cell_volume_um3=jnp.asarray(_get("cell_volume_um3"), dtype=jnp.float64),
        calcium_equilibrium_uM=jnp.asarray(_get("calcium_equilibrium_uM"), dtype=jnp.float64),
        calcium_removal_ms=jnp.asarray(_get("calcium_removal_ms"), dtype=jnp.float64),
        free_calcium_fraction=jnp.asarray(_get("free_calcium_fraction"), dtype=jnp.float64),
    )
    slo2 = mod.Slo2FreeParams(
        g_nS=jnp.asarray(_get("g_SLO2_FREE"), dtype=jnp.float64),
        v_half_mV=jnp.asarray(sample["v_half_SLO2_FREE_mV"], dtype=jnp.float64),
        slope_mV=jnp.asarray(sample["slope_SLO2_FREE_mV"], dtype=jnp.float64),
        tau_ms=jnp.asarray(sample["tau_SLO2_FREE_ms"], dtype=jnp.float64),
    )
    return p, slo2


def _score_motor(sample: dict, c: str, targets: dict, kinetics, prefix: str = "", rev_prefix: str = "", with_vd05_iv: bool = False):
    p, slo2 = _params_for(sample, prefix=prefix, rev_prefix=rev_prefix)
    rests_j, i70s_j = _eval_motor_jit(p, slo2, kinetics)
    rests = [float(x) for x in np.asarray(rests_j)]
    i70s = [float(x) for x in np.asarray(i70s_j)]
    c_t = targets["motor"]["classes"][c]
    resp, chi, terms = {}, 0.0, 0
    for idx, geno in enumerate(GENOS):
        resp[f"{prefix}rest_{geno}"] = rests[idx]
        resp[f"{prefix}I70_{geno}"] = i70s[idx]
        mean, se, n = c_t["rest_mV"][geno]
        chi += ((rests[idx] - mean) / (se * math.sqrt(n))) ** 2
        terms += 1
        if geno in c_t["current_pApF_at_plus70"]:
            cm, cse = c_t["current_pApF_at_plus70"][geno]
            chi += ((i70s[idx] - cm) / (cse * math.sqrt(n))) ** 2
            terms += 1
    if with_vd05_iv:
        ceil = targets["vd5_slo2_shk1_i70_ceiling"]
        excess = max(0.0, i70s[3] - float(ceil["upper_pApF"]))
        chi += (excess / float(ceil["sd_pApF"])) ** 2
        terms += 1
        ep_j, lm_j = _eval_vd05_iv_jit(p, slo2, kinetics)
        ep = [float(x) for x in np.asarray(ep_j)]
        lm = [float(x) for x in np.asarray(lm_j)]
        train_sq, ho_sq = [], []
        for i, sw in enumerate(targets["vd05_baaiworm_vc"]["sweeps"]):
            de = ep[i] - float(sw["early_peak_pA"])
            dl = lm[i] - float(sw["late_mean_pA"])
            if sw["split"] == "train":
                chi += (de / float(sw["early_sd_pA"])) ** 2 + (dl / float(sw["late_sd_pA"])) ** 2
                terms += 2
                train_sq.extend([de * de, dl * dl])
            else:
                ho_sq.extend([de * de, dl * dl])
        resp[f"{prefix}vd05_train_rmse_pA"] = math.sqrt(float(np.mean(train_sq)))
        resp[f"{prefix}vd05_heldout_rmse_pA"] = math.sqrt(float(np.mean(ho_sq)))
    return resp, chi, terms


def _score_ava(sample: dict, targets: dict, kinetics, prefix: str = ""):
    p, slo2 = _params_for(sample, prefix=prefix)
    em_j, lm_j = _eval_ava_iv_jit(p, slo2, kinetics)
    em = [float(x) for x in np.asarray(em_j)]
    lm = [float(x) for x in np.asarray(lm_j)]
    chi, terms = 0.0, 0
    train_sq, ho_sq = [], []
    for i, sw in enumerate(targets["aval_baaiworm_cc"]["sweeps"]):
        de = em[i] - float(sw["early_mean_mV"])
        dl = lm[i] - float(sw["late_mean_mV"])
        sd = float(sw["sd_mV"])
        if sw["split"] == "train":
            chi += (de / sd) ** 2 + (dl / sd) ** 2
            terms += 2
            train_sq.extend([de * de, dl * dl])
        else:
            ho_sq.extend([de * de, dl * dl])
    resp = {
        f"{prefix}rest_0pA": lm[4],
        f"{prefix}v_m20pA": lm[0],
        f"{prefix}v_p20pA": lm[8],
        f"{prefix}train_rmse_mV": math.sqrt(float(np.mean(train_sq))),
        f"{prefix}heldout_rmse_mV": math.sqrt(float(np.mean(ho_sq))),
    }
    return resp, chi, terms


def _score_rmd(sample: dict, targets: dict, kinetics, prefix: str = ""):
    p, slo2 = _params_for(sample, prefix=prefix)
    rest_j, up_j, down_j = _eval_rmd_jit(p, slo2, kinetics)
    rest, up, down = float(rest_j), float(up_j), float(down_j)
    rt = targets["RMD"]
    chi = (
        ((rest - rt["rest_mV"][0]) / rt["rest_mV"][1]) ** 2
        + ((up - rt["up_mV"][0]) / rt["up_mV"][1]) ** 2
        + ((down - rt["down_mV"][0]) / rt["down_mV"][1]) ** 2
    )
    bistable_ok = int(abs(rest + 73.0) < 5.0 and -25.0 < up < 0.0 and abs(down + 73.0) < 8.0)
    return {f"{prefix}rest": rest, f"{prefix}up": up, f"{prefix}down": down, f"{prefix}bistable_ok": bistable_ok}, chi, 3, bistable_ok


def _score_aser(sample: dict, targets: dict, kinetics, prefix: str = "", include_rest: bool = False):
    p, slo2 = _params_for(sample, prefix=prefix)
    rest_j, rin_j = _eval_aser_jit(p, slo2, kinetics)
    rest, rin = float(rest_j), float(rin_j)
    at = targets["ASER"]
    chi = (math.log(max(rin, 1e-9) / float(at["input_resistance_GOhm"])) / float(at["input_resistance_ln_sd"])) ** 2
    terms = 1
    if include_rest and "rest_mV" in at:
        rm, rsd = float(at["rest_mV"][0]), float(at["rest_mV"][1])
        chi += ((rest - rm) / rsd) ** 2
        terms += 1
    return {f"{prefix}rest": rest, f"{prefix}rin_GOhm": rin}, chi, terms


def _score_hub_rest(sample: dict, hub_cls: str, targets: dict, kinetics, prefix: str = ""):
    p, slo2 = _params_for(sample, prefix=prefix)
    rest_j, _rin_j = _eval_aser_jit(p, slo2, kinetics)
    rest = float(rest_j)
    rm, rsd = float(targets[hub_cls]["rest_mV"][0]), float(targets[hub_cls]["rest_mV"][1])
    chi = ((rest - rm) / rsd) ** 2
    return {f"{prefix}rest": rest}, chi, 1


def simulate(sample: dict, cls: str, targets: dict) -> dict:
    sh, sl, ta = pri_mod.kinetics_arrays(sample, base_mod.KINETIC_FAMILIES)
    kinetics = base_mod.KineticTweaks(
        jnp.asarray(sh, dtype=jnp.float64),
        jnp.asarray(sl, dtype=jnp.float64),
        jnp.asarray(ta, dtype=jnp.float64),
    )
    if cls == "VD5_IV":
        resp, chi, terms = _score_motor(sample, "VD5", targets, kinetics, with_vd05_iv=True)
        resp.update(chi2=chi, chi2_limit=CHI2_LIMIT[terms], penalty_limit=20.0, all_classes_ok=int(chi <= CHI2_LIMIT[terms]))
        return resp
    if cls == "AVA_IV":
        resp, chi, terms = _score_ava(sample, targets, kinetics)
        resp.update(chi2=chi, chi2_limit=CHI2_LIMIT[terms], penalty_limit=20.0, all_classes_ok=int(chi <= CHI2_LIMIT[terms]))
        return resp
    if cls == "RMD_GHK":
        resp, chi, terms, bok = _score_rmd(sample, targets, kinetics)
        resp.update(chi2=chi, chi2_limit=CHI2_LIMIT[terms], penalty_limit=20.0, all_classes_ok=int(chi <= CHI2_LIMIT[terms] and bok))
        return resp

    resp, total_chi, total_terms = {}, 0.0, 0
    all_ok = 1
    for c in MOTOR_CLASSES:
        r_c, chi_c, t_c = _score_motor(sample, c, targets, kinetics, prefix=f"{c}__", rev_prefix="motor__", with_vd05_iv=(c == "VD5"))
        resp.update(r_c)
        resp[f"{c}__chi2"] = chi_c
        if chi_c > CHI2_LIMIT[t_c]:
            all_ok = 0
        total_chi += chi_c
        total_terms += t_c

    r_ava, chi_ava, t_ava = _score_ava(sample, targets, kinetics, prefix="AVA__")
    resp.update(r_ava)
    resp["AVA__chi2"] = chi_ava
    if chi_ava > CHI2_LIMIT[t_ava]:
        all_ok = 0
    total_chi += chi_ava
    total_terms += t_ava

    r_rmd, chi_rmd, t_rmd, bok = _score_rmd(sample, targets, kinetics, prefix="RMD__")
    resp.update(r_rmd)
    resp["RMD__chi2"] = chi_rmd
    if chi_rmd > CHI2_LIMIT[t_rmd] or not bok:
        all_ok = 0
    total_chi += chi_rmd
    total_terms += t_rmd

    is_v2 = (cls == "CORE_V2")
    r_as, chi_as, t_as = _score_aser(sample, targets, kinetics, prefix="ASER__", include_rest=is_v2)
    resp.update(r_as)
    resp["ASER__chi2"] = chi_as
    if chi_as > CHI2_LIMIT[t_as]:
        all_ok = 0
    total_chi += chi_as
    total_terms += t_as

    if is_v2:
        for hc in HUB_V2_CLASSES:
            r_h, chi_h, t_h = _score_hub_rest(sample, hc, targets, kinetics, prefix=f"{hc}__")
            resp.update(r_h)
            resp[f"{hc}__chi2"] = chi_h
            if chi_h > CHI2_LIMIT[t_h]:
                all_ok = 0
            total_chi += chi_h
            total_terms += t_h

    resp["chi2"] = total_chi
    resp["chi2_limit"] = CHI2_LIMIT[total_terms]
    resp["penalty_limit"] = 180.0 if is_v2 else 120.0  # 20.0 per class across the 9 or 6 joint classes
    resp["all_classes_ok"] = int(all_ok and total_chi <= CHI2_LIMIT[total_terms])
    return resp


def evaluate(args):
    z, names, kinds, centers, sds, base, cls, targets = args
    sample = dict(base)
    for zi, n, k, c, sd in zip(z, names, kinds, centers, sds):
        sample[n] = c + zi * sd if k == "normal" else (sd * abs(zi) if k == "halfnormal" else c * math.exp(zi * sd))
    prior = 0.5 * float(np.sum(np.square(z)))
    try:
        r = simulate(sample, cls, targets)
        if not np.isfinite(r["chi2"]):
            raise ValueError("nonfinite")
        return r["chi2"] + prior, r, sample
    except Exception:
        return 1e4, None, sample


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cls", required=True, choices=["CORE", "CORE_V2", "VD5_IV", "AVA_IV", "RMD_GHK"])
    ap.add_argument("--popsize", type=int, default=40)
    ap.add_argument("--gens", type=int, default=20000)
    ap.add_argument("--train-seconds", type=float, default=0.0)
    ap.add_argument("--workers", type=int, default=5)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--out", required=True)
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    import cma

    _init()
    pri, targets = build(a.cls)
    free = [p for p in pri if p.kind != "fixed"]
    names = [p.name for p in free]
    kinds = [p.kind for p in free]
    centers = [p.center for p in free]
    sds = [p.sd for p in free]
    base = {p.name: p.center for p in pri}
    print(a.cls, len(names), "free parameters, none fixed", flush=True)
    if a.smoke:
        t0 = time.time()
        _ = simulate(base, a.cls, targets)
        t1 = time.time()
        r1 = simulate(base, a.cls, targets)
        t2 = time.time()
        print(f"prior center (compile+eval {t1 - t0:.2f}s, warm eval {t2 - t1:.3f}s):", {k: round(v, 2) for k, v in r1.items()}, flush=True)
        return
    es = cma.CMAEvolutionStrategy([0.0] * len(free), 0.5, {"popsize": a.popsize, "bounds": [-3, 3], "seed": a.seed, "verbose": -9})
    os.makedirs(a.out, exist_ok=True)
    from experiment_records import capture_run_record

    capture_run_record(a.out, os.path.join(HERE, ".."), a)
    path = f"{a.out}/fit_{a.cls}_h31_seed{a.seed}.json"
    allc, t0, restarts = [], time.time(), 0
    with mp.get_context("spawn").Pool(a.workers, initializer=_init) as pool:
        for g in range(a.gens):
            if es.stop():
                restarts += 1
                print(f"gen {g} CMA-ES stop ({es.stop()}); starting fresh restart #{restarts} (seed {a.seed + 100 * restarts})", flush=True)
                es = cma.CMAEvolutionStrategy([0.0] * len(free), 0.5, {"popsize": a.popsize, "bounds": [-3, 3], "seed": a.seed + 100 * restarts, "verbose": -9})
            zs = es.ask()
            res = pool.map(evaluate, [(z, names, kinds, centers, sds, base, a.cls, targets) for z in zs])
            es.tell(zs, [r[0] for r in res])
            for z, r in zip(zs, res):
                allc.append({"loss": r[0], "z": list(map(float, z)), "response": r[1]})
            best = min(res, key=lambda r: r[0])
            bresp = None
            if best[1] is not None:
                if a.cls == "CORE":
                    keys = ("chi2", "VA5__chi2", "VB6__chi2", "VD5__chi2", "AVA__chi2", "RMD__chi2", "ASER__chi2", "all_classes_ok", "VD5__I70_slo2_shk1", "VD5__vd05_heldout_rmse_pA", "AVA__heldout_rmse_mV", "RMD__up")
                    bresp = {k: round(best[1][k], 2) for k in keys}
                elif a.cls == "CORE_V2":
                    keys = ("chi2", "VA5__chi2", "VB6__chi2", "VD5__chi2", "AVA__chi2", "RMD__chi2", "ASER__chi2", "ASEL__chi2", "AVB__chi2", "RIM__chi2", "all_classes_ok", "VD5__vd05_heldout_rmse_pA", "AVA__heldout_rmse_mV", "RMD__up", "ASER__rest", "ASEL__rest", "AVB__rest", "RIM__rest")
                    bresp = {k: round(best[1][k], 2) for k in keys}
                else:
                    bresp = {k: round(v, 2) for k, v in best[1].items()}
            elapsed = time.time() - t0
            print(f"gen {g} (r{restarts}) best {best[0]:.2f} {bresp} t {elapsed:.0f}s", flush=True)
            tmp_path = f"{path}.tmp"
            with open(tmp_path, "w") as fh:
                json.dump(
                    {
                        "names": names,
                        "kinds": kinds,
                        "centers": centers,
                        "sds": sds,
                        "cls": a.cls,
                        "candidates": sorted(allc, key=lambda c: c["loss"])[:200],
                        "generations_done": g + 1,
                        "restarts_done": restarts,
                        "elapsed_s": round(elapsed, 2),
                        "train_seconds": a.train_seconds,
                    },
                    fh,
                )
            os.replace(tmp_path, path)
            if a.train_seconds > 0 and elapsed >= a.train_seconds:
                print(f"reached train_seconds={a.train_seconds:.0f}s cleanly after generation {g + 1} (restarts={restarts})", flush=True)
                break


if __name__ == "__main__":
    main()
