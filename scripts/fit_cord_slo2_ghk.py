"""H3.1 fits for Liu 2014 ventral-cord motor neurons (VA5, VB6, VD5) with non-CaV SLO-2 and GHK Ca2+.

Supports both:
- ``--cls CORD``: joint fit of VA5 + VB6 + VD5 sharing one channel-kinetics vector (13 base families +
  3 SLO2_FREE gating params) and the two bath-defined reversals (E_K, E_Na from Liu 2014 solution I),
  with per-class scalars and 18 conductances (116 free parameters, none fixed; 19 quantitative targets).
- ``--cls VA5|VB6|VD5``: independent per-class control fit (68 free parameters, none fixed; 6-7 targets).

Unlike the base linear-E_Ca / CaV-only-SLO2 model, all four Liu 2014 genotypes (wt, slo2, shk1,
slo2_shk1) are scored for rest, and all quantitative +70 mV outward current densities (wt, slo2, and
shk1 in VD5) are scored. ``slo2_shk1`` +70 mV current density is computed and stored as a diagnostic.
Loss = chi-square + 0.5 * sum(z^2) in prior-z space (CMA-ES, bounds +/-3 sd).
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
TARGETS_PATH = os.path.join(HERE, "..", "experiments", "h31_class_targets_v1.json")
PRIORS_PATH = os.path.join(HERE, "..", "experiments", "ephys_priors_v1.json")
CORD_CLASSES = ("VA5", "VB6", "VD5")
GENOS = ("wt", "slo2", "shk1", "slo2_shk1")
CHI2_LIMIT = {6: 12.59, 7: 14.07, 19: 30.14}
CA_OUT_MM = 5.0  # Liu 2014 extracellular solution I (5 mM CaCl2)

SHARED_REVERSALS = ("potassium_reversal_mV", "sodium_reversal_mV")
CLASS_SCALARS = (
    "capacitance_pF",
    "leak_reversal_mV",
    "cell_volume_um3",
    "calcium_equilibrium_uM",
    "calcium_removal_ms",
    "free_calcium_fraction",
)


def _init():
    import jax
    import jax.numpy as jnp

    jax.config.update("jax_enable_x64", True)
    from r_elegans.brain import ephys_priors as pri_mod
    from r_elegans.brain import single_compartment as base_mod
    from r_elegans.brain import single_compartment_slo2_ghk as mod

    idx_slo2 = (base_mod.CHANNEL_INDEX["SLO2_EGL19"], base_mod.CHANNEL_INDEX["SLO2_UNC2"])
    idx_shk1 = base_mod.CHANNEL_INDEX["SHK1"]

    # Genotype masks for base 17 conductances and SLO2_FREE: (wt, slo2, shk1, slo2_shk1)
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

    def _eval_one_class(params, slo2, kinetics):
        def _run_geno(gm, sm):
            p_g = params._replace(conductances_nS=params.conductances_nS * gm)
            s_g = slo2._replace(g_nS=slo2.g_nS * sm)
            rest = mod.settle_rest_slo2_ghk(p_g, s_g, kinetics, v0_mV=-60.0, duration_ms=3000.0, ca_out_mM=CA_OUT_MM)
            i70 = mod.clamp_step_current_density_slo2_ghk(
                p_g, s_g, kinetics, -60.0, 70.0, hold_ms=300.0, step_ms=1200.0, window_ms=100.0, n_samples=10, ca_out_mM=CA_OUT_MM
            )
            return rest, i70

        return jax.vmap(_run_geno)(g_masks_j, s_masks_j)

    globals().update(
        jnp=jnp,
        pri_mod=pri_mod,
        base_mod=base_mod,
        mod=mod,
        _eval_class_jit=jax.jit(_eval_one_class),
    )


def _motor_center(targets: dict) -> dict:
    from r_elegans.brain.ephys_priors import center_from_preset

    cents = [center_from_preset(name)[0] for name in ("AWCON", "RMD")]
    cents.append(avl_center()[0])
    out = dict(cents[1])
    out["conductances_nS"] = {n: float(np.mean([c["conductances_nS"][n] for c in cents])) for n in cents[1]["conductances_nS"]}
    out["potassium_reversal_mV"] = float(targets["motor"]["e_k_center_mV"])
    return out


def _slo2_free_priors(rules: dict, prefix: str = "", include_g: bool = True, include_kin: bool = True) -> list:
    from r_elegans.brain.ephys_priors import Prior

    sr = rules["slo2_free_rules"]
    out = []
    if include_g:
        out.append(Prior(f"{prefix}g_SLO2_FREE", "lognormal", float(sr["conductance_center_nS"]), float(sr["sd_ln_conductance"]), 4))
    if include_kin:
        out.append(Prior("v_half_SLO2_FREE_mV", "normal", float(sr["v_half_center_mV"]), float(sr["v_half_sd_mV"]), 3))
        out.append(Prior("slope_SLO2_FREE_mV", "lognormal", float(sr["slope_center_mV"]), float(sr["slope_sd_ln"]), 1))
        out.append(Prior("tau_SLO2_FREE_ms", "lognormal", float(sr["tau_center_ms"]), float(sr["tau_sd_ln"]), 2))
    return out


def build(cls: str):
    """Build H3.1 float-all priors for a single motor class (68 params) or joint CORD (116 params)."""

    from r_elegans.brain import ephys_priors as pm

    targets = json.load(open(TARGETS_PATH))
    rules = json.load(open(PRIORS_PATH))
    center = _motor_center(targets)
    base_pri = [p for p in pm.build_priors(center, {}, rules=rules, float_absent=True) if p.name != "calcium_reversal_mV"]
    if cls in CORD_CLASSES:
        pri = base_pri + _slo2_free_priors(rules, prefix="", include_g=True, include_kin=True)
        return pri, targets
    if cls != "CORD":
        raise ValueError(f"Unsupported cls: {cls}")

    by_name = {p.name: p for p in base_pri}
    shared: list[pm.Prior] = []
    for k in SHARED_REVERSALS:
        shared.append(by_name[k])
    for fam in rules["kinetic_rules"]["families"]:
        for nm in (f"shift_{fam}_mV", f"slope_scale_{fam}", f"tau_scale_{fam}"):
            shared.append(by_name[nm])
    shared.extend(_slo2_free_priors(rules, prefix="", include_g=False, include_kin=True))

    per_class: list[pm.Prior] = []
    for c in CORD_CLASSES:
        for k in CLASS_SCALARS:
            p = by_name[k]
            per_class.append(pm.Prior(f"{c}__{p.name}", p.kind, p.center, p.sd, p.tier))
        for ch in pm.CHANNEL_NAMES:
            p = by_name[f"g_{ch}"]
            per_class.append(pm.Prior(f"{c}__{p.name}", p.kind, p.center, p.sd, p.tier))
        per_class.extend(_slo2_free_priors(rules, prefix=f"{c}__", include_g=True, include_kin=False))
    return shared + per_class, targets


def _params_from_dict(d: dict, prefix: str = ""):
    def _get(name: str):
        return d[f"{prefix}{name}"] if f"{prefix}{name}" in d else d[name]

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
        v_half_mV=jnp.asarray(d["v_half_SLO2_FREE_mV"], dtype=jnp.float64),
        slope_mV=jnp.asarray(d["slope_SLO2_FREE_mV"], dtype=jnp.float64),
        tau_ms=jnp.asarray(d["tau_SLO2_FREE_ms"], dtype=jnp.float64),
    )
    return p, slo2


def _score_class(sample: dict, c: str, targets: dict, kinetics, prefix: str = "") -> tuple[dict, float, int]:
    p, slo2 = _params_from_dict(sample, prefix=prefix)
    rests_j, i70s_j = _eval_class_jit(p, slo2, kinetics)
    rests = [float(x) for x in np.asarray(rests_j)]
    i70s = [float(x) for x in np.asarray(i70s_j)]
    c_t = targets["motor"]["classes"][c]
    resp, chi, terms = {}, 0.0, 0
    for idx, geno in enumerate(GENOS):
        rest_val = rests[idx]
        i70_val = i70s[idx]
        resp[f"{prefix}rest_{geno}"] = rest_val
        resp[f"{prefix}I70_{geno}"] = i70_val
        mean, se, n = c_t["rest_mV"][geno]
        sd = se * math.sqrt(n)
        chi += ((rest_val - mean) / sd) ** 2
        terms += 1
        if geno in c_t["current_pApF_at_plus70"]:
            c_mean, c_se = c_t["current_pApF_at_plus70"][geno]
            c_sd = c_se * math.sqrt(n)
            chi += ((i70_val - c_mean) / c_sd) ** 2
            terms += 1
    return resp, chi, terms


def simulate(sample: dict, cls: str, targets: dict) -> dict:
    sh, sl, ta = pri_mod.kinetics_arrays(sample, base_mod.KINETIC_FAMILIES)
    kinetics = base_mod.KineticTweaks(
        jnp.asarray(sh, dtype=jnp.float64),
        jnp.asarray(sl, dtype=jnp.float64),
        jnp.asarray(ta, dtype=jnp.float64),
    )
    if cls in CORD_CLASSES:
        resp, chi, terms = _score_class(sample, cls, targets, kinetics, prefix="")
        resp["chi2"] = chi
        resp["chi2_limit"] = CHI2_LIMIT[terms]
        resp["penalty_limit"] = 20.0
        resp["all_classes_ok"] = int(chi <= CHI2_LIMIT[terms])
        return resp
    resp, total_chi, total_terms = {}, 0.0, 0
    all_ok = 1
    for c in CORD_CLASSES:
        r_c, chi_c, t_c = _score_class(sample, c, targets, kinetics, prefix=f"{c}__")
        resp.update(r_c)
        resp[f"{c}__chi2"] = chi_c
        resp[f"{c}__chi2_limit"] = CHI2_LIMIT[t_c]
        if chi_c > CHI2_LIMIT[t_c]:
            all_ok = 0
        total_chi += chi_c
        total_terms += t_c
    resp["chi2"] = total_chi
    resp["chi2_limit"] = CHI2_LIMIT[total_terms]
    resp["penalty_limit"] = 60.0  # 20.0 per class across the 3 joint motor classes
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
    ap.add_argument("--cls", required=True, choices=["CORD", "VA5", "VB6", "VD5"])
    ap.add_argument("--popsize", type=int, default=30)
    ap.add_argument("--gens", type=int, default=2000)
    ap.add_argument("--train-seconds", type=float, default=0.0, help="If > 0, stop optimization cleanly after a completed generation once elapsed >= train_seconds.")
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
        r0 = simulate(base, a.cls, targets)
        t1 = time.time()
        r1 = simulate(base, a.cls, targets)
        t2 = time.time()
        print(f"prior center (compile+eval {t1 - t0:.2f}s, warm eval {t2 - t1:.3f}s):", {k: round(v, 2) for k, v in r1.items()}, flush=True)
        return
    es = cma.CMAEvolutionStrategy([0.0] * len(free), 0.5, {"popsize": a.popsize, "bounds": [-3, 3], "seed": a.seed, "verbose": -9})
    os.makedirs(a.out, exist_ok=True)
    from experiment_records import capture_run_record

    capture_run_record(a.out, os.path.join(HERE, ".."), a)
    path = f"{a.out}/fit_{a.cls}_slo2_ghk_seed{a.seed}.json"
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
                if a.cls == "CORD":
                    bresp = {k: round(best[1][k], 2) for k in ("chi2", "VA5__chi2", "VB6__chi2", "VD5__chi2", "all_classes_ok", "VA5__rest_wt", "VA5__rest_slo2", "VB6__rest_wt", "VB6__rest_slo2", "VD5__rest_wt", "VD5__rest_slo2", "VD5__I70_wt", "VD5__I70_slo2", "VD5__I70_shk1", "VD5__I70_slo2_shk1")}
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
