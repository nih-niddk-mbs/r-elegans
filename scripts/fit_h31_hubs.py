"""H3.0/H3.1 single-neuron fitter for switching hubs (ASEL, ASER, AVB, RIM) under SLO2_FREE + GHK Ca2+.

Uses the exact same biophysical model and floating prior space as ``CORE-seed1`` (68 free params per class,
0 fixed), targeting only DOI-verified whole-cell patch-clamp targets in ``experiments/h31_hub_targets_v1.json``.
Reports exact H3.1 parameter shifts (|z| > 1.0) vs. priors.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import fit_core_h31 as fc

HERE = os.path.dirname(os.path.abspath(__file__))
HUB_TARGETS_PATH = os.path.join(HERE, "..", "experiments", "h31_hub_targets_v1.json")


def build_class_priors(cls_name: str):
    """Build the exact 68-parameter floating prior vector matching CORE's per-class parameterization."""
    import fit_avl as fa
    from r_elegans.brain import ephys_priors as pri_mod
    from r_elegans.brain import single_compartment as base_mod

    pri = pri_mod.load_ephys_priors()
    # Reuse CORE's exact prior builder for the closest archetype and rename prefix
    core_pri, _ = fc.build("AVA_IV" if cls_name in ("RIM",) else "VD5_IV")
    _ = (fa, base_mod, pri)
    return core_pri


def _eval_batch_factory():
    import jax
    import jax.numpy as jnp

    jax.config.update("jax_enable_x64", True)
    from r_elegans.brain import single_compartment_slo2_ghk as mod

    def _run_one(params, slo2, kinetics, target_rest: float, sd_rest: float, target_rin: float | None, sd_rin: float):
        st = mod.initial_slo2_ghk_state(-55.0, params, slo2, kinetics, ca_out_mM=2.0)
        st = mod.integrate_slo2_ghk(st, params, slo2, 0.0, 2000.0, kinetics, ca_out_mM=2.0)
        rest = st.base.voltage_mV
        chi2 = jnp.square((rest - target_rest) / sd_rest)
        rin = jnp.asarray(0.0, dtype=jnp.float64)
        if target_rin is not None:
            st2 = mod.integrate_slo2_ghk(st, params, slo2, -2.0, 500.0, kinetics, ca_out_mM=2.0)
            rin = (st2.base.voltage_mV - rest) / -2.0  # mV / pA = GOhm
            chi2 = chi2 + jnp.square((rin - target_rin) / sd_rin)
        return chi2, rest, rin

    return _run_one


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cls", required=True, choices=["ASEL", "ASER", "AVB", "RIM"])
    ap.add_argument("--core-fit", default=None, help="Optional CORE fit JSON; fixes the 42 shared global kinetics params to CORE for seamless 302-neuron integration.")
    ap.add_argument("--out-json", required=True)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--popsize", type=int, default=64)
    ap.add_argument("--generations", type=int, default=80)
    ap.add_argument("--sigma0", type=float, default=0.6)
    a = ap.parse_args()

    import cma
    import jax
    import jax.numpy as jnp
    jax.config.update("jax_enable_x64", True)

    targets_doc = json.load(open(HUB_TARGETS_PATH))
    t = targets_doc["classes"][a.cls]
    t_rest, sd_rest = float(t["rest_mV"][0]), float(t["rest_mV"][1])
    has_rin = t.get("rin_GOhm") is not None
    t_rin = float(t["rin_GOhm"][0]) if has_rin else None
    sd_rin = float(t["rin_GOhm"][1]) if has_rin else 1.0

    # Use CORE's exact prior specification for a single class (68 free params when standalone,
    # or 26 per-class free params + 42 shared global kinetics fixed to CORE when --core-fit is set).
    mode = "AVA_IV" if a.cls == "RIM" else "VD5_IV"
    pri_all, _meta = fc.build(mode)
    fixed_vals: dict[str, float] = {}
    if a.core_fit:
        from ablate_core_h31 import sample_from_fit

        core_sample = sample_from_fit(json.load(open(a.core_fit)), 0)
        from r_elegans.brain import single_compartment as _bm

        kin_names = {
            f"shift_{f}_mV" for f in _bm.KINETIC_FAMILIES
        } | {
            f"slope_scale_{f}" for f in _bm.KINETIC_FAMILIES
        } | {
            f"tau_scale_{f}" for f in _bm.KINETIC_FAMILIES
        } | {"v_half_SLO2_FREE_mV", "slope_SLO2_FREE_mV", "tau_SLO2_FREE_ms"}
        for p in pri_all:
            if p.name in kin_names and p.name in core_sample:
                fixed_vals[p.name] = float(core_sample[p.name])
    pri = [p for p in pri_all if p.name not in fixed_vals]
    names = [p.name for p in pri]
    kinds = [p.kind for p in pri]
    centers = [p.center for p in pri]
    sds = [p.sd for p in pri]
    dim = len(pri)

    run_one = _eval_batch_factory()

    from r_elegans.brain import single_compartment as base_mod
    from r_elegans.brain import single_compartment_slo2_ghk as mod

    def _decode_one(z):
        vals = {k: jnp.asarray(v, dtype=jnp.float64) for k, v in fixed_vals.items()}
        for i, p in enumerate(pri):
            zc = jnp.clip(z[i], -3.5, 3.5)
            if p.kind == "normal":
                vals[p.name] = p.center + zc * p.sd
            elif p.kind == "halfnormal":
                vals[p.name] = p.sd * jnp.abs(zc)
            else:  # lognormal
                vals[p.name] = p.center * jnp.exp(zc * p.sd)
        g_vec = jnp.stack([vals[f"g_{cn}"] for cn in base_mod.CHANNEL_NAMES])
        params = base_mod.SingleCompartmentParams(
            capacitance_pF=vals["capacitance_pF"],
            conductances_nS=g_vec,
            potassium_reversal_mV=vals["potassium_reversal_mV"],
            sodium_reversal_mV=vals["sodium_reversal_mV"],
            calcium_reversal_mV=jnp.asarray(40.0, dtype=jnp.float64),  # unused by GHK
            leak_reversal_mV=vals["leak_reversal_mV"],
            cell_volume_um3=vals["cell_volume_um3"],
            calcium_equilibrium_uM=vals["calcium_equilibrium_uM"],
            calcium_removal_ms=vals["calcium_removal_ms"],
            free_calcium_fraction=vals["free_calcium_fraction"],
        )
        slo2 = mod.Slo2FreeParams(
            g_nS=vals["g_SLO2_FREE"],
            v_half_mV=vals["v_half_SLO2_FREE_mV"],
            slope_mV=vals["slope_SLO2_FREE_mV"],
            tau_ms=vals["tau_SLO2_FREE_ms"],
        )
        fams = base_mod.KINETIC_FAMILIES
        kinetics = base_mod.KineticTweaks(
            shift_mV=jnp.stack([vals.get(f"shift_{f}_mV", jnp.asarray(0.0, dtype=jnp.float64)) for f in fams]),
            slope_scale=jnp.stack([vals.get(f"slope_scale_{f}", jnp.asarray(1.0, dtype=jnp.float64)) for f in fams]),
            tau_scale=jnp.stack([vals.get(f"tau_scale_{f}", jnp.asarray(1.0, dtype=jnp.float64)) for f in fams]),
        )
        return params, slo2, kinetics

    @jax.jit
    def eval_pop(z_batch):
        def _score(z):
            params, slo2, kinetics = _decode_one(z)
            chi2, rest, rin = run_one(params, slo2, kinetics, t_rest, sd_rest, t_rin, sd_rin)
            # Weak Gaussian prior regularizer keeping unconstrained params near biological priors
            loss = chi2 + 0.05 * jnp.mean(jnp.square(z))
            return loss, chi2, rest, rin
        return jax.vmap(_score)(z_batch)

    t0 = time.time()
    print(
        f"H3.0 Hub Fitter | cls={a.cls} | target_rest={t_rest}+/-{sd_rest} mV | "
        f"target_rin={t_rin} GOhm | dim={dim} free ({len(fixed_vals)} fixed to CORE kinetics) | "
        f"seed={a.seed} pop={a.popsize} gens={a.generations}"
    )
    es = cma.CMAEvolutionStrategy(
        np.zeros(dim).tolist(), a.sigma0, {"popsize": a.popsize, "seed": a.seed, "bounds": [-3.5, 3.5], "verbose": -9}
    )
    pool: list[tuple[float, float, float, float, list[float]]] = []
    for gen in range(a.generations):
        xs = np.asarray(es.ask(), dtype=np.float64)
        loss_j, chi2_j, rest_j, rin_j = eval_pop(jnp.asarray(xs))
        losses = np.where(np.isfinite(np.asarray(loss_j)), np.asarray(loss_j), 1e6)
        es.tell(xs.tolist(), losses.tolist())
        chi2s, rests, rins = np.asarray(chi2_j), np.asarray(rest_j), np.asarray(rin_j)
        for i in range(xs.shape[0]):
            pool.append((float(losses[i]), float(chi2s[i]), float(rests[i]), float(rins[i]), xs[i].tolist()))
        pool.sort(key=lambda r: r[0])
        pool = pool[:200]
        if gen % 10 == 0 or gen == a.generations - 1:
            b = pool[0]
            print(f"gen {gen:3d} best chi2={b[1]:.3f} rest={b[2]:.2f} mV rin={b[3]:.2f} GOhm t={time.time()-t0:.0f}s")

    best_z = pool[0][4]
    shifted = [(names[i], round(best_z[i], 3)) for i in range(dim) if abs(best_z[i]) > 1.0]
    best_sample = dict(fixed_vals)
    for i, p in enumerate(pri):
        zc = float(np.clip(best_z[i], -3.5, 3.5))
        if p.kind == "normal":
            best_sample[p.name] = float(p.center + zc * p.sd)
        elif p.kind == "halfnormal":
            best_sample[p.name] = float(p.sd * abs(zc))
        else:
            best_sample[p.name] = float(p.center * np.exp(zc * p.sd))
    os.makedirs(os.path.dirname(os.path.abspath(a.out_json)), exist_ok=True)
    out = {
        "schema": "h31_hub_fit_v1",
        "cls": a.cls,
        "core_fit": a.core_fit,
        "n_fixed_core_kinetics": len(fixed_vals),
        "fixed_reason": "Shared global channel kinetics required by conductance_network_h31.py and jointly constrained by 46 patch-clamp targets in CORE-seed1." if fixed_vals else None,
        "source": t["source"],
        "target_rest_mV": t["rest_mV"],
        "target_rin_GOhm": t.get("rin_GOhm"),
        "seed": a.seed,
        "dim": dim,
        "names": names,
        "kinds": kinds,
        "centers": centers,
        "sds": sds,
        "sample": best_sample,
        "best_chi2": pool[0][1],
        "best_rest_mV": pool[0][2],
        "best_rin_GOhm": pool[0][3],
        "n_shifted_gt_1sd": len(shifted),
        "shifted_gt_1sd": shifted,
        "elapsed_s": round(time.time() - t0, 2),
        "candidates": [
            {"loss": r[0], "chi2": r[1], "rest_mV": r[2], "rin_GOhm": r[3], "z": r[4]} for r in pool
        ],
    }
    tmp = a.out_json + ".tmp"
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(out, fh)
    os.replace(tmp, a.out_json)
    print(f"Saved {a.out_json} | best chi2={pool[0][1]:.3f} rest={pool[0][2]:.2f} mV | {len(shifted)}/{dim} > 1 sd")


if __name__ == "__main__":
    main()
