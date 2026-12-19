"""Untruncated 30 s validator for unified bi-directional Forward (MOV-01) + Stop + Backward Reversal (MOV-02) worms."""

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
from r_elegans.body.h31_worm import (
    build_worm_static_assets,
    circuit_priors_bidir,
    decode_circuit_z,
    rollout_h31_worm,
)
from r_elegans.brain.conductance_network_h31 import H31NetworkConfig, build_h31_network_from_core_sample
from train_h31_bidir_agar import (
    BIDIR_SPEC,
    make_bidir_schedules,
    make_nacl_escape_worlds,
    score_bidir_agar_jax,
    score_rev_only_agar_jax,
)
from train_h31_realistic_agar import window_bio_agar_metrics
from train_h31_swim_stage1b import make_neutral_world


def _fmt(m: dict) -> dict[str, float]:
    keys = (
        "tail_brms", "mid_brms", "head_brms", "min_reg_brms",
        "tail_rng", "mid_rng", "head_rng", "max_rng",
        "min_cyc", "adj_wquad", "fwd_bl_s", "dom_freq", "peak_freq", "band_frac",
        "cord_ac_mV", "head_ac_mV", "dv_ac",
    )
    return {k: round(float(m[k]), 4) for k in keys if k in m}


def _top_params(z_list, vals_np, priors, k=16):
    z_np = np.asarray(z_list, dtype=np.float64)
    top_idx = np.argsort(-np.abs(z_np))[:k]
    return {priors[i].name: {"z": round(float(z_np[i]), 2), "val": round(float(vals_np[i]), 4)} for i in top_idx}


def validate_bidir_agar(path: str, index: int = 0) -> dict:
    d = json.load(open(path))
    cand = d["candidates"][index]
    z = jnp.asarray(cand["z"], dtype=jnp.float64)
    cfg_r = d["config"]
    dt_s = float(cfg_r["dt_s"])
    substeps = int(cfg_r["brain_substeps"])
    stride = int(cfg_r["stride"])
    avb_pA = float(d.get("avb_pA", 20.0))
    pvc_pA = float(d.get("pvc_pA", 20.0))
    ava_pA = float(d.get("ava_pA", 20.0))
    sample_dt = dt_s * stride
    ix = lambda s: int(round(s / sample_dt))
    f_lo, f_hi = BIDIR_SPEC["f_lo_hz"], BIDIR_SPEC["f_hi_hz"]

    d_core = json.load(open(d["core_fit"]))
    sample = sample_from_fit(d_core, int(d.get("core_index", 0)))
    base_net, _ = build_h31_network_from_core_sample(sample, H31NetworkConfig())
    assets = build_worm_static_assets(base_net, medium="agar", proprio_mode="boyle2012")
    priors = circuit_priors_bidir()
    vals = decode_circuit_z(z, priors)
    vals_np = np.asarray(vals)
    wn = make_neutral_world()

    # 1. Exact reproduction
    mode = str(d.get("mode", "bidir"))
    decouple_avb_gap = bool(d.get("decouple_avb_gap", False))
    chemo_tonic_min = float(d.get("chemo_tonic_min", 0.50 if mode == "rev_sensory" else 0.0))
    n_tr_a, n_tr_b = int(cfg_r["train_n_steps_a"]), int(cfg_r["train_n_steps_b"])
    if mode == "rev_sensory":
        wa_tr, wb_tr = make_nacl_escape_worlds("rev_train_16s")
        repro_loss, _ = jax.jit(
            lambda zv: score_rev_only_agar_jax(
                zv, assets, priors, wa_tr, None, None,
                world_b=wb_tr, chemo_tonic_min=chemo_tonic_min, decouple_avb_gap=decouple_avb_gap,
                dt_s=dt_s, n_steps_a=n_tr_a, n_steps_b=n_tr_b, brain_substeps=substeps, stride=stride,
            )
        )(z)
    else:
        tr_proto = "rev_train_16s" if mode == "rev_only" else "train_22s"
        score_fn = score_rev_only_agar_jax if mode == "rev_only" else score_bidir_agar_jax
        sa_tr, sb_tr = make_bidir_schedules(
            assets, avb_pA=avb_pA, pvc_pA=pvc_pA, ava_pA=ava_pA,
            n_chunks_a=n_tr_a // stride, n_chunks_b=n_tr_b // stride, sample_dt=sample_dt, protocol=tr_proto,
        )
        repro_loss, _ = jax.jit(
            lambda zv: score_fn(
                zv, assets, priors, wn, sa_tr, sb_tr,
                decouple_avb_gap=decouple_avb_gap,
                dt_s=dt_s, n_steps_a=n_tr_a, n_steps_b=n_tr_b, brain_substeps=substeps, stride=stride,
            )
        )(z)
    repro_diff = abs(float(repro_loss) - float(cand["loss"]))

    def _run(v, n_st: int, sc, w=wn):
        return jax.jit(
            lambda vv, ss, ww: rollout_h31_worm(
                vv, assets, ww, dt_s=dt_s, n_steps=n_st, brain_substeps=substeps,
                injected_schedule_pA=ss, enable_a_proprio=True, decouple_avb_gap=decouple_avb_gap,
                chemo_tonic_min=chemo_tonic_min, stride=stride, return_diagnostics=True,
            )
        )(v, sc, w)

    wm = lambda a, p, h, c, hv, dv, s0, s1: _fmt(
        window_bio_agar_metrics(a, p, h, c, hv, dv, ix(s0), ix(s1), sample_dt, f_lo=f_lo, f_hi=f_hi)
    )

    if mode in ("rev_only", "rev_sensory"):
        n_steps_24 = int(round(24.0 / dt_s))
        if mode == "rev_sensory":
            wa_24, wb_24 = make_nacl_escape_worlds("rev_val_24s")
            wv_24, _ = make_nacl_escape_worlds("rev_varied_24s")
            sa_24 = sb_24 = sv_24 = None
        else:
            wa_24 = wb_24 = wv_24 = wn
            sa_24, sb_24 = make_bidir_schedules(
                assets, avb_pA=avb_pA, pvc_pA=pvc_pA, ava_pA=ava_pA,
                n_chunks_a=n_steps_24 // stride, n_chunks_b=n_steps_24 // stride, sample_dt=sample_dt, protocol="rev_val_24s",
            )
            sv_24, _ = make_bidir_schedules(
                assets, avb_pA=avb_pA, pvc_pA=pvc_pA, ava_pA=ava_pA,
                n_chunks_a=n_steps_24 // stride, n_chunks_b=n_steps_24 // stride, sample_dt=sample_dt, protocol="rev_varied_24s",
            )
        aa, pa, ha, ca, hva, dva = _run(vals, n_steps_24, sa_24, wa_24)
        ab, pb, hb, cb, hvb, dvb = _run(vals, n_steps_24, sb_24, wb_24)
        full_24s = {
            "rest0_1_to_3s": wm(aa, pa, ha, ca, hva, dva, 1.0, 3.0),
            "rev1_late_6_to_11s": wm(aa, pa, ha, ca, hva, dva, 6.0, 11.0),
            "stop_13p5_to_16s": wm(aa, pa, ha, ca, hva, dva, 13.5, 16.0),
            "rev2_late_19_to_24s": wm(aa, pa, ha, ca, hva, dva, 19.0, 24.0),
            "nocue_3_to_24s": wm(ab, pb, hb, cb, hvb, dvb, 3.0, 24.0),
        }
        af, pf, hf, cf, hvf, dvf = jax.jit(
            lambda v: rollout_h31_worm(
                v, assets, wa_24, dt_s=dt_s * 0.5, n_steps=n_steps_24 * 2, brain_substeps=substeps,
                injected_schedule_pA=sa_24, enable_a_proprio=True, decouple_avb_gap=decouple_avb_gap,
                chemo_tonic_min=chemo_tonic_min, stride=stride * 2, return_diagnostics=True,
            )
        )(vals)
        dt_diff = float(np.max(np.abs(np.asarray(aa) - np.asarray(af))))
        fine_24s = {
            "rev1_late_6_to_11s": wm(af, pf, hf, cf, hvf, dvf, 6.0, 11.0),
            "stop_13p5_to_16s": wm(af, pf, hf, cf, hvf, dvf, 13.5, 16.0),
            "rev2_late_19_to_24s": wm(af, pf, hf, cf, hvf, dvf, 19.0, 24.0),
        }
        ctrls = {}
        ctrl_specs = [
            ("held_voltage", {"hold_voltage": True}),
            ("zero_all_proprio", {"zero_proprio": True}),
            ("zero_a_proprio", {"zero_a_proprio": True}),
            ("zero_b_proprio", {"zero_b_proprio": True}),
        ]
        if mode == "rev_sensory":
            ctrl_specs.insert(1, ("sensory_blocked", {"zero_chemical": True}))
        for name, kw in ctrl_specs:
            ax, px, hx, cx, hvx, dvx = jax.jit(
                lambda v, k=kw: rollout_h31_worm(
                    v, assets, wa_24, dt_s=dt_s, n_steps=n_steps_24, brain_substeps=substeps,
                    injected_schedule_pA=sa_24, enable_a_proprio=True, decouple_avb_gap=decouple_avb_gap,
                    chemo_tonic_min=chemo_tonic_min, stride=stride, return_diagnostics=True, **k,
                )
            )(vals)
            ctrls[name] = wm(ax, px, hx, cx, hvx, dvx, 6.0, 11.0)
        av, pv, hv, cv, hvv, dvv = _run(vals, n_steps_24, sv_24, wv_24)
        varied_24s = {
            "rest0_0p5_to_2s": wm(av, pv, hv, cv, hvv, dvv, 0.5, 2.0),
            "rev1_late_5_to_8p5s": wm(av, pv, hv, cv, hvv, dvv, 5.0, 8.5),
            "stop_11p5_to_14s": wm(av, pv, hv, cv, hvv, dvv, 11.5, 14.0),
            "rev2_late_17_to_24s": wm(av, pv, hv, cv, hvv, dvv, 17.0, 24.0),
        }
        r1, r2 = full_24s["rev1_late_6_to_11s"], full_24s["rev2_late_19_to_24s"]
        vr1, vr2 = varied_24s["rev1_late_5_to_8p5s"], varied_24s["rev2_late_17_to_24s"]
        checks = {
            "repro_ok": repro_diff < 1e-4,
            "quiet_rest0_lt0p02": full_24s["rest0_1_to_3s"]["max_rng"] < 0.02,
            "quiet_stop_lt0p02": full_24s["stop_13p5_to_16s"]["max_rng"] < 0.02,
            "quiet_nocue_lt0p02": full_24s["nocue_3_to_24s"]["max_rng"] < 0.02,
            "rev1_brms_ge0p25": r1["min_reg_brms"] >= 0.25,
            "rev1_wquad_neg": r1["adj_wquad"] <= -0.40,
            "rev1_speed_neg": r1["fwd_bl_s"] <= -0.15,
            "rev2_brms_ge0p25": r2["min_reg_brms"] >= 0.25,
            "rev2_speed_neg": r2["fwd_bl_s"] <= -0.15,
            "freq_band_ok": 0.45 <= r1["dom_freq"] <= 1.75 and r1["band_frac"] >= 0.45,
            "varied_timing_ok": (
                varied_24s["rest0_0p5_to_2s"]["max_rng"] < 0.02
                and varied_24s["stop_11p5_to_14s"]["max_rng"] < 0.02
                and vr1["fwd_bl_s"] <= -0.15
                and vr2["fwd_bl_s"] <= -0.15
            ),
            "a_proprio_mechanism_ok": (
                ctrls["zero_a_proprio"]["max_rng"] < 0.05
                and ctrls["zero_b_proprio"]["fwd_bl_s"] <= -0.10
            ),
        }
        if mode == "rev_sensory":
            checks["sensory_blocked_lt0p02"] = ctrls["sensory_blocked"]["max_rng"] < 0.02
        return {
            "file": path,
            "mode": mode,
            "decouple_avb_gap": decouple_avb_gap,
            "chemo_tonic_min": chemo_tonic_min,
            "init_from": d.get("init_from"),
            "core_fit": d["core_fit"],
            "generations_done": d["generations_done"],
            "restarts_done": d.get("restarts_done", 0),
            "elapsed_s": d["elapsed_s"],
            "stored_loss": round(float(cand["loss"]), 5),
            "reproduced_loss": round(float(repro_loss), 5),
            "repro_diff": round(repro_diff, 8),
            "rev_h12_gate": {"passed_all": all(checks.values()), "checks": checks},
            "full_24s_rev": full_24s,
            "half_step_convergence": {"dt_angle_max_diff_rad": round(dt_diff, 6), "fine_windows": fine_24s},
            "controls_6_to_11s": ctrls,
            "varied_timing_24s": varied_24s,
            "top_circuit_params": _top_params(cand["z"], vals_np, priors),
        }

    # 2. Full 30 s nominal bi-directional protocol + 24 s No-Cue
    n_steps_30 = int(round(30.0 / dt_s))
    n_steps_24 = int(round(24.0 / dt_s))
    sa_30, sb_24 = make_bidir_schedules(
        assets, avb_pA=avb_pA, pvc_pA=pvc_pA, ava_pA=ava_pA,
        n_chunks_a=n_steps_30 // stride, n_chunks_b=n_steps_24 // stride, sample_dt=sample_dt, protocol="val_30s",
    )
    sv_30, _ = make_bidir_schedules(
        assets, avb_pA=avb_pA, pvc_pA=pvc_pA, ava_pA=ava_pA,
        n_chunks_a=n_steps_30 // stride, n_chunks_b=n_steps_24 // stride, sample_dt=sample_dt, protocol="varied_30s",
    )

    aa, pa, ha, ca, hva, dva = _run(vals, n_steps_30, sa_30)
    ab, pb, hb, cb, hvb, dvb = _run(vals, n_steps_24, sb_24)
    full_30s = {
        "rest0_1_to_3s": wm(aa, pa, ha, ca, hva, dva, 1.0, 3.0),
        "fwd1_late_5_to_10s": wm(aa, pa, ha, ca, hva, dva, 5.0, 10.0),
        "stop1_11p5_to_13p5s": wm(aa, pa, ha, ca, hva, dva, 11.5, 13.5),
        "rev_late_15p5_to_20p5s": wm(aa, pa, ha, ca, hva, dva, 15.5, 20.5),
        "stop2_22_to_24s": wm(aa, pa, ha, ca, hva, dva, 22.0, 24.0),
        "fwd2_late_26_to_30s": wm(aa, pa, ha, ca, hva, dva, 26.0, 30.0),
        "nocue_3_to_24s": wm(ab, pb, hb, cb, hvb, dvb, 3.0, 24.0),
    }

    # 3. dt/2 + h/2 convergence on full 30 s
    af, pf, hf, cf, hvf, dvf = jax.jit(
        lambda v: rollout_h31_worm(
            v, assets, wn, dt_s=dt_s * 0.5, n_steps=n_steps_30 * 2, brain_substeps=substeps,
            injected_schedule_pA=sa_30, enable_a_proprio=True, decouple_avb_gap=decouple_avb_gap,
            stride=stride * 2, return_diagnostics=True,
        )
    )(vals)
    dt_diff = float(np.max(np.abs(np.asarray(aa) - np.asarray(af))))
    fine_30s = {
        "fwd1_late_5_to_10s": wm(af, pf, hf, cf, hvf, dvf, 5.0, 10.0),
        "stop1_11p5_to_13p5s": wm(af, pf, hf, cf, hvf, dvf, 11.5, 13.5),
        "rev_late_15p5_to_20p5s": wm(af, pf, hf, cf, hvf, dvf, 15.5, 20.5),
        "stop2_22_to_24s": wm(af, pf, hf, cf, hvf, dvf, 22.0, 24.0),
        "fwd2_late_26_to_30s": wm(af, pf, hf, cf, hvf, dvf, 26.0, 30.0),
    }

    # 4. Mechanistic dissociation controls (zero_b kills fwd, keeps rev; zero_a kills rev, keeps fwd!)
    ctrls = {}
    for name, kw in (
        ("held_voltage", {"hold_voltage": True}),
        ("zero_all_proprio", {"zero_proprio": True}),
        ("zero_b_proprio", {"zero_b_proprio": True}),
        ("zero_a_proprio", {"zero_a_proprio": True}),
    ):
        ax, px, hx, cx, hvx, dvx = jax.jit(
            lambda v, k=kw: rollout_h31_worm(
                v, assets, wn, dt_s=dt_s, n_steps=n_steps_30, brain_substeps=substeps,
                injected_schedule_pA=sa_30, enable_a_proprio=True, decouple_avb_gap=decouple_avb_gap,
                stride=stride, return_diagnostics=True, **k,
            )
        )(vals)
        ctrls[name] = {
            "fwd1_5_to_10s": wm(ax, px, hx, cx, hvx, dvx, 5.0, 10.0),
            "rev_15p5_to_20p5s": wm(ax, px, hx, cx, hvx, dvx, 15.5, 20.5),
        }

    # 5. Unseen varied timing
    av, pv, hv, cv, hvv, dvv = _run(vals, n_steps_30, sv_30)
    varied_30s = {
        "rest0_0p5_to_2s": wm(av, pv, hv, cv, hvv, dvv, 0.5, 2.0),
        "fwd1_late_4_to_8s": wm(av, pv, hv, cv, hvv, dvv, 4.0, 8.0),
        "stop1_9p5_to_11p5s": wm(av, pv, hv, cv, hvv, dvv, 9.5, 11.5),
        "rev_late_13p5_to_18s": wm(av, pv, hv, cv, hvv, dvv, 13.5, 18.0),
        "stop2_19p5_to_21p5s": wm(av, pv, hv, cv, hvv, dvv, 19.5, 21.5),
        "fwd2_late_24_to_30s": wm(av, pv, hv, cv, hvv, dvv, 24.0, 30.0),
    }

    f1 = full_30s["fwd1_late_5_to_10s"]
    rv = full_30s["rev_late_15p5_to_20p5s"]
    f2 = full_30s["fwd2_late_26_to_30s"]
    vf1, vrv, vf2 = varied_30s["fwd1_late_4_to_8s"], varied_30s["rev_late_13p5_to_18s"], varied_30s["fwd2_late_24_to_30s"]

    checks = {
        "repro_ok": repro_diff < 1e-4,
        "quiet_rest0_lt0p02": full_30s["rest0_1_to_3s"]["max_rng"] < 0.02,
        "quiet_stop1_lt0p02": full_30s["stop1_11p5_to_13p5s"]["max_rng"] < 0.02,
        "quiet_stop2_lt0p02": full_30s["stop2_22_to_24s"]["max_rng"] < 0.02,
        "quiet_nocue_lt0p02": full_30s["nocue_3_to_24s"]["max_rng"] < 0.02,
        "fwd1_brms_ge0p25": f1["min_reg_brms"] >= 0.25,
        "fwd1_wquad_pos": f1["adj_wquad"] >= 0.40,
        "fwd1_speed_pos": f1["fwd_bl_s"] >= 0.15,
        "rev_brms_ge0p25": rv["min_reg_brms"] >= 0.25,
        "rev_wquad_neg": rv["adj_wquad"] <= -0.40,
        "rev_speed_neg": rv["fwd_bl_s"] <= -0.15,
        "fwd2_restart_ok": f2["min_reg_brms"] >= 0.25 and f2["adj_wquad"] >= 0.40 and f2["fwd_bl_s"] >= 0.15,
        "varied_timing_ok": (
            varied_30s["rest0_0p5_to_2s"]["max_rng"] < 0.02
            and varied_30s["stop1_9p5_to_11p5s"]["max_rng"] < 0.02
            and varied_30s["stop2_19p5_to_21p5s"]["max_rng"] < 0.02
            and vf1["fwd_bl_s"] >= 0.15
            and vrv["fwd_bl_s"] <= -0.15
            and vf2["fwd_bl_s"] >= 0.15
        ),
        "proprio_dissociation_ok": (
            ctrls["zero_b_proprio"]["fwd1_5_to_10s"]["max_rng"] < 0.05
            and ctrls["zero_b_proprio"]["rev_15p5_to_20p5s"]["fwd_bl_s"] <= -0.10
            and ctrls["zero_a_proprio"]["rev_15p5_to_20p5s"]["max_rng"] < 0.05
            and ctrls["zero_a_proprio"]["fwd1_5_to_10s"]["fwd_bl_s"] >= 0.10
        ),
    }

    return {
        "file": path,
        "decouple_avb_gap": decouple_avb_gap,
        "init_from": d.get("init_from"),
        "core_fit": d["core_fit"],
        "generations_done": d["generations_done"],
        "restarts_done": d.get("restarts_done", 0),
        "elapsed_s": d["elapsed_s"],
        "stored_loss": round(float(cand["loss"]), 5),
        "reproduced_loss": round(float(repro_loss), 5),
        "repro_diff": round(repro_diff, 8),
        "bidir_h12_gate": {"passed_all": all(checks.values()), "checks": checks},
        "full_30s_bidir": full_30s,
        "half_step_convergence": {"dt_angle_max_diff_rad": round(dt_diff, 6), "fine_windows": fine_30s},
        "dissociation_controls": ctrls,
        "varied_timing_30s": varied_30s,
        "top_circuit_params": _top_params(cand["z"], vals_np, priors),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("files", nargs="+")
    ap.add_argument("--index", type=int, default=0)
    a = ap.parse_args()
    out = [validate_bidir_agar(f, a.index) for f in a.files]
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
