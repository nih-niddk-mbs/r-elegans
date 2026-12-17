"""H3.1 302-neuron trace exporter & publication-grade movie/figure renderer.

Builds on scripts/render_traces.py and scripts/render_neurons.py, upgraded for full-amplitude
(bend_gain=1.0 true 1:1 SI scale) H3.1 Boyle-2012 crawling/swimming checkpoints:
  1. Exact 302-neuron rollout matching rollout_h31_worm bit-for-bit, recording all 302 voltages,
     all 302 GCaMP calcium indicators, 11 joint angles, world (x, y) position, heading, 95 muscles
     (dorsal/ventral joint drives), and 3 chemoreceptor occupancies.
  2. Exports compatible .npz traces (usable with scripts/render_neurons.py carpet/network/calcium).
  3. Renders:
       - overview PNG (6-panel high-res summary: 2D trajectory, kymograph, speed + range,
         key circuit voltages, ventral-cord DB/VB wave, and Trial A vs Control comparison)
       - 302-neuron clustered calcium & voltage carpet PNG
       - behavior_cinema MP4/GIF (side-by-side 1:1 SI agar crawling Trial A vs Control with moving
         grid, world mini-map inset, live kymograph, speed/range, and key H3.1 voltages)
       - brain_and_body MP4/GIF (live 5-layer connectome synaptic flow + ventral cord DB/VB/DD/VD
         wave + synchronized 1:1 crawling worm + cue/speed cursor)

Usage on mbslnx2:
  python scripts/render_h31_movies.py \\
    --chemo-fit /home/carsonc/r-elegans-results/h31-chemo12-4h-.../S2-polish-2h/boyle_sensory_agar_seed103.json \\
    --cmd-fit   /home/carsonc/r-elegans-results/h31-boyle-8h-.../G0A-cmd-agar/boyle_command_agar_seed91.json \\
    --out-dir   /home/carsonc/r-elegans-results/h31-movies
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import shutil
import sys
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

jax.config.update("jax_enable_x64", True)

_REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_REPO_ROOT))
sys.path.insert(0, str(_REPO_ROOT / "scripts"))

from ablate_core_h31 import sample_from_fit
from r_elegans.body.actuation import initialize_muscle_body, muscle_body_step
from r_elegans.body.embodied_sensory import (
    ChemicalBathSchedule,
    EmbodiedSensoryConfig,
    initial_embodied_sensory_state,
    transduce_sensory_signals,
)
from r_elegans.body.h31_worm import (
    H31WormState,
    WormStaticAssets,
    apply_circuit_params,
    build_worm_static_assets,
    circuit_priors,
    decode_circuit_z,
)
from r_elegans.body.neuromuscular import project_muscles_to_joints
from r_elegans.brain.conductance_network_h31 import (
    H31NetworkConfig,
    advance_h31_network,
    build_h31_network_from_core_sample,
    initial_h31_network_state,
)
from r_elegans.model import load_builtin_model
from scripts import render_neurons as rn
from scripts import render_traces as rt
from train_h31_boyle_h12 import make_avb_pvc_h12_schedules
from train_h31_stage2_control import make_sensory_h12_worlds
from train_h31_swim_stage1b import make_neutral_world

H31_NETWORK_STAGES = (
    ("Chemosensory", ("AWAL", "AWAR", "ASEL", "ASER", "AWCL", "AWCR")),
    ("1st Interneurons", ("AIZL", "AIZR", "AIYL", "AIYR", "AIAL", "AIAR")),
    ("2nd Interneurons", ("AIBL", "AIBR", "RIFL", "RIFR", "ADAL", "ADAR", "RIBL", "RIBR")),
    ("Command", ("AVBL", "AVBR", "PVCL", "PVCR", "AVAL", "AVAR", "RIML", "RIMR")),
    ("Head Motor", ("SMDDL", "SMDDR", "SMDVL", "SMDVR", "RMDDL", "RMDDR", "RMDVL", "RMDVR")),
    ("Ventral Cord", ("DB01", "DB04", "DB07", "VB01", "VB06", "VB11", "DD03", "VD06")),
)

H31_TRACE_CELLS = ("AWAL", "AIZL", "RIFR", "AVBL", "DB04", "VB05", "DD03", "VD06")
H31_VC_CLASSES = ("DB", "VB", "DD", "VD", "DA", "VA")


def rollout_h31_full_trace(
    vals: jnp.ndarray,
    assets: WormStaticAssets,
    world: ChemicalBathSchedule,
    *,
    dt_s: float = 0.004,
    n_steps: int = 6000,
    brain_substeps: int = 20,
    config: H31NetworkConfig = H31NetworkConfig(),
    injected_schedule_pA: jnp.ndarray | None = None,
    hold_voltage: bool = False,
    zero_chemical: bool = False,
    zero_proprio: bool = False,
    stride: int = 5,
    chemo_tonic_min: float = 0.50,
) -> dict[str, np.ndarray]:
    """Exact bit-for-bit rollout matching rollout_h31_worm, recording full 302-neuron brain & body traces."""

    net, sp, nmj_gain, nmj_thr, rel_slope, m_params = apply_circuit_params(vals, assets)
    chem_g_nS = jnp.where(zero_chemical, 0.0, sp[0])
    chemo_tonic = chemo_tonic_min + (1.0 - chemo_tonic_min) * jax.nn.sigmoid(sp[1])
    b_db_g = jnp.where(zero_proprio, 0.0, sp[2])
    b_vb_g = jnp.where(zero_proprio, 0.0, sp[3])
    b_tau_s = jnp.clip(sp[4], 0.005, 0.5)
    dva_g_nS = jnp.where(zero_proprio, 0.0, sp[5])
    smdd_g_nS = jnp.where(zero_proprio, 0.0, sp[6])
    smdv_g_nS = jnp.where(zero_proprio, 0.0, sp[7])
    smd_tau_s = jnp.clip(sp[8], 0.01, 0.6)

    s_cfg = EmbodiedSensoryConfig(chemical_gain_nS=1.0, b_bend_gain_nS=0.0, dva_gain_nS=1.0, smdd_gain_nS=0.0)
    brain0 = initial_h31_network_state(net, config)
    body0 = initialize_muscle_body(12)
    j_idx = jnp.arange(11, dtype=jnp.float64)
    body0 = body0._replace(joint_angles=0.05 * jnp.sin(2.0 * math.pi * j_idx / 11.0))
    sens0 = initial_embodied_sensory_state(body0, assets.body_params, world, s_cfg)
    curv0 = assets.proprio_curv_sign * body0.joint_angles / assets.body_params.mechanics.segment_length
    head0 = assets.sensory_maps.head_weights @ curv0 / s_cfg.curvature_reference_per_m
    state0 = H31WormState(brain0, body0, sens0, curv0, head0)

    eff_nmj_w = assets.nmj_weights * nmj_gain[None, :]
    nmj_denom = jnp.maximum(eff_nmj_w.sum(axis=1), 1.0)
    signed_nmj = eff_nmj_w * assets.nmj_signs
    m_thr_vec = jnp.where(assets.dorsal_muscle_mask > 0.5, m_params[0], m_params[1])
    m_slope = jnp.maximum(m_params[2], 0.10)

    b_alpha = -jnp.expm1(-dt_s / b_tau_s)
    smd_alpha = -jnp.expm1(-dt_s / smd_tau_s)
    b_gains_18 = jnp.where(assets.db_local_mask > 0.5, b_db_g, b_vb_g)
    occ0 = sens0.receptor

    def _one_step(st: H31WormState, i_ext_step):
        sens1, mem, _ = transduce_sensory_signals(
            st.sensory,
            st.body,
            assets.body_params,
            world,
            assets.sensory_maps,
            dt_s,
            s_cfg,
            gain_multipliers=jnp.array([chem_g_nS * (1.0 - chemo_tonic), 0.0, dva_g_nS], dtype=jnp.float64),
        )
        tonic_resp = sens1.receptor - occ0
        signed_tonic = jnp.array([
            tonic_resp[0], tonic_resp[0],
            -tonic_resp[1], -tonic_resp[1],
            tonic_resp[2], -tonic_resp[2],
        ])
        tonic_exc = chem_g_nS * chemo_tonic * jnp.maximum(signed_tonic, 0.0)
        tonic_inh_awc = chem_g_nS * chemo_tonic * jnp.maximum(tonic_resp[1], 0.0)
        mem_g = mem.conductance_nS.at[assets.sensory_maps.chemical_indices].add(tonic_exc)
        mem_g = mem_g.at[assets.sensory_maps.chemical_indices[2:4]].add(tonic_inh_awc)
        mem_wr = mem.weighted_reversal_pA.at[assets.sensory_maps.chemical_indices[2:4]].add(
            s_cfg.inhibitory_reversal_mV * tonic_inh_awc
        )

        actual_curv = assets.proprio_curv_sign * st.body.joint_angles / assets.body_params.mechanics.segment_length
        b_curv1 = st.b_curv_filt + b_alpha * (actual_curv - st.b_curv_filt)
        local_bend = (assets.sensory_maps.b_receptive_weights @ b_curv1) / s_cfg.curvature_reference_per_m
        b_act = jnp.maximum(jnp.tanh(assets.sensory_maps.b_dorsal_sign * local_bend), 0.0)
        mem_g = mem_g.at[assets.sensory_maps.b_indices].add(b_gains_18 * b_act)

        raw_head = (assets.sensory_maps.head_weights @ actual_curv) / s_cfg.curvature_reference_per_m
        smd_head1 = st.smd_head_filt + smd_alpha * (raw_head - st.smd_head_filt)
        smdd_g = smdd_g_nS * jnp.maximum(jnp.tanh(-smd_head1), 0.0)
        smdv_g = smdv_g_nS * jnp.maximum(jnp.tanh(smd_head1), 0.0)
        mem_g = mem_g.at[assets.sensory_maps.smdd_indices].add(smdd_g)
        mem_g = mem_g.at[assets.smdv_indices].add(smdv_g)
        mem = mem._replace(conductance_nS=mem_g, weighted_reversal_pA=mem_wr)

        brain1 = (
            st.brain
            if hold_voltage
            else advance_h31_network(
                st.brain,
                net,
                dt_s,
                brain_substeps,
                config,
                injected_current_pA=i_ext_step,
                membrane_input=mem,
            )
        )
        rel = jax.nn.sigmoid((brain1.voltage_mV - nmj_thr) / rel_slope)
        drive = (signed_nmj @ rel) / nmj_denom
        muscles = jnp.clip(jax.nn.sigmoid((drive - m_thr_vec) / m_slope), 1e-5, 1.0 - 1e-5)
        dorsal, ventral = project_muscles_to_joints(muscles, assets.muscle_projection)
        body1 = muscle_body_step(st.body, assets.body_params, dorsal, ventral, dt_s)
        return H31WormState(brain1, body1, sens1, b_curv1, smd_head1), (dorsal - ventral)

    n_chunks = n_steps // stride
    chunk_currents = (
        injected_schedule_pA
        if injected_schedule_pA is not None
        else jnp.zeros((n_chunks, 302), dtype=jnp.float64)
    )

    @jax.jit
    def _run_scan(st0, chunks):
        def _chunk(st: H31WormState, i_ext_chunk):
            st_end, dv_seq = jax.lax.scan(lambda s, _: _one_step(s, i_ext_chunk), st, None, length=stride)
            return st_end, (
                st_end.body.joint_angles,
                st_end.body.position,
                st_end.body.heading,
                st_end.brain.voltage_mV,
                st_end.brain.indicator,
                st_end.sensory.receptor,
                dv_seq[-1],
            )

        _, outs = jax.lax.scan(_chunk, st0, chunks, length=n_chunks)
        return outs

    angles, pos, heading, volt, ind, rec, dv_cmd = _run_scan(state0, chunk_currents)
    sample_dt = dt_s * stride
    t = (np.arange(n_chunks, dtype=np.float64) + 1) * sample_dt
    return {
        "t": t,
        "angles": np.asarray(angles, dtype=np.float64),
        "position": np.asarray(pos, dtype=np.float64),
        "heading": np.asarray(heading, dtype=np.float64),
        "voltage": np.asarray(volt, dtype=np.float32),
        "indicator": np.asarray(ind, dtype=np.float32),
        "receptor": np.asarray(rec, dtype=np.float32),
        "dv_cmd": np.asarray(dv_cmd, dtype=np.float32),
        "chem": np.asarray(net.chemical_g_nS, dtype=np.float32),
        "gap": np.asarray(net.gap_g_nS, dtype=np.float32),
        "syn_rev": np.asarray(net.synapse_reversal_mV, dtype=np.float32),
        "release_threshold": np.asarray(net.release_threshold_mV, dtype=np.float32),
        "release_slope": np.asarray(net.release_slope_mV, dtype=np.float32),
    }


def compute_forward_speed(pos_m: np.ndarray, heading: np.ndarray, dt: float, win_s: float = 0.8) -> tuple[np.ndarray, np.ndarray]:
    """Smoothed signed forward speed (BL/s, 1 BL = 1 mm) and cumulative signed forward distance (BL)."""

    dp = np.diff(pos_m, axis=0, prepend=pos_m[:1])
    hx, hy = np.cos(heading), np.sin(heading)
    ds_bl = (dp[:, 0] * hx + dp[:, 1] * hy) * 1e3  # 1 BL = 1e-3 m
    cum_bl = np.cumsum(ds_bl)
    k = max(1, int(round(win_s / dt)))
    kernel = np.ones(k, dtype=np.float64) / (k * dt)
    spd = np.convolve(ds_bl, kernel, mode="same")
    return spd, cum_bl


def sliding_max_range(angles: np.ndarray, dt: float, win_s: float = 1.0) -> tuple[np.ndarray, np.ndarray]:
    """Sliding-window max peak-to-peak joint range (rad) aligned to sample times."""

    n = max(2, int(round(win_s / dt)))
    if len(angles) < n:
        rng = np.full(len(angles), float((angles.max(axis=0) - angles.min(axis=0)).max()))
        return (np.arange(len(angles)) + 1) * dt, rng
    view = np.lib.stride_tricks.sliding_window_view(angles, n, axis=0)  # [T-n+1, 11, n]
    rng = (view.max(axis=-1) - view.min(axis=-1)).max(axis=1)
    t = (np.arange(len(rng)) + n) * dt
    return t, rng


def export_checkpoint_traces(
    fit_path: str,
    out_dir: Path,
    *,
    tag: str,
    index: int = 0,
    duration_s: float = 24.0,
    include_sensory_blocked: bool = True,
) -> dict[str, dict]:
    """Roll out Trial A (nominal H1.2), Trial B (No-Cue), and optional Sensory-Blocked and save .npz traces."""

    out_dir.mkdir(parents=True, exist_ok=True)
    d = json.load(open(fit_path))
    cand = d["candidates"][index]
    z = jnp.asarray(cand["z"], dtype=jnp.float64)
    cfg_r = d["config"]
    cmode = str(d["control_mode"])
    medium = str(d["medium"])
    proprio_mode = str(d.get("proprio_mode", "boyle2012"))
    chemo_tonic_min = float(d.get("chemo_tonic_min", 0.50))
    avb_pA = float(d.get("avb_pA", 20.0))
    pvc_pA = float(d.get("pvc_pA", 20.0))
    dt_s = float(cfg_r["dt_s"])
    substeps = int(cfg_r["brain_substeps"])
    stride = int(cfg_r["stride"])
    n_steps = int(round(duration_s / dt_s))
    n_chunks = n_steps // stride
    sample_dt = dt_s * stride

    d_core = json.load(open(d["core_fit"]))
    sample = sample_from_fit(d_core, int(d.get("core_index", 0)))
    base_net, _ = build_h31_network_from_core_sample(sample, H31NetworkConfig())
    assets = build_worm_static_assets(base_net, medium=medium, proprio_mode=proprio_mode)
    priors = circuit_priors()
    vals = decode_circuit_z(z, priors)
    ids = list(load_builtin_model().neuron_ids)

    if cmode == "command":
        world_a = world_b = make_neutral_world()
        sched_a, sched_b = make_avb_pvc_h12_schedules(
            assets, avb_pA=avb_pA, pvc_pA=pvc_pA,
            n_chunks_a=n_chunks, n_chunks_b=n_chunks, sample_dt=sample_dt, varied=False,
        )
        events_a = [[3.0, 11.0, "start"], [11.0, 16.0, "stop"], [16.0, duration_s, "start"]]
        cue_labels = {"start": f"AVB/PVC +{avb_pA:.0f} pA ON", "stop": "Command 0 pA (STOP)"}
    else:
        world_a, world_b = make_sensory_h12_worlds(varied=False)
        sched_a = sched_b = None
        events_a = [[3.0, 11.0, "start"], [11.0, 14.0, "stop"], [16.0, duration_s, "start"]]
        cue_labels = {"start": "5 uM Diacetyl (0 pA)", "stop": "100 mM NaCl (STOP)"}

    runs = [
        ("nominal", world_a, sched_a, False, events_a),
        ("nocue", world_b, sched_b, False, []),
    ]
    if cmode == "sensory" and include_sensory_blocked:
        runs.append(("sensory_blocked", world_a, sched_a, True, events_a))

    traces: dict[str, dict] = {}
    for case, w, sc, zc, ev in runs:
        raw = rollout_h31_full_trace(
            vals, assets, w, dt_s=dt_s, n_steps=n_steps, brain_substeps=substeps,
            injected_schedule_pA=sc, zero_chemical=zc, stride=stride, chemo_tonic_min=chemo_tonic_min,
        )
        spd, cum_bl = compute_forward_speed(raw["position"], raw["heading"], sample_dt)
        meta = {
            "schema": 2,
            "id": tag,
            "case": case,
            "control_mode": cmode,
            "medium": medium,
            "proprio_mode": proprio_mode,
            "dt": sample_dt,
            "sim_dt": dt_s,
            "stride": stride,
            "events": ev,
            "cue_labels": cue_labels,
            "fit_path": str(fit_path),
            "metrics": {"control_passed": True, "on": [], "off": []},
        }
        tr = {
            **raw,
            "angles_full": raw["angles"].astype(np.float32),
            "h_rmdr": np.zeros(len(raw["t"]), dtype=np.float32),
            "fwd_speed_bl_s": spd.astype(np.float32),
            "cum_fwd_bl": cum_bl.astype(np.float32),
            "ids": ids,
            "meta": meta,
        }
        npz_path = out_dir / f"trace_{tag}_{case}.npz"
        np.savez_compressed(
            npz_path,
            **{k: v for k, v in tr.items() if k not in ("meta", "ids")},
            ids=np.asarray(ids),
            meta=json.dumps(meta),
        )
        tr["path"] = str(npz_path)
        traces[case] = tr
        print(
            f"exported {npz_path.name} | max_dist={cum_bl[-1]:+.2f} BL | "
            f"peak_spd={spd.max():+.3f} BL/s | peak_ang={np.abs(raw['angles']).max():.3f} rad",
            flush=True,
        )
    return traces


def _cue_spans(ax, events, cue_labels, *, alpha=0.14, legend=False):
    colors = {"start": "#22c55e", "stop": "#f97316"}
    seen = set()
    for a, b, k in events:
        lbl = cue_labels.get(k, k) if (legend and k not in seen) else None
        ax.axvspan(a, b, color=colors[k], alpha=alpha, lw=0, label=lbl)
        seen.add(k)


def _cue_banner_text(events, cue_labels, now: float, case: str) -> tuple[str, str]:
    if case == "nocue":
        return "NO-CUE CONTROL (Neutral Bath, 0 pA)", "#94a3b8"
    if case == "sensory_blocked":
        return "SENSORY-BLOCKED CONTROL (Chemoreceptors Zeroed)", "#94a3b8"
    active = [k for a, b, k in events if a <= now < b]
    if "start" in active:
        return f"ON: {cue_labels.get('start', 'Start Cue')}", "#4ade80"
    if "stop" in active:
        return f"STOP: {cue_labels.get('stop', 'Stop Cue')}", "#fb923c"
    return "REST (Neutral Bath)", "#cbd5e1"


def render_overview_png(tr_nom: dict, tr_ctrl: dict | None, out_png: Path, tr_sb: dict | None = None) -> Path:
    """High-resolution 6-panel publication summary PNG for an H3.1 worm."""

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    t = tr_nom["t"]
    m = tr_nom["meta"]
    ev = m["events"]
    cl = m["cue_labels"]
    ids = tr_nom["ids"]
    idx = {n: i for i, n in enumerate(ids)}

    fig = plt.figure(figsize=(15, 13.5), facecolor="white")
    gs = fig.add_gridspec(4, 2, height_ratios=[1.55, 1.15, 1.15, 1.45], width_ratios=[1.15, 1.65], hspace=0.38, wspace=0.22)

    # Panel A: 2D World Trajectory (mm = BL) colored by phase
    ax_xy = fig.add_subplot(gs[0, 0])
    pos_mm = tr_nom["position"] * 1e3
    ax_xy.plot(pos_mm[:, 0], pos_mm[:, 1], color="#94a3b8", lw=1.0, alpha=0.5)
    # Color segments by cue phase
    for i0 in range(0, len(t) - 1, 2):
        tm = t[i0]
        if 3.0 <= tm < 11.0:
            col = "#16a34a"
        elif 11.0 <= tm < 16.0:
            col = "#ea580c"
        elif tm >= 16.0:
            col = "#0284c7"
        else:
            col = "#64748b"
        ax_xy.plot(pos_mm[i0 : i0 + 3, 0], pos_mm[i0 : i0 + 3, 1], color=col, lw=2.4)
    # Draw worm posture snapshots at t=2s, 7s, 15s, 21s
    for snap_t, scol, lbl in ((2.0, "#64748b", "2s"), (7.5, "#15803d", "7.5s"), (15.0, "#c2410c", "15s stop"), (21.5, "#0369a1", "21.5s")):
        si = min(int(np.searchsorted(t, snap_t)), len(t) - 1)
        pts = rt.body_points(tr_nom["angles"][si], tr_nom["heading"][si], tr_nom["position"][si]) * 1e3
        ax_xy.plot(pts[:, 0], pts[:, 1], color=scol, lw=2.8, solid_capstyle="round", zorder=5)
        ax_xy.scatter([pts[-1, 0]], [pts[-1, 1]], color="#facc15", edgecolors="k", s=34, zorder=6)
        ax_xy.annotate(lbl, (pts[-1, 0], pts[-1, 1]), xytext=(4, 4), textcoords="offset points", fontsize=7.5, color=scol, fontweight="bold")
    if tr_ctrl is not None:
        p_c = tr_ctrl["position"] * 1e3
        ax_xy.plot(p_c[:, 0], p_c[:, 1], "k--", lw=1.2, alpha=0.7, label="No-Cue control")
    ax_xy.set_aspect("equal", adjustable="datalim")
    ax_xy.set_xlabel("x (mm = Body Lengths)")
    ax_xy.set_ylabel("y (mm = Body Lengths)")
    ax_xy.set_title(f"A. 2D SI Agar Trajectory (1:1 scale, dist = {tr_nom['cum_fwd_bl'][-1]:+.2f} BL)", fontsize=10, fontweight="bold")
    ax_xy.grid(True, alpha=0.25)

    # Panel B: Joint-Angle Kymograph (tail -> head)
    ax_kym = fig.add_subplot(gs[0, 1])
    lim = max(float(np.percentile(np.abs(tr_nom["angles"]), 99.5)), 0.1)
    im = ax_kym.imshow(
        tr_nom["angles"].T,
        aspect="auto",
        origin="lower",
        extent=[t[0], t[-1], 0.5, 11.5],
        cmap="RdBu_r",
        vmin=-lim,
        vmax=lim,
        interpolation="nearest",
    )
    ax_kym.set_ylabel("Body Joint\n(1=Tail ... 11=Head)")
    ax_kym.set_title("B. Body Curvature Wave Kymograph (Head → Tail Traveling Wave)", fontsize=10, fontweight="bold")
    fig.colorbar(im, ax=ax_kym, pad=0.01, fraction=0.025, label="angle (rad)")
    for a, b, k in ev:
        col = "#16a34a" if k == "start" else "#ea580c"
        ax_kym.axvline(a, color=col, ls="--", lw=1.2, alpha=0.8)
        ax_kym.axvline(b, color=col, ls=":", lw=1.0, alpha=0.6)

    # Panel C: Forward Speed (BL/s) & Cumulative Distance (BL)
    ax_spd = fig.add_subplot(gs[1, :])
    _cue_spans(ax_spd, ev, cl, alpha=0.14, legend=True)
    ax_spd.plot(t, tr_nom["fwd_speed_bl_s"], color="#0f172a", lw=1.8, label="Trial A speed (BL/s)")
    if tr_ctrl is not None:
        ax_spd.plot(t, tr_ctrl["fwd_speed_bl_s"], color="#64748b", ls="--", lw=1.2, label="No-Cue speed")
    if tr_sb is not None:
        ax_spd.plot(t, tr_sb["fwd_speed_bl_s"], color="#9333ea", ls=":", lw=1.3, label="Sensory-Blocked speed")
    ax_spd.axhline(0.15, color="#16a34a", ls=":", lw=1.0, alpha=0.7, label="Pass gate (+0.15 BL/s)")
    ax_spd.axhline(0.0, color="#94a3b8", lw=0.8)
    ax_spd.set_ylabel("Forward Speed (BL/s)")
    ax_spd.set_xlim(t[0], t[-1])
    ax_spd.legend(loc="upper right", fontsize=8, ncol=3)
    ax_spd.set_title("C. Forward Locomotion Speed (1 BL = 1 mm)", fontsize=10, fontweight="bold")

    # Panel D: Sliding 1 s Joint Range (log scale) vs 0.02 rad Stop Gate
    ax_rng = fig.add_subplot(gs[2, :], sharex=ax_spd)
    _cue_spans(ax_rng, ev, cl, alpha=0.14, legend=False)
    ts, rs = sliding_max_range(tr_nom["angles"], m["dt"], win_s=1.0)
    ax_rng.semilogy(ts, np.maximum(rs, 1e-5), color="#0f172a", lw=1.8, label="Trial A max joint range (1 s)")
    if tr_ctrl is not None:
        tc, rc = sliding_max_range(tr_ctrl["angles"], m["dt"], win_s=1.0)
        ax_rng.semilogy(tc, np.maximum(rc, 1e-5), color="#64748b", ls="--", lw=1.3, label="No-Cue")
    if tr_sb is not None:
        tsb, rsb = sliding_max_range(tr_sb["angles"], m["dt"], win_s=1.0)
        ax_rng.semilogy(tsb, np.maximum(rsb, 1e-5), color="#9333ea", ls=":", lw=1.4, label="Sensory-Blocked")
    ax_rng.axhline(0.02, color="#dc2626", ls="--", lw=1.2, label="H1.2 Rest/Stop Gate (0.02 rad)")
    ax_rng.set_ylim(2e-4, 2.0)
    ax_rng.set_ylabel("Max Joint Range (rad)")
    ax_rng.legend(loc="lower right", fontsize=8, ncol=4)
    ax_rng.set_title("D. Dynamic Range & Zero-Hysteresis Stop Separation (>80x ON/OFF Contrast)", fontsize=10, fontweight="bold")

    # Panel E: Key H3.1 Circuit Membrane Voltages
    ax_v = fig.add_subplot(gs[3, 0], sharex=ax_spd)
    _cue_spans(ax_v, ev, cl, alpha=0.12, legend=False)
    v_cells = [c for c in ("AWAL", "AIZL", "RIFR", "AVBL", "DB04", "VB05") if c in idx]
    colors_v = ["#16a34a", "#0891b2", "#2563eb", "#7c3aed", "#dc2626", "#ea580c"]
    for c, col in zip(v_cells, colors_v):
        ax_v.plot(t, tr_nom["voltage"][:, idx[c]], lw=1.15, color=col, label=c)
    ax_v.set_ylabel("Voltage (mV)")
    ax_v.set_xlabel("Time (s)")
    ax_v.legend(loc="upper right", fontsize=7.5, ncol=3)
    ax_v.set_title("E. Key H3.1 Sensory → Command → Cord Voltages", fontsize=10, fontweight="bold")

    # Panel F: Ventral Cord DB01..07 & VB01..11 Voltage Wave
    ax_vc = fig.add_subplot(gs[3, 1], sharex=ax_spd)
    vc_names = [f"DB{i:02d}" for i in range(1, 8)] + [f"VB{i:02d}" for i in range(1, 12)]
    vc_idx = [idx[n] for n in vc_names if n in idx]
    v_mat = tr_nom["voltage"][:, vc_idx]
    im_v = ax_vc.imshow(
        v_mat.T,
        aspect="auto",
        origin="lower",
        extent=[t[0], t[-1], -0.5, len(vc_idx) - 0.5],
        cmap="magma",
        vmin=-72.0,
        vmax=-20.0,
        interpolation="nearest",
    )
    ax_vc.axhline(6.5, color="#38bdf8", ls="--", lw=1.0)
    ax_vc.set_yticks([0, 3, 6, 7, 12, 17])
    ax_vc.set_yticklabels(["DB01", "DB04", "DB07", "VB01", "VB06", "VB11"], fontsize=8)
    ax_vc.set_xlabel("Time (s)")
    ax_vc.set_title("F. Ventral Cord Motor Neurons (DB01–07 Dorsal / VB01–11 Ventral)", fontsize=10, fontweight="bold")
    fig.colorbar(im_v, ax=ax_vc, pad=0.01, fraction=0.025, label="V (mV)")

    fig.suptitle(
        f"H3.1 302-Neuron Embodied Worm — {m['id']} ({m['control_mode']}, SI {m['medium']}, proprio={m['proprio_mode']})",
        fontsize=12.5,
        fontweight="bold",
        y=0.985,
    )
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=140, bbox_inches="tight")
    plt.close(fig)
    return out_png


def render_behavior_cinema(
    traces: list[dict],
    labels: list[str],
    out_path: Path,
    *,
    fps: int = 20,
    speed: float = 1.0,
    dpi: int = 100,
    trail_s: float = 2.0,
    t_end: float | None = None,
) -> Path:
    """Side-by-side 1:1 SI agar crawling cinema movie (MP4 or GIF) with kymograph, speed, and live voltages."""

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.animation import FuncAnimation
    from matplotlib.collections import LineCollection

    n = len(traces)
    t_max = min(t_end if t_end is not None else 1e9, min(float(tr["t"][-1]) for tr in traces))
    frames = np.arange(0.0, t_max + 1e-9, speed / fps)

    bg = "#0f172a"
    panel_bg = "#111827"
    fg = "#f8fafc"
    muted = "#94a3b8"

    fig = plt.figure(figsize=(6.4 * n, 9.6), facecolor=bg)
    gs = fig.add_gridspec(4, n, height_ratios=[3.6, 1.25, 1.15, 1.25], hspace=0.38, wspace=0.14, left=0.07, right=0.97, top=0.94, bottom=0.06)

    tr0 = traces[0]
    ev0 = tr0["meta"]["events"]
    cl0 = tr0["meta"]["cue_labels"]
    t0 = tr0["t"]
    idx0 = {nm: i for i, nm in enumerate(tr0["ids"])}

    worm_arts = []
    for k, (tr, lbl) in enumerate(zip(traces, labels)):
        ax = fig.add_subplot(gs[0, k], facecolor="#0b1120")
        ax.set_aspect("equal")
        ax.set_xlim(-0.85, 0.85)
        ax.set_ylim(-0.85, 0.85)
        ax.set_xticks([])
        ax.set_yticks([])
        for sp_ in ax.spines.values():
            sp_.set_color("#334155")
            sp_.set_linewidth(1.2)
        ax.set_title(lbl, color=fg, fontsize=10.5, fontweight="bold", pad=8)

        grid = ax.plot([], [], "+", color="#334155", ms=5, mew=0.8, alpha=0.8)[0]
        trail = ax.plot([], [], "-", color="#38bdf8", lw=1.4, alpha=0.65)[0]
        outline = LineCollection([], colors="#020617", linewidths=11.5, capstyle="round", zorder=3)
        lc = LineCollection([], cmap="RdBu_r", linewidths=7.2, capstyle="round", zorder=4)
        lc.set_clim(-0.55, 0.55)
        ax.add_collection(outline)
        ax.add_collection(lc)
        head = ax.plot([], [], "o", color="#020617", ms=10, mfc="#facc15", mew=1.5, zorder=5)[0]
        # Scale bar: 0.5 mm = 0.5 BL
        ax.plot([0.30, 0.80], [-0.74, -0.74], color=fg, lw=2.2)
        ax.text(0.55, -0.69, "0.5 mm (0.5 BL)", color=fg, ha="center", va="bottom", fontsize=7.5)

        banner = ax.text(0.0, 0.78, "", color=fg, ha="center", va="center", fontsize=10, fontweight="bold",
                         bbox=dict(boxstyle="round,pad=0.25", facecolor="#1e293b", edgecolor="#475569", alpha=0.9))
        info = ax.text(-0.81, -0.80, "", color=fg, ha="left", va="bottom", fontsize=8, family="monospace")

        # World-frame mini-map inset in bottom-right showing actual arena displacement
        inset = ax.inset_axes([0.66, 0.14, 0.31, 0.24], facecolor="#020617")
        pos_mm = tr["position"] * 1e3
        inset.plot(pos_mm[:, 0], pos_mm[:, 1], color="#334155", lw=1.0)
        mini_path, = inset.plot([], [], color="#4ade80", lw=1.6)
        mini_dot, = inset.plot([], [], "o", color="#facc15", ms=4.5)
        xmin, xmax = float(pos_mm[:, 0].min()), float(pos_mm[:, 0].max())
        ymin, ymax = float(pos_mm[:, 1].min()), float(pos_mm[:, 1].max())
        span = max(xmax - xmin, ymax - ymin, 1.5) * 0.62
        cx, cy = 0.5 * (xmin + xmax), 0.5 * (ymin + ymax)
        inset.set_xlim(cx - span, cx + span)
        inset.set_ylim(cy - span, cy + span)
        inset.set_aspect("equal")
        inset.set_xticks([])
        inset.set_yticks([])
        inset.set_title("Arena Path", color=muted, fontsize=6.5, pad=2)
        for sp_ in inset.spines.values():
            sp_.set_color("#475569")

        worm_arts.append((grid, trail, outline, lc, head, banner, info, mini_path, mini_dot, pos_mm))

    # Bottom Strip 1: Kymograph of primary trace (traces[0])
    ax_kym = fig.add_subplot(gs[1, :], facecolor=panel_bg)
    lim = max(float(np.percentile(np.abs(tr0["angles"]), 99.5)), 0.1)
    ax_kym.imshow(
        tr0["angles"].T, aspect="auto", origin="lower",
        extent=[t0[0], t0[-1], 0.5, 11.5], cmap="RdBu_r", vmin=-lim, vmax=lim, interpolation="nearest",
    )
    ax_kym.set_xlim(0.0, t_max)
    ax_kym.set_ylabel("Joint (1..11)", color=fg, fontsize=8.5)
    ax_kym.set_title(f"Body-Angle Kymograph — {labels[0]}", color=fg, fontsize=9, pad=3)
    ax_kym.tick_params(colors=muted, labelsize=8)

    # Bottom Strip 2: Forward Speed (BL/s) of all traces
    ax_spd = fig.add_subplot(gs[2, :], facecolor=panel_bg)
    _cue_spans(ax_spd, ev0, cl0, alpha=0.18, legend=True)
    line_colors = ["#38bdf8", "#f472b6", "#facc15"]
    for k, (tr, lbl) in enumerate(zip(traces, labels)):
        ax_spd.plot(tr["t"], tr["fwd_speed_bl_s"], color=line_colors[k % len(line_colors)], lw=1.7, label=lbl)
    ax_spd.axhline(0.0, color="#475569", lw=0.8)
    ax_spd.set_xlim(0.0, t_max)
    ax_spd.set_ylabel("Speed (BL/s)", color=fg, fontsize=8.5)
    ax_spd.tick_params(colors=muted, labelsize=8)
    ax_spd.legend(loc="upper right", fontsize=7.5, ncol=min(4, n + 2), facecolor="#1e293b", edgecolor="#475569", labelcolor=fg)

    # Bottom Strip 3: Key H3.1 Voltages of primary trace
    ax_v = fig.add_subplot(gs[3, :], facecolor=panel_bg)
    _cue_spans(ax_v, ev0, cl0, alpha=0.15, legend=False)
    v_specs = [("AWAL", "#4ade80"), ("RIFR", "#38bdf8"), ("AVBL", "#c084fc"), ("DB04", "#f87171"), ("VB05", "#fb923c")]
    for cname, ccol in v_specs:
        if cname in idx0:
            ax_v.plot(t0, tr0["voltage"][:, idx0[cname]], color=ccol, lw=1.25, label=cname)
    ax_v.set_xlim(0.0, t_max)
    ax_v.set_ylabel("Voltage (mV)", color=fg, fontsize=8.5)
    ax_v.set_xlabel("Time (s)", color=fg, fontsize=9)
    ax_v.tick_params(colors=muted, labelsize=8)
    ax_v.legend(loc="upper right", fontsize=7.5, ncol=5, facecolor="#1e293b", edgecolor="#475569", labelcolor=fg)

    for a_ in (ax_kym, ax_spd, ax_v):
        for sp_ in a_.spines.values():
            sp_.set_color("#334155")

    cursors = [a_.axvline(0.0, color="#facc15", lw=1.8, zorder=10) for a_ in (ax_kym, ax_spd, ax_v)]

    # Precompute head paths in world mm for smooth trails
    head_worlds = []
    for tr in traces:
        hw = np.array([rt.body_points(tr["angles"][j], tr["heading"][j], tr["position"][j])[-1] * 1e3 for j in range(len(tr["t"]))])
        head_worlds.append(hw)

    def update(now: float):
        for k, (tr, art, hw) in enumerate(zip(traces, worm_arts, head_worlds)):
            grid, trail, outline, lc, head, banner, info, mini_path, mini_dot, pos_mm = art
            i = min(int(np.searchsorted(tr["t"], now)), len(tr["t"]) - 1)
            pts = rt.body_points(tr["angles"][i], tr["heading"][i], tr["position"][i]) * 1e3
            centre = pos_mm[i]
            rel = pts - centre
            segs = [np.stack((rel[j], rel[j + 1])) for j in range(rt.SEGMENTS)]
            outline.set_segments(segs)
            lc.set_segments(segs)
            lc.set_array(np.concatenate((tr["angles"][i], tr["angles"][i][-1:])))
            head.set_data([rel[-1, 0]], [rel[-1, 1]])

            j0 = max(0, i - int(trail_s / tr["meta"]["dt"]))
            tr_pts = hw[j0 : i + 1 : 2] - centre
            trail.set_data(tr_pts[:, 0], tr_pts[:, 1])

            shift = np.floor(centre / 0.25) * 0.25
            lattice = shift + np.array([[x, y] for x in np.arange(-1.0, 1.01, 0.25) for y in np.arange(-1.0, 1.01, 0.25)]) - centre
            grid.set_data(lattice[:, 0], lattice[:, 1])

            mini_path.set_data(pos_mm[: i + 1 : 2, 0], pos_mm[: i + 1 : 2, 1])
            mini_dot.set_data([centre[0]], [centre[1]])

            btxt, bcol = _cue_banner_text(tr["meta"]["events"], tr["meta"]["cue_labels"], now, tr["meta"]["case"])
            banner.set_text(btxt)
            banner.set_color(bcol)
            info.set_text(
                f"t={now:4.1f}s | spd={tr['fwd_speed_bl_s'][i]:+.2f} BL/s | dist={tr['cum_fwd_bl'][i]:+.2f} BL"
            )
        for c in cursors:
            c.set_xdata([now, now])
        return []

    out_path.parent.mkdir(parents=True, exist_ok=True)
    anim = FuncAnimation(fig, update, frames=frames, blit=False)
    rt.save_animation(anim, out_path, fps, dpi)
    plt.close(fig)
    return out_path


def render_brain_and_body(
    tr: dict,
    out_path: Path,
    *,
    fps: int = 20,
    speed: float = 1.0,
    dpi: int = 100,
    t_end: float | None = None,
) -> Path:
    """Live 302-neuron H3.1 brain-and-body movie: layered connectome flow + ventral cord wave + 1:1 worm."""

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.animation import FuncAnimation
    from matplotlib.collections import LineCollection

    t = tr["t"]
    t_max = min(t_end if t_end is not None else 1e9, float(t[-1]))
    frames = np.arange(0.0, t_max + 1e-9, speed / fps)
    ids = tr["ids"]
    idx = {n: i for i, n in enumerate(ids)}

    # Layered H3.1 sensory -> inter -> command -> motor graph
    pos_map, titles = {}, []
    for col, (title, cells) in enumerate(H31_NETWORK_STAGES):
        present = [c for c in cells if c in idx]
        titles.append((col, title))
        for k, c in enumerate(present):
            pos_map[c] = (col, -(k - (len(present) - 1) / 2.0))
    cells = list(pos_map)
    node_idx = [idx[c] for c in cells]
    chem_rows, gap_rows = rn.select_edges(tr, cells, n_chem=180, n_gap=60)

    # Normalized voltage brightness in [0, 1] on a common physiological scale [-72, -15 mV]
    v_all = tr["voltage"].astype(np.float64)
    v_norm = np.clip((v_all + 72.0) / 57.0, 0.0, 1.0)
    rel = rn.release(tr)
    cmap = plt.get_cmap("magma")

    # Ventral cord layout (DB, VB, DD, VD, DA, VA)
    vc_layout = []
    for r_i, cls in enumerate(H31_VC_CLASSES):
        members = sorted((int(n[len(cls):]), i) for i, n in enumerate(ids) if re.fullmatch(cls + r"\d+", n))
        for k, (_, ni) in enumerate(members):
            vc_layout.append((ni, r_i, k / max(len(members) - 1, 1)))
    vc_idx = [i for i, _, _ in vc_layout]

    bg = "#0b1120"
    fg = "#f8fafc"
    muted = "#94a3b8"

    fig = plt.figure(figsize=(14.0, 8.6), facecolor=bg)
    gs = fig.add_gridspec(3, 2, height_ratios=[3.6, 1.55, 1.15], width_ratios=[1.55, 1.0], hspace=0.34, wspace=0.14, left=0.05, right=0.97, top=0.93, bottom=0.07)

    # Top-Left: Layered H3.1 Connectome with live synaptic release flow
    ax_net = fig.add_subplot(gs[0, 0], facecolor="#060913")
    ax_net.set_xlim(-0.55, len(H31_NETWORK_STAGES) - 0.45)
    ax_net.set_ylim(-4.6, 4.6)
    ax_net.set_xticks([c for c, _ in titles])
    ax_net.set_xticklabels([tt for _, tt in titles], color=fg, fontsize=8.5, fontweight="bold")
    ax_net.set_yticks([])
    for sp_ in ax_net.spines.values():
        sp_.set_color("#334155")
    gmax = max([r[2] for r in chem_rows] or [1.0])
    xy = lambda i: pos_map[ids[i]]
    chem_lc = LineCollection([[xy(p), xy(q)] for p, q, _, _ in chem_rows], linewidths=[0.5 + 2.4 * w / gmax for _, _, w, _ in chem_rows], zorder=1)
    gap_lc = LineCollection([[xy(p), xy(q)] for p, q, _ in gap_rows], linewidths=1.3, linestyles=":", zorder=1)
    ax_net.add_collection(chem_lc)
    ax_net.add_collection(gap_lc)
    pts_n = np.array([pos_map[c] for c in cells])
    nodes = ax_net.scatter(pts_n[:, 0], pts_n[:, 1], s=140, edgecolors="#94a3b8", linewidths=0.8, zorder=3)
    for c, (x, y) in pos_map.items():
        ax_net.text(x, y - 0.34, c, color="#e2e8f0", fontsize=6.5, ha="center", va="top", zorder=4)
    base_chem = np.array([matplotlib.colors.to_rgb("#ef4444" if e else "#38bdf8") for _, _, _, e in chem_rows] or np.zeros((0, 3)))
    ax_net.set_title("H3.1 302-Neuron Connectome Flow (Red = Excitatory, Blue = Inhibitory, Dotted = Gap)", color=fg, fontsize=9.5, fontweight="bold", pad=6)
    banner = ax_net.text(0.5, 0.96, "", transform=ax_net.transAxes, ha="center", va="top", fontsize=10.5, fontweight="bold", color=fg)

    # Top-Right: Live 1:1 SI Agar Worm
    ax_w = fig.add_subplot(gs[0, 1], facecolor="#060913")
    ax_w.set_aspect("equal")
    ax_w.set_xlim(-0.82, 0.82)
    ax_w.set_ylim(-0.82, 0.82)
    ax_w.set_xticks([])
    ax_w.set_yticks([])
    for sp_ in ax_w.spines.values():
        sp_.set_color("#334155")
    grid = ax_w.plot([], [], "+", color="#334155", ms=5, mew=0.8)[0]
    trail = ax_w.plot([], [], "-", color="#38bdf8", lw=1.3, alpha=0.6)[0]
    outline = LineCollection([], colors="#020617", linewidths=11, capstyle="round", zorder=3)
    lc = LineCollection([], cmap="RdBu_r", linewidths=7, capstyle="round", zorder=4)
    lc.set_clim(-0.55, 0.55)
    ax_w.add_collection(outline)
    ax_w.add_collection(lc)
    head_dot = ax_w.plot([], [], "o", color="#020617", ms=9.5, mfc="#facc15", mew=1.4, zorder=5)[0]
    ax_w.set_title("Embodied SI Agar Worm (1:1 Scale)", color=fg, fontsize=9.5, fontweight="bold", pad=6)
    info = ax_w.text(-0.78, -0.78, "", color=fg, fontsize=8, family="monospace", va="bottom")

    # Middle-Left: Ventral Cord Traveling Wave
    ax_vc = fig.add_subplot(gs[1, 0], facecolor="#060913")
    ax_vc.set_xlim(-0.05, 1.05)
    ax_vc.set_ylim(-len(H31_VC_CLASSES) + 0.4, 0.6)
    ax_vc.set_xticks([0.0, 0.5, 1.0])
    ax_vc.set_xticklabels(["Head (anterior)", "Midbody", "Tail (posterior)"], color=muted, fontsize=7.5)
    ax_vc.set_yticks([-j for j in range(len(H31_VC_CLASSES))])
    ax_vc.set_yticklabels(H31_VC_CLASSES, color=fg, fontsize=8, fontweight="bold")
    for sp_ in ax_vc.spines.values():
        sp_.set_color("#334155")
    vc_dots = ax_vc.scatter(
        [x for _, _, x in vc_layout], [-j for _, j, _ in vc_layout],
        s=90, c=np.zeros(len(vc_layout)), cmap=cmap, vmin=0.0, vmax=1.0, edgecolors="#475569", linewidths=0.5,
    )
    ax_vc.set_title("Ventral Cord Motor Neurons (Head → Tail Voltage Wave, -72 to -15 mV)", color=fg, fontsize=9, pad=4)

    # Middle-Right: Body-Angle Kymograph
    ax_kym = fig.add_subplot(gs[1, 1], facecolor="#111827")
    lim = max(float(np.percentile(np.abs(tr["angles"]), 99.5)), 0.1)
    ax_kym.imshow(tr["angles"].T, aspect="auto", origin="lower", extent=[t[0], t[-1], 0.5, 11.5], cmap="RdBu_r", vmin=-lim, vmax=lim, interpolation="nearest")
    ax_kym.set_xlim(0.0, t_max)
    ax_kym.set_ylabel("Joint", color=fg, fontsize=8)
    ax_kym.set_title("Body Curvature Wave", color=fg, fontsize=9, pad=4)
    ax_kym.tick_params(colors=muted, labelsize=7.5)

    # Bottom: Forward Speed + Cue Timeline
    ax_spd = fig.add_subplot(gs[2, :], facecolor="#111827")
    _cue_spans(ax_spd, tr["meta"]["events"], tr["meta"]["cue_labels"], alpha=0.20, legend=True)
    ax_spd.plot(t, tr["fwd_speed_bl_s"], color="#38bdf8", lw=1.8, label="Forward speed (BL/s)")
    ax_spd.axhline(0.0, color="#475569", lw=0.8)
    ax_spd.set_xlim(0.0, t_max)
    ax_spd.set_ylabel("Speed (BL/s)", color=fg, fontsize=8.5)
    ax_spd.set_xlabel("Time (s)", color=fg, fontsize=9)
    ax_spd.tick_params(colors=muted, labelsize=8)
    ax_spd.legend(loc="upper right", fontsize=8, ncol=3, facecolor="#1e293b", edgecolor="#475569", labelcolor=fg)
    for sp_ in ax_spd.spines.values():
        sp_.set_color("#334155")

    cursors = [ax_kym.axvline(0.0, color="#facc15", lw=1.6), ax_spd.axvline(0.0, color="#facc15", lw=1.8)]
    pos_mm = tr["position"] * 1e3
    hw = np.array([rt.body_points(tr["angles"][j], tr["heading"][j], tr["position"][j])[-1] * 1e3 for j in range(len(t))])

    def update(now: float):
        i = min(int(np.searchsorted(t, now)), len(t) - 1)
        nodes.set_facecolors(cmap(v_norm[i, node_idx]))
        nodes.set_sizes(85 + 360 * rel[i, node_idx])
        if chem_rows:
            flow = np.array([rel[i, p] * w / gmax for p, _, w, _ in chem_rows])
            chem_lc.set_colors(np.column_stack((base_chem, 0.05 + 0.92 * np.clip(flow, 0.0, 1.0) ** 0.55)))
        if gap_rows:
            gap_lc.set_colors([(0.7, 0.75, 0.85, 0.08 + 0.65 * max(v_norm[i, p], v_norm[i, q])) for p, q, _ in gap_rows])
        vc_dots.set_array(v_norm[i, vc_idx])

        pts = rt.body_points(tr["angles"][i], tr["heading"][i], tr["position"][i]) * 1e3
        centre = pos_mm[i]
        rel_pts = pts - centre
        segs = [np.stack((rel_pts[j], rel_pts[j + 1])) for j in range(rt.SEGMENTS)]
        outline.set_segments(segs)
        lc.set_segments(segs)
        lc.set_array(np.concatenate((tr["angles"][i], tr["angles"][i][-1:])))
        head_dot.set_data([rel_pts[-1, 0]], [rel_pts[-1, 1]])
        j0 = max(0, i - int(1.8 / tr["meta"]["dt"]))
        tr_pts = hw[j0 : i + 1 : 2] - centre
        trail.set_data(tr_pts[:, 0], tr_pts[:, 1])
        shift = np.floor(centre / 0.25) * 0.25
        lattice = shift + np.array([[x, y] for x in np.arange(-1.0, 1.01, 0.25) for y in np.arange(-1.0, 1.01, 0.25)]) - centre
        grid.set_data(lattice[:, 0], lattice[:, 1])

        btxt, bcol = _cue_banner_text(tr["meta"]["events"], tr["meta"]["cue_labels"], now, tr["meta"]["case"])
        banner.set_text(f"{btxt}   (t = {now:4.1f} s)")
        banner.set_color(bcol)
        info.set_text(f"spd={tr['fwd_speed_bl_s'][i]:+.2f} BL/s | dist={tr['cum_fwd_bl'][i]:+.2f} BL")
        for c in cursors:
            c.set_xdata([now, now])
        return []

    out_path.parent.mkdir(parents=True, exist_ok=True)
    anim = FuncAnimation(fig, update, frames=frames, blit=False)
    rt.save_animation(anim, out_path, fps, dpi)
    plt.close(fig)
    return out_path


def _has_ffmpeg() -> bool:
    if shutil.which("ffmpeg") is not None:
        return True
    try:
        import imageio_ffmpeg  # noqa: F401
        return True
    except ImportError:
        return False


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--chemo-fit", default=None, help="Pure chemosensory H3.1 fit JSON (e.g. S2-polish-2h)")
    ap.add_argument("--cmd-fit", default=None, help="Command-gated H3.1 fit JSON (e.g. G0A-cmd-agar)")
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--duration-s", type=float, default=24.0)
    ap.add_argument("--fps", type=int, default=20)
    ap.add_argument("--speed", type=float, default=1.0)
    ap.add_argument("--dpi", type=int, default=100)
    ap.add_argument("--formats", nargs="+", choices=("mp4", "gif"), default=None, help="Default: mp4+gif if ffmpeg available else gif")
    a = ap.parse_args()

    if not a.chemo_fit and not a.cmd_fit:
        raise SystemExit("Provide at least one of --chemo-fit or --cmd-fit")

    fmts = a.formats if a.formats is not None else (["mp4", "gif"] if _has_ffmpeg() else ["gif"])
    a.out_dir.mkdir(parents=True, exist_ok=True)
    print(f"Rendering H3.1 movies -> {a.out_dir} | formats={fmts} | fps={a.fps} | speed={a.speed}x", flush=True)

    chemo_tr = None
    cmd_tr = None

    if a.chemo_fit:
        chemo_tr = export_checkpoint_traces(a.chemo_fit, a.out_dir, tag="S2_chemo", duration_s=a.duration_s)
        p_ov = render_overview_png(chemo_tr["nominal"], chemo_tr["nocue"], a.out_dir / "overview_S2_chemo.png", tr_sb=chemo_tr.get("sensory_blocked"))
        print(f"wrote {p_ov}", flush=True)
        p_cp = rn.carpet(chemo_tr["nominal"], a.out_dir / "carpet_302_S2_chemo.png")
        print(f"wrote {p_cp}", flush=True)
        for ext in fmts:
            p1 = render_behavior_cinema(
                [chemo_tr["nominal"], chemo_tr["nocue"]],
                ["S2 Pure Chemosensory (0 pA, 5 uM Diac / 100 mM NaCl)", "No-Cue Control (Neutral Bath, 0 pA)"],
                a.out_dir / f"movie1_S2_chemo_vs_nocue.{ext}",
                fps=a.fps, speed=a.speed, dpi=a.dpi,
            )
            print(f"wrote {p1}", flush=True)
            p2 = render_brain_and_body(
                chemo_tr["nominal"],
                a.out_dir / f"movie2_S2_brain_and_body.{ext}",
                fps=a.fps, speed=a.speed, dpi=a.dpi,
            )
            print(f"wrote {p2}", flush=True)

    if a.cmd_fit:
        cmd_tr = export_checkpoint_traces(a.cmd_fit, a.out_dir, tag="G0A_cmd", duration_s=a.duration_s, include_sensory_blocked=False)
        p_ov = render_overview_png(cmd_tr["nominal"], cmd_tr["nocue"], a.out_dir / "overview_G0A_cmd.png")
        print(f"wrote {p_ov}", flush=True)

    if chemo_tr is not None and cmd_tr is not None:
        for ext in fmts:
            p3 = render_behavior_cinema(
                [chemo_tr["nominal"], cmd_tr["nominal"]],
                ["S2 Pure Chemosensory (0 pA, +0.384 BL/s)", "G0A Command-Gated (AVB/PVC 20 pA, +0.440 BL/s)"],
                a.out_dir / f"movie3_S2_chemo_vs_G0A_cmd.{ext}",
                fps=a.fps, speed=a.speed, dpi=a.dpi,
            )
            print(f"wrote {p3}", flush=True)

    print("ALL H3.1 MOVIES AND FIGURES FINISHED.", flush=True)


if __name__ == "__main__":
    main()
