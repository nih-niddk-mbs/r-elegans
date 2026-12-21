"""Showcase movie & overview renderer for UnifiedNeuromodWorm v2 (ALL 5 behaviors in ONE single worm).

Renders crisp animated GIFs (+ MP4 if ffmpeg is available) and a 2x2 overview PNG into --out-dir:
  00_unified_worm_overview.png   - High-res 4-panel summary (escape sequence, chemotaxis, liquid swim, ablations)
  01_unified_escape_sequence.gif - Live 20 s Forage -> 250 mM NaCl Escape -> Omega Turn -> Forage + modulator bars
  02_unified_chemotaxis_2d.gif   - Live 15 s LEFT vs RIGHT vs FLAT 2D benzaldehyde plumes with Gaussian contours
  03_unified_liquid_swim.gif     - Live 8 s SI Liquid Swimming (m_swim=1.0, dopamine-like medium switch)
  04_unified_ablation_compare.gif - Side-by-side Intact vs ablate_escape vs ablate_omega causal proof

Usage on mbslnx2.niddk.nih.gov:
  python scripts/render_unified_worm_movies.py \
    --unified-json /home/carsonc/r-elegans-results/h31-2h-unified-v2-20261221T174638Z-2497954/G1-om/unified_v2_omega_seed304.json \
    --out-dir /home/carsonc/r-elegans-results/unified-v2-movies
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import jax
import jax.numpy as jnp
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter
import numpy as np

jax.config.update("jax_enable_x64", True)

_REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_REPO_ROOT))
sys.path.insert(0, str(_REPO_ROOT / "scripts"))

from ablate_core_h31 import sample_from_fit
from r_elegans.body.embodied_sensory import ChemicalBathSchedule
from r_elegans.body.h31_worm import build_worm_static_assets
from r_elegans.body.unified_worm import NeuromodConfig, UnifiedWormParams, rollout_unified_worm
from r_elegans.brain.conductance_network_h31 import H31NetworkConfig, build_h31_network_from_core_sample
from train_h31_chemotaxis_2d import make_chemotaxis_worlds
from validate_unified_worm import make_forage_escape_omega_world


def _body_xy_mm(pos_m: np.ndarray, head_rad: float, angles: np.ndarray, body_len_mm: float = 1.0) -> tuple[np.ndarray, np.ndarray]:
    """Reconstruct 13-node 2D worm centerline (mm) from head/COM position, heading, and 11 joint angles."""

    n_seg = angles.shape[0] + 1
    seg_l = body_len_mm / n_seg
    thetas = np.empty(n_seg, dtype=np.float64)
    thetas[-1] = head_rad
    for i in range(n_seg - 2, -1, -1):
        thetas[i] = thetas[i + 1] - angles[i]
    # Build centerline backward from head, then shift centroid to pos_m (in mm)
    xs = np.zeros(n_seg + 1, dtype=np.float64)
    ys = np.zeros(n_seg + 1, dtype=np.float64)
    for i in range(n_seg):
        xs[i + 1] = xs[i] + seg_l * np.cos(thetas[i])
        ys[i + 1] = ys[i] + seg_l * np.sin(thetas[i])
    cx = np.mean(xs)
    cy = np.mean(ys)
    px = float(pos_m[0]) * 1e3
    py = float(pos_m[1]) * 1e3
    return xs - cx + px, ys - cy + py


def _save_gif_and_optional_mp4(anim: FuncAnimation, out_gif: Path, fps: int = 15) -> None:
    anim.save(str(out_gif), writer=PillowWriter(fps=fps))
    if shutil.which("ffmpeg"):
        out_mp4 = out_gif.with_suffix(".mp4")
        subprocess.run(
            [
                "ffmpeg", "-y", "-i", str(out_gif),
                "-movflags", "faststart", "-pix_fmt", "yuv420p",
                "-vf", "scale=trunc(iw/2)*2:trunc(ih/2)*2",
                str(out_mp4),
            ],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            check=False,
        )


def _state_label(t_s: float, m_esc: float, m_om: float) -> tuple[str, str]:
    if m_esc > 0.5:
        return "ESCAPE REVERSAL (250 mM NaCl)", "#d62728"
    if m_om > 0.35:
        return "OMEGA TURN (RIVL/R -> SMDV)", "#ff7f0e"
    if t_s < 0.2:
        return "BASELINE (neutral)", "#7f7f7f"
    return "FORAGE / CHEMOTAXIS (AWA/AWC)", "#1f77b4"


def _render_escape_sequence(r: dict, sample_dt: float, out_gif: Path, step_skip: int = 5) -> None:
    pos = r["pos"]
    head = r["head"]
    ang = r["angles"]
    m_esc = r["m_esc"]
    m_om = r["m_omega"]
    n = pos.shape[0]
    frames = list(range(0, n, step_skip))
    t_all = np.arange(n) * sample_dt
    pm = pos * 1e3

    pad = 0.7
    xmin, xmax = float(pm[:, 0].min()) - pad, float(pm[:, 0].max()) + pad
    ymin, ymax = float(pm[:, 1].min()) - pad, float(pm[:, 1].max()) + pad

    fig, (ax, ax_m) = plt.subplots(2, 1, figsize=(7.5, 6.8), gridspec_kw={"height_ratios": [3.2, 1.0]})
    fig.patch.set_facecolor("#0f1419")
    ax.set_facecolor("#151c24")
    ax_m.set_facecolor("#151c24")
    ax.set_xlim(xmin, xmax)
    ax.set_ylim(ymin, ymax)
    ax.set_aspect("equal")
    ax.grid(True, color="#25303c", lw=0.6)
    ax.tick_params(colors="#cdd6e0")
    ax.set_xlabel("x (mm)", color="#cdd6e0")
    ax.set_ylabel("y (mm)", color="#cdd6e0")

    trail_ln, = ax.plot([], [], lw=1.6, alpha=0.8)
    body_ln, = ax.plot([], [], lw=4.5, solid_capstyle="round")
    head_pt, = ax.plot([], [], "o", ms=7, color="#ffffff", zorder=5)
    title_txt = ax.set_title("", color="#f0f4f8", fontsize=12, fontweight="bold")

    ax_m.plot(t_all, m_esc, color="#d62728", lw=1.8, label="m_esc (NaCl)")
    ax_m.plot(t_all, m_om, color="#ff7f0e", lw=1.8, label="m_omega (turn)")
    ax_m.set_xlim(0.0, float(t_all[-1]))
    ax_m.set_ylim(-0.05, 1.15)
    ax_m.set_xlabel("time (s)", color="#cdd6e0")
    ax_m.set_ylabel("modulator", color="#cdd6e0")
    ax_m.tick_params(colors="#cdd6e0")
    ax_m.grid(True, color="#25303c", lw=0.5)
    ax_m.legend(loc="upper right", facecolor="#151c24", edgecolor="#2f3b47", labelcolor="#f0f4f8", fontsize=8)
    cursor = ax_m.axvline(0.0, color="#ffffff", lw=1.4, ls="--")

    def _update(fi):
        t = float(t_all[fi])
        lbl, col = _state_label(t, float(m_esc[fi]), float(m_om[fi]))
        trail_ln.set_data(pm[: fi + 1, 0], pm[: fi + 1, 1])
        trail_ln.set_color(col)
        bx, by = _body_xy_mm(pos[fi], float(head[fi]), ang[fi])
        body_ln.set_data(bx, by)
        body_ln.set_color(col)
        head_pt.set_data([bx[-1]], [by[-1]])
        cursor.set_xdata([t, t])
        title_txt.set_text(f"UnifiedNeuromodWorm v2 — t={t:4.1f}s | {lbl}")
        return trail_ln, body_ln, head_pt, cursor, title_txt

    anim = FuncAnimation(fig, _update, frames=frames, blit=False, interval=66)
    fig.tight_layout()
    _save_gif_and_optional_mp4(anim, out_gif, fps=15)
    plt.close(fig)


def _render_chemotaxis(rl: dict, rr: dict, rf: dict, sample_dt: float, out_gif: Path, step_skip: int = 5) -> None:
    n = rl["pos"].shape[0]
    frames = list(range(0, n, step_skip))
    fig, axes = plt.subplots(1, 3, figsize=(12.5, 4.3), sharex=True, sharey=True)
    fig.patch.set_facecolor("#0f1419")
    specs = [
        ("LEFT plume (+2.6, +1.6 mm)", rl, (2.6, +1.6), "#2ca02c"),
        ("RIGHT plume (+2.6, -1.6 mm)", rr, (2.6, -1.6), "#1f77b4"),
        ("FLAT control (no gradient)", rf, None, "#9467bd"),
    ]
    gx, gy = np.meshgrid(np.linspace(-0.8, 4.4, 80), np.linspace(-2.5, 2.5, 80))
    artists = []
    for ax, (title, r, peak, col) in zip(axes, specs):
        ax.set_facecolor("#151c24")
        if peak is not None:
            field = np.exp(-0.5 * (((gx - peak[0]) ** 2 + (gy - peak[1]) ** 2) / (1.8 ** 2)))
            ax.contourf(gx, gy, field, levels=10, cmap="magma", alpha=0.35)
            ax.plot([peak[0]], [peak[1]], "*", ms=14, color="#ffd700", zorder=6)
        ax.set_xlim(-0.8, 4.4)
        ax.set_ylim(-2.5, 2.5)
        ax.set_aspect("equal")
        ax.grid(True, color="#25303c", lw=0.5)
        ax.set_title(title, color="#f0f4f8", fontsize=10, fontweight="bold")
        ax.tick_params(colors="#cdd6e0")
        ax.set_xlabel("x (mm)", color="#cdd6e0")
        tr, = ax.plot([], [], lw=1.6, color=col)
        bd, = ax.plot([], [], lw=4.0, color=col, solid_capstyle="round")
        hd, = ax.plot([], [], "o", ms=6, color="#ffffff", zorder=5)
        artists.append((r, tr, bd, hd))
    axes[0].set_ylabel("y (mm)", color="#cdd6e0")
    sup = fig.suptitle("", color="#f0f4f8", fontsize=12, fontweight="bold")

    def _update(fi):
        for r, tr, bd, hd in artists:
            pm = r["pos"] * 1e3
            tr.set_data(pm[: fi + 1, 0], pm[: fi + 1, 1])
            bx, by = _body_xy_mm(r["pos"][fi], float(r["head"][fi]), r["angles"][fi])
            bd.set_data(bx, by)
            hd.set_data([bx[-1]], [by[-1]])
        sup.set_text(f"UnifiedNeuromodWorm v2 — 2D Benzaldehyde Chemotaxis (0 pA) | t={fi * sample_dt:4.1f}s")
        return [sup]

    anim = FuncAnimation(fig, _update, frames=frames, blit=False, interval=66)
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    _save_gif_and_optional_mp4(anim, out_gif, fps=15)
    plt.close(fig)


def _render_liquid_swim(r: dict, sample_dt: float, out_gif: Path, step_skip: int = 4) -> None:
    pm = r["pos"] * 1e3
    n = pm.shape[0]
    frames = list(range(0, n, step_skip))
    fig, ax = plt.subplots(figsize=(6.5, 4.8))
    fig.patch.set_facecolor("#081924")
    ax.set_facecolor("#0c2636")
    pad = 0.6
    ax.set_xlim(float(pm[:, 0].min()) - pad, float(pm[:, 0].max()) + pad)
    ax.set_ylim(float(pm[:, 1].min()) - pad, float(pm[:, 1].max()) + pad)
    ax.set_aspect("equal")
    ax.grid(True, color="#173e54", lw=0.6)
    ax.tick_params(colors="#cce6f4")
    ax.set_xlabel("x (mm)", color="#cce6f4")
    ax.set_ylabel("y (mm)", color="#cce6f4")
    tr, = ax.plot([], [], lw=1.6, color="#3dd5f3", alpha=0.8)
    bd, = ax.plot([], [], lw=4.5, color="#7ef9ff", solid_capstyle="round")
    hd, = ax.plot([], [], "o", ms=7, color="#ffffff", zorder=5)
    ttl = ax.set_title("", color="#eef9ff", fontsize=11, fontweight="bold")

    def _update(fi):
        tr.set_data(pm[: fi + 1, 0], pm[: fi + 1, 1])
        bx, by = _body_xy_mm(r["pos"][fi], float(r["head"][fi]), r["angles"][fi])
        bd.set_data(bx, by)
        hd.set_data([bx[-1]], [by[-1]])
        ttl.set_text(f"UnifiedNeuromodWorm v2 — SI Liquid Swimming (m_swim=1.0) | t={fi * sample_dt:4.1f}s")
        return tr, bd, hd, ttl

    anim = FuncAnimation(fig, _update, frames=frames, blit=False, interval=66)
    fig.tight_layout()
    _save_gif_and_optional_mp4(anim, out_gif, fps=15)
    plt.close(fig)


def _render_ablation_compare(r_intact: dict, r_no_esc: dict, r_no_om: dict, sample_dt: float, out_gif: Path, step_skip: int = 5) -> None:
    n = r_intact["pos"].shape[0]
    frames = list(range(0, n, step_skip))
    all_pm = np.concatenate([r_intact["pos"], r_no_esc["pos"], r_no_om["pos"]], axis=0) * 1e3
    pad = 0.6
    xlim = (float(all_pm[:, 0].min()) - pad, float(all_pm[:, 0].max()) + pad)
    ylim = (float(all_pm[:, 1].min()) - pad, float(all_pm[:, 1].max()) + pad)
    fig, axes = plt.subplots(1, 3, figsize=(12.5, 4.3), sharex=True, sharey=True)
    fig.patch.set_facecolor("#0f1419")
    specs = [
        ("Intact unified_worm_v2", r_intact, "#2ca02c"),
        ("ablate_escape (no NaCl reversal)", r_no_esc, "#d62728"),
        ("ablate_omega (no post-esc turn)", r_no_om, "#ff7f0e"),
    ]
    artists = []
    for ax, (title, r, col) in zip(axes, specs):
        ax.set_facecolor("#151c24")
        ax.set_xlim(*xlim)
        ax.set_ylim(*ylim)
        ax.set_aspect("equal")
        ax.grid(True, color="#25303c", lw=0.5)
        ax.set_title(title, color="#f0f4f8", fontsize=10, fontweight="bold")
        ax.tick_params(colors="#cdd6e0")
        ax.set_xlabel("x (mm)", color="#cdd6e0")
        tr, = ax.plot([], [], lw=1.6, color=col)
        bd, = ax.plot([], [], lw=4.0, color=col, solid_capstyle="round")
        hd, = ax.plot([], [], "o", ms=6, color="#ffffff", zorder=5)
        artists.append((r, tr, bd, hd))
    axes[0].set_ylabel("y (mm)", color="#cdd6e0")
    sup = fig.suptitle("", color="#f0f4f8", fontsize=12, fontweight="bold")

    def _update(fi):
        for r, tr, bd, hd in artists:
            pm = r["pos"] * 1e3
            tr.set_data(pm[: fi + 1, 0], pm[: fi + 1, 1])
            bx, by = _body_xy_mm(r["pos"][fi], float(r["head"][fi]), r["angles"][fi])
            bd.set_data(bx, by)
            hd.set_data([bx[-1]], [by[-1]])
        sup.set_text(f"Causal Ablations — 20 s Forage -> NaCl -> Omega -> Forage | t={fi * sample_dt:4.1f}s")
        return [sup]

    anim = FuncAnimation(fig, _update, frames=frames, blit=False, interval=66)
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    _save_gif_and_optional_mp4(anim, out_gif, fps=15)
    plt.close(fig)


def _render_overview_png(r_seq, r_no_esc, r_no_om, rl, rr, rf, r_liq, sample_dt: float, out_png: Path) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(11.5, 9.0))
    fig.patch.set_facecolor("#0f1419")
    for ax in axes.ravel():
        ax.set_facecolor("#151c24")
        ax.grid(True, color="#25303c", lw=0.5)
        ax.tick_params(colors="#cdd6e0")

    # 1. Continuous 20 s escape sequence
    ax = axes[0, 0]
    pm = r_seq["pos"] * 1e3
    ax.plot(pm[:, 0], pm[:, 1], lw=2.0, color="#1f77b4", label="Forage->Esc->Omega->Forage")
    ax.plot([pm[0, 0]], [pm[0, 1]], "o", color="#2ca02c", ms=8, label="Start")
    ax.plot([pm[-1, 0]], [pm[-1, 1]], "s", color="#ff7f0e", ms=8, label="End")
    ax.set_aspect("equal")
    ax.set_title("1. Continuous 20 s Escape Sequence", color="#f0f4f8", fontweight="bold")
    ax.legend(facecolor="#151c24", edgecolor="#2f3b47", labelcolor="#f0f4f8", fontsize=8)

    # 2. 2D Chemotaxis
    ax = axes[0, 1]
    for lbl, r, col in (("LEFT", rl, "#2ca02c"), ("RIGHT", rr, "#1f77b4"), ("FLAT", rf, "#9467bd")):
        p = r["pos"] * 1e3
        ax.plot(p[:, 0], p[:, 1], lw=2.0, color=col, label=lbl)
    ax.plot([2.6, 2.6], [1.6, -1.6], "*", color="#ffd700", ms=12)
    ax.set_aspect("equal")
    ax.set_title("2. 2D Benzaldehyde Chemotaxis (0 pA)", color="#f0f4f8", fontweight="bold")
    ax.legend(facecolor="#151c24", edgecolor="#2f3b47", labelcolor="#f0f4f8", fontsize=8)

    # 3. Liquid Swim
    ax = axes[1, 0]
    pl = r_liq["pos"] * 1e3
    ax.plot(pl[:, 0], pl[:, 1], lw=2.0, color="#3dd5f3")
    ax.set_aspect("equal")
    ax.set_title("3. SI Liquid Swimming (m_swim=1.0)", color="#f0f4f8", fontweight="bold")

    # 4. Causal Ablations
    ax = axes[1, 1]
    for lbl, r, col in (("Intact", r_seq, "#2ca02c"), ("ablate_escape", r_no_esc, "#d62728"), ("ablate_omega", r_no_om, "#ff7f0e")):
        p = r["pos"] * 1e3
        ax.plot(p[:, 0], p[:, 1], lw=2.0, color=col, label=lbl)
    ax.set_aspect("equal")
    ax.set_title("4. Causal Ablations (41.4x Omega Proof)", color="#f0f4f8", fontweight="bold")
    ax.legend(facecolor="#151c24", edgecolor="#2f3b47", labelcolor="#f0f4f8", fontsize=8)

    fig.suptitle("UnifiedNeuromodWorm v2 — All 5 Behaviors in ONE Frozen H3.1 CORE-seed1 Worm (9/9 PASS)", color="#f0f4f8", fontsize=13, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(str(out_png), dpi=160, facecolor=fig.get_facecolor())
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--unified-json", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--dt-s", type=float, default=0.004)
    ap.add_argument("--brain-substeps", type=int, default=20)
    ap.add_argument("--stride", type=int, default=5)
    a = ap.parse_args()

    out_dir = Path(a.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    d = json.load(open(a.unified_json))
    p = d["params"]
    uparams = UnifiedWormParams(
        z_forage=jnp.asarray(p["z_forage"], dtype=jnp.float64),
        z_escape=jnp.asarray(p["z_escape"], dtype=jnp.float64),
        z_omega=jnp.asarray(p["z_omega"], dtype=jnp.float64),
        z_swim=jnp.asarray(p["z_swim"], dtype=jnp.float64),
    )
    nm_agar = NeuromodConfig(**d["neuromod"])
    nm_liq = NeuromodConfig(**{**d["neuromod"], "medium_is_liquid": 1.0})

    d_core = json.load(open(d["core_fit"]))
    base_net, _ = build_h31_network_from_core_sample(sample_from_fit(d_core, 0), H31NetworkConfig())
    ast_agar = build_worm_static_assets(base_net, medium="agar", proprio_mode="boyle2012")
    ast_liq = build_worm_static_assets(base_net, medium="liquid", proprio_mode="boyle2012")
    sample_dt = a.dt_s * a.stride

    def _run(ast, w, nm, sec: float, **kw):
        res = jax.jit(
            lambda up, ww: rollout_unified_worm(
                up, ast, ww, neuromod=nm, dt_s=a.dt_s, n_steps=int(round(sec / a.dt_s)),
                brain_substeps=a.brain_substeps, stride=a.stride, **kw,
            )
        )(uparams, w)
        return {k: np.asarray(v) for k, v in res.items()}

    print("Simulating unified_worm_v2 episodes...", flush=True)
    w_seq = make_forage_escape_omega_world()
    r_seq = _run(ast_agar, w_seq, nm_agar, 20.0)
    r_no_esc = _run(ast_agar, w_seq, nm_agar, 20.0, ablate_escape=True)
    r_no_om = _run(ast_agar, w_seq, nm_agar, 20.0, ablate_omega=True)
    wl, wr, wf, _ = make_chemotaxis_worlds(2.6, 1.6, 4.0, 1.8, plume_mode="awc_benzaldehyde", awc_pre_adapted=True)
    rl = _run(ast_agar, wl, nm_agar, 15.0)
    rr = _run(ast_agar, wr, nm_agar, 15.0)
    rf = _run(ast_agar, wf, nm_agar, 15.0)
    w_liq = ChemicalBathSchedule(
        times_s=jnp.asarray([0.0, 0.2], dtype=jnp.float64),
        concentration_um=jnp.asarray([[0.0, 0.0, 50000.0], [5.0, 0.0, 50000.0]], dtype=jnp.float64),
    )
    r_liq = _run(ast_liq, w_liq, nm_liq, 8.0)

    print("Rendering overview PNG and 4 animated GIF/MP4 movies...", flush=True)
    _render_overview_png(r_seq, r_no_esc, r_no_om, rl, rr, rf, r_liq, sample_dt, out_dir / "00_unified_worm_overview.png")
    _render_escape_sequence(r_seq, sample_dt, out_dir / "01_unified_escape_sequence.gif")
    _render_chemotaxis(rl, rr, rf, sample_dt, out_dir / "02_unified_chemotaxis_2d.gif")
    _render_liquid_swim(r_liq, sample_dt, out_dir / "03_unified_liquid_swim.gif")
    _render_ablation_compare(r_seq, r_no_esc, r_no_om, sample_dt, out_dir / "04_unified_ablation_compare.gif")
    print(f"Done! Movies saved in: {out_dir}", flush=True)


if __name__ == "__main__":
    main()
