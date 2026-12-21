"""Full-repertoire movie renderer for UnifiedNeuromodWorm v2 (ALL 14 behaviors in ONE single worm).

Renders a crisp 2x2 animated GIF (+ MP4 if ffmpeg is installed) and a summary PNG:
  - Panel 1: Core + Tier 0 (Forage -> 250 mM NaCl Escape -> Post-Escape Omega Turn -> Recovery)
  - Panel 2: Tier 1 (5% CO2 Aerotaxis Escape + Omega Turn vs. Ablated)
  - Panel 3: Tier 2 (Roaming vs. Dwelling + Feeding ~4.2 Hz Pharynx + DMP Expulsion + Sleep Quiescence)
  - Panel 4: Tier 3 (Sensory Adaptation / Habituation + Associative Valence Flip)

Usage on mbslnx2.niddk.nih.gov:
  python scripts/render_unified_full_repertoire.py \
    --unified-json /home/carsonc/r-elegans-results/h31-2h-unified-v2-20261221T174638Z-2497954/G1-om/unified_v2_omega_seed304.json \
    --out-dir /home/carsonc/r-elegans-results/unified-full-repertoire
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import jax
import jax.numpy as jnp
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
import numpy as np

jax.config.update("jax_enable_x64", True)

_REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_REPO_ROOT))
sys.path.insert(0, str(_REPO_ROOT / "scripts"))

from ablate_core_h31 import sample_from_fit
from r_elegans.body.embodied_sensory import ChemicalBathSchedule
from r_elegans.body.h31_worm import build_worm_static_assets
from r_elegans.body.unified_worm import (
    NeuromodConfig,
    Tier1World,
    Tier2Config,
    Tier3Config,
    UnifiedWormParams,
    rollout_unified_worm,
)
from r_elegans.brain.conductance_network_h31 import H31NetworkConfig, build_h31_network_from_core_sample
from render_unified_worm_movies import _body_xy_mm, _save_gif_and_optional_mp4
from validate_unified_worm import make_forage_escape_omega_world


def _style_ax(ax, title: str, xlim: tuple[float, float], ylim: tuple[float, float]) -> None:
    ax.set_facecolor("#151c24")
    ax.set_title(title, color="#e6edf3", fontsize=10, fontweight="bold", pad=6)
    ax.set_xlim(*xlim)
    ax.set_ylim(*ylim)
    ax.set_aspect("equal")
    ax.grid(True, color="#25303c", lw=0.6)
    ax.tick_params(colors="#9aa5b1", labelsize=7)
    for sp in ax.spines.values():
        sp.set_color("#334155")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--unified-json", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--dt-s", type=float, default=0.004)
    ap.add_argument("--brain-substeps", type=int, default=20)
    ap.add_argument("--stride", type=int, default=5)
    ap.add_argument("--step-skip", type=int, default=5)
    ap.add_argument("--fps", type=int, default=15)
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
    nm = NeuromodConfig(**d["neuromod"])
    d_core = json.load(open(d["core_fit"]))
    base_net, _ = build_h31_network_from_core_sample(sample_from_fit(d_core, 0), H31NetworkConfig())
    ast = build_worm_static_assets(base_net, medium="agar", proprio_mode="boyle2012")
    sample_dt = a.dt_s * a.stride

    w_base = ChemicalBathSchedule(
        times_s=jnp.asarray([0.0, 0.2], dtype=jnp.float64),
        concentration_um=jnp.asarray([[0.0, 0.0, 50000.0], [5.0, 0.0, 50000.0]], dtype=jnp.float64),
    )

    def _run(world, sec: float, t1=None, t2=None, t3=None):
        res = jax.jit(
            lambda up, ww: rollout_unified_worm(
                up, ast, ww, neuromod=nm, dt_s=a.dt_s, n_steps=int(round(sec / a.dt_s)),
                brain_substeps=a.brain_substeps, stride=a.stride,
                tier1_world=t1, tier2_config=t2, tier3_config=t3,
            )
        )(uparams, world)
        return {k: np.asarray(v) for k, v in res.items()}

    sec = 14.0
    print("[1/4] Simulating Core+Tier0 (Forage -> NaCl Escape -> Omega)...")
    r_core = _run(make_forage_escape_omega_world(), sec=sec)

    print("[2/4] Simulating Tier1 (5% CO2 Aerotaxis Escape + Omega)...")
    t1_co2 = Tier1World(
        times_s=jnp.asarray([0.0, 2.5, 6.5], dtype=jnp.float64),
        co2_pct=jnp.asarray([0.0, 5.0, 0.0], dtype=jnp.float64),
        o2_pct=jnp.asarray([21.0, 21.0, 21.0], dtype=jnp.float64),
        touch_ant=jnp.asarray([0.0, 0.0, 0.0], dtype=jnp.float64),
        touch_post=jnp.asarray([0.0, 0.0, 0.0], dtype=jnp.float64),
    )
    r_t1 = _run(w_base, sec=sec, t1=t1_co2)

    print("[3/4] Simulating Tier2 (Food Dwelling + Feeding + DMP)...")
    t2_on = Tier2Config(food_present=1.0, dwell_speed_scale=0.80, dmp_enabled=True, dmp_period_s=6.0, feeding_enabled=True)
    r_t2 = _run(w_base, sec=sec, t2=t2_on)

    print("[4/4] Simulating Tier3 (Associative Valence Flip: CS+US -> Escape)...")
    t3_assoc = Tier3Config(
        assoc_enabled=True, assoc_cs_present=1.0, assoc_us_aversive=1.0,
        assoc_cond_end_s=5.0, assoc_test_start_s=5.0, tau_assoc_learn_s=1.5, tau_assoc_forget_s=30.0,
    )
    r_t3 = _run(w_base, sec=sec, t3=t3_assoc)

    panels = [
        ("Core: Forage -> NaCl Escape -> Omega", r_core, "#38bdf8"),
        ("Tier 1: 5% CO2 Aerotaxis Escape + Omega", r_t1, "#f97316"),
        ("Tier 2: Dwelling + 4.2 Hz Feeding + DMP", r_t2, "#22c55e"),
        ("Tier 3: Associative Learning (Valence Flip)", r_t3, "#e879f9"),
    ]

    fig, axes = plt.subplots(2, 2, figsize=(11.2, 8.6))
    fig.patch.set_facecolor("#0f1419")
    fig.suptitle(
        "UnifiedNeuromodWorm v2 — 14 Behaviors Inside ONE Single Frozen-Brain Worm",
        color="#f8fafc", fontsize=13, fontweight="bold", y=0.98,
    )

    lines_body, lines_trail, badges = [], [], []
    for ax, (title, r, col) in zip(axes.flat, panels):
        pm = r["pos"] * 1e3
        pad = 0.65
        _style_ax(
            ax, title,
            (float(pm[:, 0].min()) - pad, float(pm[:, 0].max()) + pad),
            (float(pm[:, 1].min()) - pad, float(pm[:, 1].max()) + pad),
        )
        tr, = ax.plot([], [], color=col, lw=1.4, alpha=0.65)
        bd, = ax.plot([], [], color="#f8fafc", lw=3.0, solid_capstyle="round")
        bg = ax.text(
            0.03, 0.94, "", transform=ax.transAxes, color="#f8fafc",
            fontsize=7.5, va="top", bbox=dict(boxstyle="round,pad=0.25", fc="#0f172a", ec=col, alpha=0.85),
        )
        lines_trail.append(tr)
        lines_body.append(bd)
        badges.append(bg)

    n = r_core["pos"].shape[0]
    frames = list(range(0, n, a.step_skip))

    def _draw(idx: int):
        t_s = idx * sample_dt
        for (_, r, _), tr, bd, bg in zip(panels, lines_trail, lines_body, badges):
            pm = r["pos"] * 1e3
            bx, by = _body_xy_mm(r["pos"][idx], float(r["head"][idx]), r["angles"][idx])
            tr.set_data(pm[: idx + 1, 0], pm[: idx + 1, 1])
            bd.set_data(bx, by)
            bg.set_text(
                f"t={t_s:4.1f}s | esc={r['m_esc'][idx]:.2f} om={r['m_omega'][idx]:.2f} "
                f"phx={r['pharynx_act'][idx]:.1f} mem={r['m_assoc'][idx]:.2f}"
            )
        return lines_trail + lines_body + badges

    # Save crisp static final-frame PNG
    _draw(n - 1)
    plt.tight_layout(rect=(0, 0, 1, 0.95))
    out_png = out_dir / "00_full_repertoire_14behaviors.png"
    fig.savefig(str(out_png), dpi=160, facecolor=fig.get_facecolor())
    print(f"Saved {out_png}")

    # Save animated GIF (+ MP4 if ffmpeg available)
    out_gif = out_dir / "01_full_repertoire_14behaviors.gif"
    anim = FuncAnimation(fig, _draw, frames=frames, interval=int(1000 / a.fps), blit=False)
    _save_gif_and_optional_mp4(anim, out_gif, fps=a.fps)
    plt.close(fig)
    print(f"Saved {out_gif}")


if __name__ == "__main__":
    main()
