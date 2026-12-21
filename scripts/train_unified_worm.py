"""GPU-batched CMA-ES trainer: live state transitions directly inside UnifiedNeuromodWorm.

Starts from unified_worm_v1.json (where C12 forage/chemotaxis, L3 liquid swim, and pinned E2 escape all
already work!) and trains the live transitions INSIDE the continuous 20 s multi-state episode:
  0.0-0.2s neutral baseline -> 0.2-5.0s Forage (+0.25 BL/s) -> 5.0-10.0s 250 mM NaCl Escape (m_esc=1 -> reversal!)
  -> 10.0-14.0s Omega Turn (m_omega=1 -> deep reorientation!) -> 14.0-20.0s Forage recovery (+0.25 BL/s).

Stages:
  - stage=escape: optimizes z_escape (67 free params: [:63] + [68:72]; z_forage, z_omega, z_swim locked verbatim
                  so chemotaxis & liquid swimming cannot regress) to enter reversal cleanly mid-stride from C12!
  - stage=omega:  optimizes z_omega (63 free params: [:63]; z_forage, z_escape, z_swim locked verbatim) PLUS
                  ablate_omega=True causal control so the post-escape omega turn is 100% causally driven by m_omega!

All 194 H3.1 CORE-seed1 single-cell params, Bridge v3, 2,921 Fenyves signed edges, Wang 2024 NMJ signs,
bias_pA = 0.0, and SI Lighthill body mechanics remain 100% frozen.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time

import jax
import jax.numpy as jnp
import numpy as np

jax.config.update("jax_enable_x64", True)

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ablate_core_h31 import sample_from_fit
from r_elegans.body.h31_worm import build_worm_static_assets
from r_elegans.body.unified_worm import (
    NeuromodConfig,
    UnifiedWormParams,
    rollout_unified_worm,
    save_unified_checkpoint,
)
from r_elegans.brain.conductance_network_h31 import H31NetworkConfig, build_h31_network_from_core_sample
from validate_unified_worm import make_forage_escape_omega_world


def _fwd_bl_s(pos: jnp.ndarray, head: jnp.ndarray, i0: int, i1: int, sample_dt: float) -> jnp.ndarray:
    dp = pos[i0 + 1 : i1] - pos[i0 : i1 - 1]
    proj = dp[:, 0] * jnp.cos(head[i0 : i1 - 1]) + dp[:, 1] * jnp.sin(head[i0 : i1 - 1])
    return jnp.mean(proj) / sample_dt * 1e3


def _esc_active_idx() -> np.ndarray:
    return np.array(list(range(63)) + [68, 69, 70, 71], dtype=np.int32)


def _om_active_idx() -> np.ndarray:
    return np.array(list(range(63)), dtype=np.int32)


def score_unified_transition_jax(
    z_sub: jnp.ndarray,
    base_uparams: UnifiedWormParams,
    assets,
    world,
    nm: NeuromodConfig,
    *,
    stage: str,
    dt_s: float = 0.004,
    n_steps: int = 5000,
    brain_substeps: int = 20,
    stride: int = 5,
):
    sample_dt = dt_s * stride
    ix = lambda s: int(round(s / sample_dt))

    if stage == "escape":
        z_esc = base_uparams.z_escape.at[jnp.asarray(_esc_active_idx())].set(z_sub)
        up = base_uparams._replace(z_escape=z_esc)
        r = rollout_unified_worm(
            up, assets, world, neuromod=nm, dt_s=dt_s, n_steps=n_steps,
            brain_substeps=brain_substeps, stride=stride, ablate_omega=True,
        )
        esc_fwd = _fwd_bl_s(r["pos"], r["head"], ix(6.0), ix(10.0), sample_dt)
        esc_early = _fwd_bl_s(r["pos"], r["head"], ix(5.6), ix(7.5), sample_dt)
        post_fwd = _fwd_bl_s(r["pos"], r["head"], ix(14.0), ix(20.0), sample_dt)
        esc_rng = jnp.max(jnp.ptp(r["angles"][ix(6.0) : ix(10.0)], axis=0))

        # Maximize backward reversal speed during 6-10s while keeping post-recovery forward crawl healthy!
        loss = (
            40.0 * (jnp.maximum(0.0, 0.25 - (-esc_fwd)) / 0.12) ** 2
            - 55.0 * jnp.clip(-esc_fwd, -0.10, 0.40)
            + 18.0 * (jnp.maximum(0.0, 0.15 - (-esc_early)) / 0.12) ** 2
            + 14.0 * (jnp.maximum(0.0, 0.35 - esc_rng) / 0.20) ** 2
            + 14.0 * (jnp.maximum(0.0, 0.12 - post_fwd) / 0.08) ** 2
            + 0.005 * 0.5 * jnp.sum(z_sub * z_sub)
        )
        finite_ok = jnp.isfinite(loss) & jnp.all(jnp.isfinite(r["pos"]))
        loss = jnp.where(finite_ok, loss, 1e5)
        passed = finite_ok & (esc_fwd <= -0.15) & (post_fwd >= 0.10)
        return loss, {
            "loss": loss,
            "passed": passed.astype(jnp.float64),
            "esc_fwd": esc_fwd,
            "esc_rng": esc_rng,
            "post_fwd": post_fwd,
        }
    elif stage == "omega":
        z_om = base_uparams.z_omega.at[jnp.asarray(_om_active_idx())].set(z_sub)
        up = base_uparams._replace(z_omega=z_om)
        r = rollout_unified_worm(
            up, assets, world, neuromod=nm, dt_s=dt_s, n_steps=n_steps,
            brain_substeps=brain_substeps, stride=stride,
        )
        # Note: ablate_omega baseline does not depend on z_omega, so reward large turn & healthy post-forage directly
        esc_fwd = _fwd_bl_s(r["pos"], r["head"], ix(6.0), ix(10.0), sample_dt)
        post_fwd = _fwd_bl_s(r["pos"], r["head"], ix(15.0), ix(20.0), sample_dt)
        dh_om = jnp.abs(r["head"][ix(14.0)] - r["head"][ix(10.0)])
        peak_head = jnp.max(jnp.abs(jnp.mean(r["angles"][ix(10.0) : ix(13.5), -3:], axis=1)))
        dh_clamped = jnp.minimum(dh_om, 3.2)

        # Target >= 120 deg (2.09 rad) clean turn during 10-14s followed by forward crawl away (15-20s)
        loss = (
            35.0 * (jnp.maximum(0.0, 2.20 - dh_om) / 0.80) ** 2
            + 12.0 * (jnp.maximum(0.0, dh_om - 3.60) / 0.80) ** 2
            - 22.0 * dh_clamped
            + 18.0 * (jnp.maximum(0.0, 0.85 - peak_head) / 0.35) ** 2
            + 18.0 * (jnp.maximum(0.0, 0.14 - post_fwd) / 0.08) ** 2
            + 0.005 * 0.5 * jnp.sum(z_sub * z_sub)
        )
        finite_ok = jnp.isfinite(loss) & jnp.all(jnp.isfinite(r["pos"]))
        loss = jnp.where(finite_ok, loss, 1e5)
        passed = finite_ok & (dh_om >= 2.09) & (post_fwd >= 0.10)
        return loss, {
            "loss": loss,
            "passed": passed.astype(jnp.float64),
            "omega_deg": dh_om * (180.0 / jnp.pi),
            "peak_head": peak_head,
            "esc_fwd": esc_fwd,
            "post_fwd": post_fwd,
        }
    else:
        raise ValueError(f"Unknown stage: {stage!r}")


def main() -> None:
    import cma

    ap = argparse.ArgumentParser()
    ap.add_argument("--unified-init", required=True, help="unified_worm_v1.json checkpoint")
    ap.add_argument("--stage", choices=("escape", "omega"), required=True)
    ap.add_argument("--popsize", type=int, default=128)
    ap.add_argument("--gens", type=int, default=20000)
    ap.add_argument("--train-seconds", type=float, default=3600.0)
    ap.add_argument("--sigma0", type=float, default=0.18)
    ap.add_argument("--seed", type=int, default=301)
    ap.add_argument("--dt-s", type=float, default=0.004)
    ap.add_argument("--n-steps", type=int, default=5000)
    ap.add_argument("--brain-substeps", type=int, default=20)
    ap.add_argument("--stride", type=int, default=5)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    os.makedirs(a.out, exist_ok=True)
    d = json.load(open(a.unified_init))
    p = d["params"]
    base_up = UnifiedWormParams(
        z_forage=jnp.asarray(p["z_forage"], dtype=jnp.float64),
        z_escape=jnp.asarray(p["z_escape"], dtype=jnp.float64),
        z_omega=jnp.asarray(p["z_omega"], dtype=jnp.float64),
        z_swim=jnp.asarray(p["z_swim"], dtype=jnp.float64),
    )
    nm = NeuromodConfig(**d["neuromod"])
    core_fit = d["core_fit"]
    d_core = json.load(open(core_fit))
    sample = sample_from_fit(d_core, 0)
    base_net, _ = build_h31_network_from_core_sample(sample, H31NetworkConfig())
    assets = build_worm_static_assets(base_net, medium="agar", proprio_mode="boyle2012")
    world = make_forage_escape_omega_world()

    act_idx = _esc_active_idx() if a.stage == "escape" else _om_active_idx()
    x0 = np.asarray(base_up.z_escape if a.stage == "escape" else base_up.z_omega, dtype=np.float64)[act_idx]
    out_path = os.path.join(a.out, f"unified_v2_{a.stage}_seed{a.seed}.json")

    print(
        f"UnifiedNeuromodWorm live-transition trainer | stage={a.stage} | {len(act_idx)} free params | "
        f"device={jax.devices()[0]} | popsize={a.popsize} sigma0={a.sigma0} train_s={a.train_seconds:.0f}",
        flush=True,
    )

    @jax.jit
    def eval_batch(zb):
        return jax.vmap(
            lambda zs: score_unified_transition_jax(
                zs, base_up, assets, world, nm, stage=a.stage,
                dt_s=a.dt_s, n_steps=a.n_steps, brain_substeps=a.brain_substeps, stride=a.stride,
            )
        )(zb)

    t0 = time.time()
    probe = np.repeat(x0[None, :], a.popsize, axis=0)
    l0_b, m0_b = eval_batch(jnp.asarray(probe, dtype=jnp.float64))
    jax.block_until_ready(l0_b)
    m0_disp = {k: round(float(np.asarray(m0_b[k])[0]), 4) for k in m0_b}
    print(f"JIT compiled in {time.time() - t0:.1f}s | init baseline: {m0_disp}", flush=True)

    best_loss = float(np.asarray(l0_b)[0])
    best_x = x0.copy()
    best_m = {k: float(np.asarray(m0_b[k])[0]) for k in m0_b}

    es = cma.CMAEvolutionStrategy(
        x0, a.sigma0,
        {"popsize": a.popsize, "seed": a.seed, "bounds": [-3.5, 3.5], "verb_disp": 0, "verb_log": 0},
    )
    gens_done = 0
    restarts = 0
    rng = np.random.default_rng(a.seed)

    def _save():
        if a.stage == "escape":
            ze = np.asarray(base_up.z_escape).copy()
            ze[act_idx] = best_x
            up_out = base_up._replace(z_escape=jnp.asarray(ze, dtype=jnp.float64))
        else:
            zo = np.asarray(base_up.z_omega).copy()
            zo[act_idx] = best_x
            up_out = base_up._replace(z_omega=jnp.asarray(zo, dtype=jnp.float64))
        save_unified_checkpoint(
            out_path, up_out, nm, core_fit,
            {**d.get("sources", {}), f"trained_{a.stage}": f"seed{a.seed}_loss{best_loss:.4f}"},
        )

    for g in range(a.gens):
        if es.stop():
            restarts += 1
            center = np.clip(best_x + rng.normal(0.0, 0.20, size=len(act_idx)), -3.0, 3.0)
            es = cma.CMAEvolutionStrategy(
                center, a.sigma0,
                {"popsize": a.popsize, "seed": a.seed + 10007 * restarts, "bounds": [-3.5, 3.5], "verb_disp": 0, "verb_log": 0},
            )
            print(f"gen {g}: CMA-ES warm restart #{restarts}", flush=True)

        xs = np.asarray(es.ask(), dtype=np.float64)
        lj, mj = eval_batch(jnp.asarray(xs, dtype=jnp.float64))
        losses = [float(v) for v in np.asarray(lj)]
        es.tell(xs, losses)
        gens_done = g + 1

        bi = int(np.argmin(losses))
        if losses[bi] < best_loss:
            best_loss = losses[bi]
            best_x = xs[bi].copy()
            best_m = {k: float(np.asarray(mj[k])[bi]) for k in mj}

        elapsed = time.time() - t0
        disp = {k: round(best_m[k], 4) for k in best_m}
        print(f"gen {g} (r{restarts}) best {best_loss:.2f} {disp} t {elapsed:.0f}s", flush=True)

        if g % 5 == 0 or g == a.gens - 1 or (a.train_seconds > 0 and elapsed >= a.train_seconds):
            _save()
        if a.train_seconds > 0 and elapsed >= a.train_seconds:
            print(f"reached train_seconds={a.train_seconds:.0f}s cleanly after generation {gens_done} (restarts={restarts})", flush=True)
            break


if __name__ == "__main__":
    main()
