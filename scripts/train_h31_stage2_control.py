"""Phase B (Stage 2) GPU-batched CMA-ES trainer: warm-started H1.2 Start -> Sustain -> Stop -> Restart worm.

Warm-starts directly from a Phase A multi-cycle swimming checkpoint (--init-from) while keeping ALL 194
H3.1 CORE single-cell parameters, all 2,921 Fenyves signed edges, anatomical masks/NMJ signs, bias_pA=0,
and SI Lighthill liquid body mechanics 100% frozen.

Supports two parallel H1.2 control experiments across the two A100 GPUs:
  - ``sensory`` (pure chemosensory H1.2, injected_current = 0 pA):
      Trial A (24 s): quiet 0-3 s -> diacetyl 5 uM ON 3-11 s (start & sustain) ->
                      NaCl 100 mM stop 11-14 s + rest 14-16 s (stop & quiet rest) ->
                      diacetyl 5 uM ON 16-24 s (restart & sustain).
      Trial B (24 s): no-cue negative control 0-24 s (must stay quiet).
  - ``command`` (command-gated H1.2 + high-speed gait, AVB/RIB DC step schedule):
      Trial A (24 s): 0 pA 0-3 s -> AVB/RIB ON 3-11 s -> 0 pA 11-16 s -> AVB/RIB ON 16-24 s.
      Trial B (24 s): 0 pA negative control 0-24 s (must stay quiet).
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
from r_elegans.body.embodied_sensory import ChemicalBathSchedule
from r_elegans.body.h31_worm import (
    WormStaticAssets,
    build_worm_static_assets,
    circuit_priors,
    decode_circuit_z,
    rollout_h31_worm,
)
from r_elegans.brain.conductance_network_h31 import H31NetworkConfig, build_h31_network_from_core_sample
from train_h31_paired_onoff import locked_window_swim_loss
from train_h31_swim_stage1b import make_drive_current, make_neutral_world, save_atomic, window_wave_metrics


def make_sensory_h12_worlds(varied: bool = False) -> tuple[ChemicalBathSchedule, ChemicalBathSchedule]:
    """24 s paired H1.2 sensory protocol (nominal or unseen varied cue timing)."""

    if not varied:
        times = [0.0, 3.0, 11.0, 14.0, 16.0]
    else:
        times = [0.0, 2.0, 8.5, 11.5, 14.0]
    world_a = ChemicalBathSchedule(
        times_s=jnp.array(times, dtype=jnp.float64),
        concentration_um=jnp.array(
            [
                [0.0, 0.0, 50000.0],
                [5.0, 0.0, 50000.0],
                [0.0, 0.0, 100000.0],
                [0.0, 0.0, 50000.0],
                [5.0, 0.0, 50000.0],
            ],
            dtype=jnp.float64,
        ),
    )
    world_b = ChemicalBathSchedule(
        times_s=jnp.array([0.0, 24.0], dtype=jnp.float64),
        concentration_um=jnp.array([[0.0, 0.0, 50000.0], [0.0, 0.0, 50000.0]], dtype=jnp.float64),
    )
    return world_a, world_b


def make_command_schedule(
    assets: WormStaticAssets,
    drive_mode: str,
    avb_pA: float,
    rib_pA: float,
    n_chunks: int,
    sample_dt: float,
    varied: bool = False,
) -> tuple[jnp.ndarray, jnp.ndarray]:
    """Build [n_chunks, 302] Trial A (ON/OFF/ON) and Trial B (0 pA) command schedules."""

    t_chunk = np.arange(n_chunks, dtype=np.float64) * sample_dt
    if not varied:
        on_mask = ((t_chunk >= 3.0) & (t_chunk < 11.0)) | (t_chunk >= 16.0)
    else:
        on_mask = ((t_chunk >= 2.0) & (t_chunk < 8.5)) | (t_chunk >= 14.0)
    base_vec = np.asarray(make_drive_current(assets, drive_mode, avb_pA, rib_pA))
    sched_a = jnp.asarray(on_mask[:, None].astype(np.float64) * base_vec[None, :], dtype=jnp.float64)
    sched_b = jnp.zeros((n_chunks, 302), dtype=jnp.float64)
    return sched_a, sched_b


def score_stage2_jax(
    z: jnp.ndarray,
    assets: WormStaticAssets,
    priors,
    world_a: ChemicalBathSchedule,
    world_b: ChemicalBathSchedule,
    sched_a: jnp.ndarray | None,
    sched_b: jnp.ndarray | None,
    *,
    dt_s: float = 0.004,
    n_steps: int = 6000,
    brain_substeps: int = 20,
    stride: int = 5,
):
    """Score one circuit vector z [63] on paired 24 s H1.2 Trial A + Trial B."""

    vals = decode_circuit_z(z, priors)
    ang_a, pos_a, head_a, cv_a, hv_a, dv_a = rollout_h31_worm(
        vals, assets, world_a, dt_s=dt_s, n_steps=n_steps, brain_substeps=brain_substeps,
        injected_schedule_pA=sched_a, stride=stride, return_diagnostics=True,
    )
    ang_b, pos_b, head_b, cv_b, hv_b, dv_b = rollout_h31_worm(
        vals, assets, world_b, dt_s=dt_s, n_steps=n_steps, brain_substeps=brain_substeps,
        injected_schedule_pA=sched_b, stride=stride, return_diagnostics=True,
    )
    sample_dt = dt_s * stride
    ix = lambda s: int(round(s / sample_dt))
    m_rest0 = window_wave_metrics(ang_a, pos_a, head_a, cv_a, hv_a, dv_a, ix(1.0), ix(3.0), sample_dt)
    m_swim1 = window_wave_metrics(ang_a, pos_a, head_a, cv_a, hv_a, dv_a, ix(4.5), ix(11.0), sample_dt)
    m_stop = window_wave_metrics(ang_a, pos_a, head_a, cv_a, hv_a, dv_a, ix(13.5), ix(16.0), sample_dt)
    m_swim2 = window_wave_metrics(ang_a, pos_a, head_a, cv_a, hv_a, dv_a, ix(17.5), ix(24.0), sample_dt)
    m_nocue = window_wave_metrics(ang_b, pos_b, head_b, cv_b, hv_b, dv_b, ix(3.0), ix(24.0), sample_dt)

    # Smoothly bounded (Huberized) quiet penalty so sculpting rest/stop never traps CMA-ES in a dead-worm basin
    def _quiet_pen(m):
        r_ex = jnp.maximum(0.0, m["max_rng"] - 0.008) / 0.03
        v_ex = jnp.maximum(0.0, jnp.abs(m["fwd_bl_s"]) - 0.008) / 0.03
        # Smooth saturation above ~4x scale prevents blowing up past swim_loss while preserving strong gradient down to 0
        return 12.0 * jnp.tanh((r_ex * r_ex) / 12.0) + 12.0 * jnp.tanh((v_ex * v_ex) / 12.0)

    quiet_loss = 0.8 * _quiet_pen(m_rest0) + 1.4 * _quiet_pen(m_stop) + 1.2 * _quiet_pen(m_nocue)
    swim_loss = locked_window_swim_loss(m_swim1, 6.5, target_fwd=0.25) + locked_window_swim_loss(m_swim2, 6.5, target_fwd=0.25)
    prior_pen = 0.01 * 0.5 * jnp.sum(z * z)
    total = quiet_loss + swim_loss + prior_pen

    finite_ok = jnp.isfinite(total) & jnp.all(jnp.isfinite(ang_a)) & jnp.all(jnp.isfinite(ang_b))
    total = jnp.where(finite_ok, total, 1e5)

    def _active_ok(m):
        lock_err = jnp.maximum(jnp.abs(m["head_cyc"] - m["mid_cyc"]), jnp.abs(m["mid_cyc"] - m["tail_cyc"]))
        return (
            (m["min_reg_rng"] >= 0.08)
            & (m["min_cyc"] >= 4.0)
            & (m["head_cyc"] <= 18.0)
            & (m["tail_cyc"] <= 18.0)
            & (lock_err <= 4.0)
            & (m["max_rng"] <= 1.60)
            & (m["dom_freq"] >= 0.8)
            & (m["dom_freq"] <= 2.5)
            & (m["band_frac"] >= 0.35)
            & (m["fwd_bl_s"] >= 0.05)
        )

    passed = (
        finite_ok
        & (m_rest0["max_rng"] < 0.02)
        & (m_stop["max_rng"] < 0.02)
        & (m_nocue["max_rng"] < 0.02)
        & _active_ok(m_swim1)
        & _active_ok(m_swim2)
    )
    out = {
        "loss": total,
        "passed": passed.astype(jnp.float64),
        "quiet_loss": quiet_loss,
        "swim_loss": swim_loss,
        "rest0_rng": m_rest0["max_rng"],
        "stop_rng": m_stop["max_rng"],
        "nocue_rng": m_nocue["max_rng"],
        "swim1_min_rng": m_swim1["min_reg_rng"],
        "swim1_cyc": m_swim1["min_cyc"],
        "swim1_wave": m_swim1["wave_fwd"],
        "swim1_fwd": m_swim1["fwd_bl_s"],
        "swim1_freq": m_swim1["dom_freq"],
        "swim1_band": m_swim1["band_frac"],
        "swim2_min_rng": m_swim2["min_reg_rng"],
        "swim2_cyc": m_swim2["min_cyc"],
        "swim2_fwd": m_swim2["fwd_bl_s"],
        "prior_pen": prior_pen,
    }
    return total, out


def main() -> None:
    import cma

    ap = argparse.ArgumentParser()
    ap.add_argument("--init-from", required=True, help="Phase A checkpoint JSON to warm-start from")
    ap.add_argument("--control-mode", choices=("sensory", "command"), required=True)
    ap.add_argument("--popsize", type=int, default=128)
    ap.add_argument("--gens", type=int, default=20000)
    ap.add_argument("--train-seconds", type=float, default=14400.0)
    ap.add_argument("--sigma0", type=float, default=0.45)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--dt-s", type=float, default=0.004)
    ap.add_argument("--n-steps", type=int, default=6000)
    ap.add_argument("--brain-substeps", type=int, default=20)
    ap.add_argument("--stride", type=int, default=5)
    ap.add_argument("--keep", type=int, default=50)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    os.makedirs(a.out, exist_ok=True)
    d_init = json.load(open(a.init_from))
    x0 = np.asarray(d_init["candidates"][0]["z"], dtype=np.float64)
    core_fit = d_init["core_fit"]
    core_index = int(d_init.get("core_index", 0))
    drive_mode = d_init.get("drive_mode", "avb_rib")
    avb_pA = float(d_init.get("avb_pA", 10.0))
    rib_pA = float(d_init.get("rib_pA", 5.0))

    d_core = json.load(open(core_fit))
    sample = sample_from_fit(d_core, core_index)
    base_net, bridge_meta = build_h31_network_from_core_sample(sample, H31NetworkConfig())
    assets = build_worm_static_assets(base_net)
    priors = circuit_priors()
    assert len(x0) == len(priors)

    sample_dt = a.dt_s * a.stride
    n_chunks = a.n_steps // a.stride
    if a.control_mode == "sensory":
        world_a, world_b = make_sensory_h12_worlds(varied=False)
        sched_a, sched_b = None, None
    else:
        world_a = make_neutral_world()
        world_b = make_neutral_world()
        sched_a, sched_b = make_command_schedule(assets, drive_mode, avb_pA, rib_pA, n_chunks, sample_dt, varied=False)

    print(
        f"Phase B (Stage 2) H1.2 control trainer | mode={a.control_mode} | device={jax.devices()[0]} | "
        f"init={a.init_from} | drive={drive_mode} | {len(priors)} free circuit params | "
        f"popsize={a.popsize} steps={a.n_steps} train_s={a.train_seconds:.0f}",
        flush=True,
    )

    @jax.jit
    def eval_batch(z_batch: jnp.ndarray):
        return jax.vmap(
            lambda z: score_stage2_jax(
                z, assets, priors, world_a, world_b, sched_a, sched_b,
                dt_s=a.dt_s, n_steps=a.n_steps, brain_substeps=a.brain_substeps, stride=a.stride,
            )
        )(z_batch)

    t0 = time.time()
    x0_batch = jnp.broadcast_to(jnp.asarray(x0, dtype=jnp.float64)[None, :], (a.popsize, len(priors)))
    l0_b, m0_b = eval_batch(x0_batch)
    jax.block_until_ready(l0_b)
    m0 = {k: round(float(np.asarray(m0_b[k])[0]), 4) for k in ("loss", "passed", "rest0_rng", "stop_rng", "nocue_rng", "swim1_cyc", "swim1_fwd", "swim2_cyc", "swim2_fwd")}
    print(f"JIT compiled in {time.time() - t0:.1f}s | warm-start x0 baseline: {m0}", flush=True)

    rng = np.random.default_rng(a.seed)
    restarts = 0
    best_pool: list[tuple[float, list[float], dict[str, float]]] = [
        (float(np.asarray(l0_b)[0]), [float(v) for v in x0], {k: float(np.asarray(m0_b[k])[0]) for k in m0_b})
    ]
    out_path = os.path.join(a.out, f"phaseB_{a.control_mode}_seed{a.seed}.json")

    def _new_es(center, sigma, s_idx):
        return cma.CMAEvolutionStrategy(
            center,
            sigma,
            {
                "popsize": a.popsize,
                "seed": a.seed + 10007 * s_idx,
                "bounds": [-3.5, 3.5],
                "verb_disp": 0,
                "verb_log": 0,
            },
        )

    es = _new_es(x0, a.sigma0, 0)
    gens_done = 0

    for g in range(a.gens):
        if es.stop():
            restarts += 1
            best_z = np.asarray(best_pool[0][1], dtype=np.float64)
            center = np.clip(best_z + rng.normal(0.0, 0.35, size=len(priors)), -3.0, 3.0)
            es = _new_es(center, a.sigma0, restarts)
            print(f"gen {g}: CMA-ES warm restart #{restarts}", flush=True)

        xs = es.ask()
        losses_j, metrics_j = eval_batch(jnp.asarray(xs, dtype=jnp.float64))
        losses = [float(v) for v in np.asarray(losses_j)]
        metrics_np = {k: np.asarray(v) for k, v in metrics_j.items()}
        es.tell(xs, losses)
        gens_done = g + 1

        for i, (z, loss) in enumerate(zip(xs, losses)):
            m_i = {k: float(metrics_np[k][i]) for k in metrics_np}
            best_pool.append((loss, [float(v) for v in z], m_i))
        best_pool.sort(key=lambda r: r[0])
        best_pool = best_pool[: a.keep]

        b_loss, _, b_m = best_pool[0]
        elapsed = time.time() - t0
        disp = {
            k: round(b_m[k], 4)
            for k in (
                "loss", "passed", "rest0_rng", "stop_rng", "nocue_rng",
                "swim1_min_rng", "swim1_cyc", "swim1_fwd", "swim1_freq",
                "swim2_min_rng", "swim2_cyc", "swim2_fwd",
            )
        }
        print(f"gen {g} (r{restarts}) best {b_loss:.2f} {disp} t {elapsed:.0f}s", flush=True)

        if g % 5 == 0 or g == a.gens - 1 or (a.train_seconds > 0 and elapsed >= a.train_seconds):
            payload = {
                "stage": "H3.1_phaseB_h12_control",
                "control_mode": a.control_mode,
                "init_from": a.init_from,
                "drive_mode": drive_mode,
                "avb_pA": avb_pA,
                "rib_pA": rib_pA,
                "core_fit": core_fit,
                "core_index": core_index,
                "bridge_meta": bridge_meta,
                "config": {
                    "dt_s": a.dt_s,
                    "n_steps": a.n_steps,
                    "brain_substeps": a.brain_substeps,
                    "stride": a.stride,
                    "popsize": a.popsize,
                    "seed": a.seed,
                    "train_seconds": a.train_seconds,
                    "sigma0": a.sigma0,
                },
                "priors": [p.__dict__ for p in priors],
                "generations_done": gens_done,
                "restarts_done": restarts,
                "elapsed_s": round(elapsed, 2),
                "candidates": [{"loss": l, "z": z, "metrics": m} for l, z, m in best_pool],
            }
            save_atomic(out_path, payload)

        if a.train_seconds > 0 and elapsed >= a.train_seconds:
            print(f"reached train_seconds={a.train_seconds:.0f}s cleanly after generation {gens_done} (restarts={restarts})", flush=True)
            break


if __name__ == "__main__":
    main()
