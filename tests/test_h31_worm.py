import sys
from pathlib import Path

import numpy as np
import pytest

jnp = pytest.importorskip("jax.numpy")

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))


def test_h31_bridge_v2_interneuron_split_and_per_cell_release_threshold():
    import fit_core_h31 as fc
    from r_elegans.brain.conductance_network import MembraneConductanceInput
    from r_elegans.brain.conductance_network_h31 import (
        H31NetworkConfig,
        advance_h31_network,
        build_h31_network_from_core_sample,
        initial_h31_network_state,
    )

    pri, _ = fc.build("CORE")
    base = {p.name: p.center for p in pri}
    cfg = H31NetworkConfig()
    net, meta = build_h31_network_from_core_sample(base, cfg)
    # Only the depolarized premotor/reverse hub (AVA/AVE/AVD/PVC/RIM = 10 cells) uses AVA archetype
    assert meta["archetype_counts"]["AVA"] == 10
    assert meta["bias_pA"] == 0.0
    # Per-presynaptic release thresholds are anchored to isolated rest + offset
    diff = np.asarray(net.release_threshold_mV) - np.asarray(net.initial_voltage_mV)
    assert np.allclose(diff, cfg.release_offset_mV, atol=1e-6)

    # MembraneConductanceInput depolarizes target neuron cleanly
    st0 = initial_h31_network_state(net, cfg)
    st_zero = advance_h31_network(st0, net, 0.004, 10, cfg)
    g_in = jnp.zeros((302,), dtype=jnp.float64).at[0].set(0.5)
    mem = MembraneConductanceInput(g_in, jnp.zeros((302,), dtype=jnp.float64))  # E = 0 mV excitatory
    st_dep = advance_h31_network(st0, net, 0.004, 10, cfg, membrane_input=mem)
    assert float(np.asarray(st_dep.voltage_mV)[0] - np.asarray(st_zero.voltage_mV)[0]) > 1.0


def test_h31_worm_circuit_priors_and_closed_loop_controls():
    import fit_core_h31 as fc
    from train_h31_worm import make_trial_worlds
    from r_elegans.body.h31_worm import (
        build_worm_static_assets,
        circuit_priors,
        decode_circuit_z,
        rollout_h31_worm,
    )
    from r_elegans.brain.conductance_network_h31 import H31NetworkConfig, build_h31_network_from_core_sample

    priors = circuit_priors()
    assert len(priors) == 42
    assert not any(p.kind == "fixed" for p in priors)

    c_pri, _ = fc.build("CORE")
    base_core = {p.name: p.center for p in c_pri}
    base_net, _ = build_h31_network_from_core_sample(base_core, H31NetworkConfig())
    assets = build_worm_static_assets(base_net)
    vals = decode_circuit_z(jnp.zeros((42,), dtype=jnp.float64), priors)
    world_a, world_b = make_trial_worlds()

    # Short 0.08 s rollout (20 steps of 4 ms, stride 5 -> 4 samples) checks finiteness and controls
    ang_a, pos_a, head_a = rollout_h31_worm(vals, assets, world_a, dt_s=0.004, n_steps=20, brain_substeps=10, stride=5)
    assert ang_a.shape == (4, 11) and pos_a.shape == (4, 2) and head_a.shape == (4,)
    assert np.isfinite(np.asarray(ang_a)).all() and np.isfinite(np.asarray(pos_a)).all()

    # Sensory-blocked Trial A must match Trial B identically when chemical gain is zeroed
    ang_sb, _, _ = rollout_h31_worm(vals, assets, world_a, dt_s=0.004, n_steps=20, brain_substeps=10, stride=5, zero_chemical=True)
    ang_b, _, _ = rollout_h31_worm(vals, assets, world_b, dt_s=0.004, n_steps=20, brain_substeps=10, stride=5, zero_chemical=True)
    assert np.allclose(np.asarray(ang_sb), np.asarray(ang_b), atol=1e-12)

    # Held-voltage control remains finite and passive
    ang_hv, _, _ = rollout_h31_worm(vals, assets, world_a, dt_s=0.004, n_steps=20, brain_substeps=10, stride=5, hold_voltage=True)
    assert np.isfinite(np.asarray(ang_hv)).all()

    # Batched jax.vmap over 2 candidates matches train_h31_worm GPU evaluation path
    import jax

    zs = jnp.stack([jnp.zeros((42,), dtype=jnp.float64), jnp.full((42,), 0.1, dtype=jnp.float64)], axis=0)
    batched = jax.jit(jax.vmap(lambda z: rollout_h31_worm(decode_circuit_z(z, priors), assets, world_a, dt_s=0.004, n_steps=20, brain_substeps=10, stride=5)))
    b_ang, b_pos, b_head = batched(zs)
    assert b_ang.shape == (2, 4, 11) and np.isfinite(np.asarray(b_ang)).all()



def test_h31_bridge_v3_defaults_and_stage1_evoked_swim_scoring():
    import jax
    import fit_core_h31 as fc
    from train_h31_swim_stage1 import make_avb_current, make_neutral_world, score_stage1_jax
    from r_elegans.body.h31_worm import build_worm_static_assets, circuit_priors
    from r_elegans.brain.conductance_network_h31 import H31NetworkConfig, build_h31_network_from_core_sample

    cfg = H31NetworkConfig()
    assert cfg.chemical_unit_nS == 0.035
    assert cfg.gap_unit_nS == 0.012
    assert cfg.release_offset_mV == 20.0
    assert cfg.release_slope_mV == 4.0

    c_pri, _ = fc.build("CORE")
    base_core = {p.name: p.center for p in c_pri}
    base_net, meta = build_h31_network_from_core_sample(base_core, cfg)
    assert meta["chemical_unit_nS"] == 0.035 and meta["gap_unit_nS"] == 0.012
    assets = build_worm_static_assets(base_net)
    assert assets.avb_indices.shape == (2,)
    assert assets.cord_bd_indices.shape == (37,)

    priors = circuit_priors()
    world = make_neutral_world()
    avb_cur = make_avb_current(assets, 10.0)
    # Compare AVB 10 pA vs 0 pA control on a 2.4 s micro-rollout (n_steps=600, stride=5 -> 120 samples, i0=100 -> 20 samples)
    zs = jnp.stack([jnp.zeros((42,), dtype=jnp.float64), jnp.full((42,), 0.15, dtype=jnp.float64)], axis=0)
    batched_10 = jax.jit(
        jax.vmap(
            lambda z: score_stage1_jax(
                z, assets, priors, world, avb_cur, dt_s=0.004, n_steps=600, brain_substeps=10, stride=5
            )
        )
    )
    losses, metrics = batched_10(zs)
    assert losses.shape == (2,) and np.isfinite(np.asarray(losses)).all()
    _, m0 = jax.jit(
        lambda z: score_stage1_jax(
            z, assets, priors, world, make_avb_current(assets, 0.0), dt_s=0.004, n_steps=600, brain_substeps=10, stride=5
        )
    )(zs[0])
    # AVB 10 pA depolarizes the ventral-cord forward motor neurons relative to 0 pA control
    assert float(np.asarray(metrics["cord_dv_mV"])[0]) > float(np.asarray(m0["cord_dv_mV"])) + 0.2
