import numpy as np
import pytest

from scripts import benchmark_gpu_rollout as bg


def toy_step(state, params, gains):
    import jax.numpy as jnp
    new = state*(1. - .01*params) + gains[0]*1e-3
    return new, (jnp.zeros(()), jnp.stack([new[0]]*11))


def test_batched_scan_matches_sequential_runs_per_candidate():
    import jax
    import jax.numpy as jnp
    jax.config.update('jax_enable_x64', True)
    chunk = bg.batched_chunk(toy_step, length=10)
    ks = [0., 1., 5.]
    params = jnp.asarray(ks)
    gains = jnp.broadcast_to(jnp.asarray([1., 1., 1.]), (3, 3))
    state = bg.broadcast_tree(jnp.asarray([1., 2.]), 3)
    final, angles = bg.run_batch(chunk, state, params, gains, 3)
    assert angles.shape == (3, 30, 11)
    for i, k in enumerate(ks):
        s = np.array([1., 2.])
        ref = []
        for _ in range(30):
            s = s*(1. - .01*k) + 1e-3
            ref.append(s[0])
        assert np.allclose(np.asarray(angles[i, :, 0]), ref) and np.allclose(np.asarray(final[i]), s)


def test_stack_and_broadcast_trees_keep_structure():
    import jax.numpy as jnp
    tree = dict(a=jnp.ones(3), b=(jnp.zeros(2), jnp.full(4, 2.)))
    stacked = bg.stack_trees([tree, tree, tree])
    assert stacked['a'].shape == (3, 3) and stacked['b'][1].shape == (3, 4)
    assert bg.broadcast_tree(tree, 5)['b'][0].shape == (5, 2)


def test_table_row_reports_candidate_throughput_and_speedup():
    row = bg.table_row(64, wall_s=32., sim_s=10., protocol_s=90.)
    assert row['candidate_sim_s_per_wall_s'] == pytest.approx(20.)
    assert row['candidates_per_hour_at_protocol'] == pytest.approx(800.)
    assert row['speedup_vs_cpu_server_3p5_per_min'] == pytest.approx(800/60/3.5, rel=1e-2)
