import numpy as np
import pytest

from scripts import benchmark_gpu_gradient as gg


def toy_step(state, params, gains):
    import jax.numpy as jnp
    new = state*(1. - .01*params[0]) + .001*params[1]*jnp.sin(7.*state)
    return new, (jnp.zeros(()), jnp.stack([new[0]]*11))


def test_segment_loss_gradient_matches_finite_differences_through_checkpointed_chunks():
    import jax
    import jax.numpy as jnp
    jax.config.update('jax_enable_x64', True)
    loss = gg.segment_loss(toy_step, jnp.asarray([1., .5]), jnp.ones(3), n_chunks=4, window_steps=20, to_params=lambda theta: theta, chunk_length=10)
    vg = jax.jit(jax.value_and_grad(loss))
    theta = jnp.asarray([.3, 1.2])
    direction = jnp.asarray([.6, .8])
    check = gg.directional_check(vg, theta, direction, eps=1e-5)
    assert check['finite'] and check['grad_norm'] > 0
    assert check['analytic'] == pytest.approx(check['finite_difference'], rel=1e-5)


def test_batched_value_and_grad_matches_single_candidates():
    import jax
    import jax.numpy as jnp
    jax.config.update('jax_enable_x64', True)
    loss = gg.segment_loss(toy_step, jnp.asarray([1., .5]), jnp.ones(3), n_chunks=3, window_steps=10, to_params=lambda theta: theta, chunk_length=10)
    thetas = jnp.asarray([[.1, 1.], [.5, 2.], [.9, .3]])
    values, grads = jax.jit(jax.vmap(jax.value_and_grad(loss)))(thetas)
    for i in range(3):
        v, g = jax.value_and_grad(loss)(thetas[i])
        assert np.allclose(values[i], v) and np.allclose(grads[i], g)
