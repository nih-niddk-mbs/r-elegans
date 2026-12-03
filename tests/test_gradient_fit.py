from collections import namedtuple

import numpy as np
import pytest

from scripts import gradient_fit as gf

State = namedtuple('State', 'x v')


def test_window_slice_indexes_steps_by_their_end_times():
    sl = gf.window_slice(55., 68., 73., 9000)
    assert sl == (6499, 8999) or (sl[1] - sl[0]) == 2500
    t = 55. + (np.arange(9000) + 1)*gf.DT
    assert t[sl[0]] >= 68. - 1e-9 and t[sl[1] - 1] < 73. - 1e-9
    assert gf.window_slice(40., 48., 58., 9000)[1] - gf.window_slice(40., 48., 58., 9000)[0] == 5000


def test_losses_are_zero_when_the_goal_is_met_and_grow_with_the_miss():
    import jax.numpy as jnp
    t = np.arange(1000)
    quiet = jnp.asarray(np.stack([1e-5*np.sin(t/10.)]*11, axis=1))
    loud = jnp.asarray(np.stack([4e-2*np.sin(t/10.)]*11, axis=1))
    sl = (0, 1000)
    assert float(gf.stop_loss(quiet, sl)) == 0. and float(gf.stop_loss(loud, sl)) > 5.
    target = np.full(11, .02)
    assert float(gf.amplitude_loss(loud, sl, target)) == 0. and float(gf.amplitude_loss(quiet, sl, target)) > 5.
    assert np.allclose(gf.targets_from_reference(np.array([.08, .002])), [.04, .003])


def test_adam_minimizes_a_quadratic():
    z, state = np.array([2., -3.]), gf.adam_init(2)
    for _ in range(600):
        z, state = gf.adam_step(z, 2*(z - np.array([.5, 1.])), state, lr=.05)
    assert np.allclose(z, [.5, 1.], atol=.05)


def test_state_roundtrip_and_reference(tmp_path):
    import jax.numpy as jnp
    template = State(jnp.zeros(3), jnp.zeros((2, 2)))
    states = {k: State(jnp.arange(3.) + i, jnp.ones((2, 2))*i) for i, k in enumerate(('n40', 'n55', 'c55'))}
    path = tmp_path/'s.npz'
    gf.save_states(path, states, np.arange(11.))
    loaded, ref = gf.load_states(path, template)
    assert all(np.allclose(loaded[k].x, states[k].x) and np.allclose(loaded[k].v, states[k].v) for k in states) and np.allclose(ref, np.arange(11.))


def toy_step(state, params, gains):
    import jax.numpy as jnp
    x = state.x + .02*state.v
    v = state.v - .02*params[0]**2*x - .002*params[1]*state.v
    return State(x, v), (jnp.zeros(()), jnp.stack([x]*11))


def test_total_loss_gradient_flows_through_every_segment_and_matches_finite_differences():
    import jax
    import jax.numpy as jnp
    jax.config.update('jax_enable_x64', True)
    segments = dict(stop=dict(world='w', start='a', t0=0., t1=.4, window=(.3, .4)),
                    restart=dict(world='w', start='a', t0=0., t1=.4, window=(.3, .4)),
                    blocked=dict(world='w', start='a', t0=0., t1=.4, window=(.3, .4)),
                    nocue=dict(world='w', start='a', t0=0., t1=.4, window=(.3, .4)))
    states = dict(a=State(jnp.asarray(1.), jnp.asarray(0.)))
    total = gf.make_total_loss(dict(w=toy_step), states, jnp.ones(3), jnp.asarray(np.full(11, 2.)), lambda z: 1. + z, segments=segments, chunk_length=10)
    vg = jax.jit(jax.value_and_grad(total, has_aux=True))
    z = jnp.asarray([.3, .6])
    (loss, parts), grad = vg(z)
    assert set(parts) == {'stop', 'restart', 'blocked', 'nocue'} and np.isfinite(float(loss)) and np.all(np.isfinite(np.asarray(grad)))
    d = jnp.asarray([.6, .8])
    eps = 1e-5
    fd = (total(z + eps*d)[0] - total(z - eps*d)[0])/(2*eps)
    assert float(jnp.vdot(grad, d)) == pytest.approx(float(fd), rel=1e-4)


def test_start_coordinates_add_only_new_route_edges():
    chan = np.zeros((6, 2), bool)
    chan[:3, 0] = True
    chem = np.zeros((6, 6), bool)
    chem[2, 0] = chem[3, 2] = chem[4, 3] = chem[5, 3] = True
    masks = dict(ids=list('ABCDEF'), chemical=chem, channels=chan)
    routes = dict(RIS=dict(hop1=[[2, 0]], later=[[3, 2], [4, 3]]), RIVR=dict(hop1=[[2, 0]], later=[[3, 2], [5, 3]]), RMDL=None, RMDR=None)
    n_chan = 3
    existing = [dict(index=n_chan + 0, bound=1.)]
    out = gf.start_coordinates(masks, routes, existing, bound=2.)
    assert sorted(t['index'] for t in out) == [n_chan + 1, n_chan + 2, n_chan + 3] and all(t['bound'] == 2. for t in out)
    assert sorted(t['label'] for t in out) == ['start:D->E', 'start:D->F', 'start:C->D'][:0] + sorted(['start:C->D', 'start:D->E', 'start:D->F'])
