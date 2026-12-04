from collections import namedtuple
from types import SimpleNamespace

import numpy as np
import pytest

from scripts import gradient_fit as gf

State = namedtuple('State', 'x v')


def test_constrained_direction_keeps_guard_parts_from_rising_and_leaves_free_directions():
    guards = [np.array([1., 0., 0.]), np.array([1., 1., 0.])]
    d = gf.constrained_direction(np.array([-1., 2., 3.]), guards)
    assert all(g@d <= 1e-9 for g in guards)
    assert np.allclose(gf.constrained_direction(np.array([-1., 0., 3.]), guards), [-1., 0., 3.])
    d3 = gf.constrained_direction(np.array([2., 0., 5.]), guards)
    assert abs(d3[0]) < 1e-9 and d3[2] == pytest.approx(5.)


def test_voltage_loss_is_one_at_the_base_and_zero_at_the_reference():
    import jax.numpy as jnp
    ref = np.array([0., 2., 4.])
    base = np.array([1., 1., 1.])
    scale = float(np.mean((base - ref)**2))
    volt = jnp.asarray(np.tile(base, (10, 1)))
    assert float(gf.voltage_loss(volt, (0, 10), ref, scale)) == pytest.approx(1.)
    assert float(gf.voltage_loss(jnp.asarray(np.tile(ref, (10, 1))), (2, 8), ref, scale)) == pytest.approx(0.)


def toy_step(state, params, gains):
    import jax.numpy as jnp
    x = state.x + .02*state.v
    v = state.v - .02*params[0]**2*x - .002*params[1]*state.v
    return State(x, v), (jnp.zeros(()), jnp.stack([x]*11), jnp.stack([x, v, x*v]))


def toy_env():
    import jax
    import jax.numpy as jnp
    jax.config.update('jax_enable_x64', True)
    start = State(jnp.asarray(1.), jnp.asarray(0.))
    run = SimpleNamespace(liquid_step=toy_step, start_state=lambda: start)
    masks = dict(ids=list('AB'), chemical=np.zeros((2, 2), bool), channels=np.zeros((2, 1), bool))
    return dict(table=[dict(kind='edge', index=0, bound=1., label='a'), dict(kind='edge', index=1, bound=1., label='b')], masks=masks, routes={}, gains=np.ones(3), run=run,
                make_run=lambda world: run, params0=jnp.asarray([1., 1.]), jspec=SimpleNamespace(size=2), apply=lambda p, vec, spec: p + vec)


def test_snapshot_then_fit_run_end_to_end_on_a_toy_environment(tmp_path):
    import json
    env = toy_env()
    snaps = tmp_path/'snapshots.npz'
    info = gf.snapshot(env, snaps)
    assert info['volt_neurons'] == 3 and info['volt_scale'] > 0 and set(info['states']) == {'c57', 'n40', 'n57'}
    assert set(gf.load_extras(snaps)) == {'volt_ref', 'volt_scale'}
    out = gf.fit(env, snaps, tmp_path, minutes=5., lr=.05, max_steps=2, vweight=3.)
    rows = [json.loads(l) for l in (tmp_path/'history.jsonl').read_text().splitlines()]
    assert out['steps'] == 2 and len(rows) == 2
    assert set(rows[0]['parts']) == set(gf.SEGMENTS) | {'restartv'} and rows[0]['guard_slopes'].keys() == set(gf.GUARDS)
    assert all(np.isfinite(r['loss']) for r in rows) and (tmp_path/'ceilings.json').exists() and (tmp_path/'best.npz').exists()
