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


def test_constrained_direction_is_the_exact_projection_and_stays_a_descent_direction():
    rng = np.random.default_rng(0)
    for _ in range(200):
        g = rng.normal(size=12)
        guards = [rng.normal(size=12) for _ in range(4)]
        d = gf.constrained_direction(-g, guards)
        assert all(h@d <= 1e-9*np.linalg.norm(h)*np.linalg.norm(d) + 1e-12 for h in guards)
        assert -g@d >= -1e-9


def test_gait_frequency_interpolates_zero_crossings_and_is_zero_without_a_cycle():
    import jax.numpy as jnp
    t = (np.arange(5000) + 1)*gf.DT
    angles = jnp.asarray(np.stack([.05*np.sin(2*np.pi*1.93*t + .3), .01*np.sin(2*np.pi*1.93*t)], axis=1))
    assert float(gf.gait_frequency(angles, (0, 5000))) == pytest.approx(1.93, abs=.01)
    assert float(gf.gait_frequency(jnp.zeros((500, 2)) + 1e-3*jnp.arange(500)[:, None], (0, 500))) == 0.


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
    out = gf.fit(env, snaps, tmp_path, minutes=5., lr=.05, max_steps=2, vweight=3., validate_every=0)
    rows = [json.loads(l) for l in (tmp_path/'history.jsonl').read_text().splitlines()]
    assert out['steps'] == 2 and len(rows) == 2
    assert set(rows[0]['parts']) == set(gf.SEGMENTS) | {'restartv', 'nocuef'} and rows[0]['guard_slopes'].keys() == set(gf.GUARDS)
    assert all(np.isfinite(r['loss']) for r in rows) and (tmp_path/'ceilings.json').exists() and (tmp_path/'best.npz').exists()
    assert all(r['direction_max_share'] <= 1. and set(r['part_grad_norms']) >= {'stop', 'restart', 'restartv'} for r in rows)


def fake_report(ok=True, rest=2.7e-4):
    def w(p):
        return dict(window=[0, 1], passed=p, hz=[1.9], amplitudes=[])
    return [dict(candidate=0, protocol='nominal', control_passed=False, rest_range_rad=[rest], windows=[w(ok), w(False), w(False)], latencies=[]),
            dict(candidate=0, protocol='stop-blocked', control_passed=False, rest_range_rad=[.04], windows=[w(ok)]*3, latencies=[]),
            dict(candidate=0, protocol='no-cue', control_passed=False, rest_range_rad=[.04], windows=[w(ok)]*3, latencies=[]),
            dict(candidate=0, protocol='start-blocked', control_passed=False, rest_range_rad=[rest], windows=[w(ok), w(False), w(False)], latencies=[])]


def test_validation_ok_flags_lost_gait_and_deeper_rest_loss_only():
    base = fake_report()
    assert gf.validation_ok(fake_report(), base)[0]
    ok, why = gf.validation_ok(fake_report(ok=False), base)
    assert not ok and any('gait' in s for s in why)
    ok, why = gf.validation_ok(fake_report(rest=3.5e-4), base)
    assert not ok and any('rest range' in s for s in why)
    assert gf.validation_ok(fake_report(rest=2.0e-4), base)[0]


def test_fit_rolls_back_to_the_last_validated_vector_when_validation_fails(tmp_path):
    import json
    env = toy_env()
    snaps = tmp_path/'snapshots.npz'
    gf.snapshot(env, snaps)
    calls = []

    def fake_validate(env_, zs):
        calls.append(len(zs))
        return fake_report(ok=len(calls) == 1)
    out = gf.fit(env, snaps, tmp_path, minutes=5., lr=.05, max_steps=3, validate_every=1, validate_fn=fake_validate)
    rows = [json.loads(l) for l in (tmp_path/'history.jsonl').read_text().splitlines()]
    checks = [r for r in rows if 'validation_ok' in r]
    assert out['validated'] and checks and all(r['rolled_back'] for r in checks)
    with np.load(tmp_path/'best.npz') as f:
        assert np.allclose(f['z'], 1e-6)
    assert (tmp_path/'baseline_validation.json').exists()


def test_anchor_states_follow_the_parameters_and_match_a_direct_rollout():
    import jax.numpy as jnp
    env = toy_env()
    gains = jnp.ones(3)
    chunkers = {w: gf.make_chunker(toy_step, gains) for w in ('nominal', 'no-cue')}
    starts = {w: env['run'].start_state() for w in ('nominal', 'no-cue')}
    a = gf.anchor_states(starts, chunkers, jnp.asarray([1., 1.]))
    b = gf.anchor_states(starts, chunkers, jnp.asarray([1.3, 1.]))
    assert set(a) == {'n40', 'n57', 'c57'} and not np.allclose(a['n40'].x, b['n40'].x, rtol=1e-3, atol=0.)
    s = starts['nominal']
    for _ in range(200*gf.CHUNK):
        s, _o = toy_step(s, jnp.asarray([1., 1.]), gains)
    assert np.allclose(np.asarray(a['n40'].x), np.asarray(s.x), rtol=1e-6, atol=0.)


def test_batched_anchor_matches_the_single_anchor_per_candidate():
    import jax
    import jax.numpy as jnp
    env = toy_env()
    gains = jnp.ones(3)
    starts = {w: env['run'].start_state() for w in ('nominal', 'no-cue')}
    chunkers = {w: gf.make_chunker(toy_step, gains) for w in starts}
    steppers = {w: gf.make_batched_stepper(toy_step, gains) for w in starts}
    P = jnp.asarray([[1., 1.], [1.3, 1.], [.8, 1.2]])
    batched = gf.anchor_states_batched(starts, steppers, P, 3)
    for i in range(3):
        single = gf.anchor_states(starts, chunkers, P[i])
        for k in ('n40', 'n57', 'c57'):
            assert np.allclose(np.asarray(batched[k].x[i]), np.asarray(single[k].x), rtol=1e-6, atol=0.)
    assert not np.allclose(np.asarray(batched['n40'].x[0]), np.asarray(batched['n40'].x[1]), rtol=1e-3, atol=0.)


def test_line_search_respects_the_step_and_drift_caps():
    z = np.zeros(2)
    g = np.array([-1., 0.])
    seen = []

    def evaluate(Z):
        seen.append(np.linalg.norm(Z, axis=1).max())
        return np.zeros(len(Z)) - 1., {'a': np.zeros(len(Z))}
    gf.line_search(evaluate, z, g, 0., scale=10., max_step=.05, zmax=.02)
    assert max(seen) <= .05 + 1e-12
    z2, loss, parts, scale, tried = gf.line_search(evaluate, z, g, 0., scale=10., max_step=.05, zmax=.02)
    assert np.linalg.norm(z2) <= .02 + 1e-12 and all(s <= .05 + 1e-12 for t in tried for s in t['sizes'])
