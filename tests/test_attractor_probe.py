from collections import namedtuple
from types import SimpleNamespace

import numpy as np
import pytest

from scripts import attractor_probe as ap

DT = ap.DT
MU = -.75
W = 2*np.pi*2.*DT
Toy = namedtuple('Toy', 'x y time')
RHO_C = float(np.sqrt(1.5))


def toy_step(state, params, gains):
    import jax.numpy as jnp
    rho2 = state.x**2 + state.y**2
    g = 1. + DT*(MU + 2*rho2 - rho2**2)
    c, s = np.cos(W), np.sin(W)
    x = g*(c*state.x - s*state.y)
    y = g*(s*state.x + c*state.y)
    return Toy(x, y, state.time + DT), (jnp.zeros(()), jnp.stack([x]*11), jnp.stack([x, y, x*y]))


def toy_env():
    import jax
    import jax.numpy as jnp
    jax.config.update('jax_enable_x64', True)
    rest = Toy(jnp.asarray(.1), jnp.asarray(0.), jnp.asarray(0.))
    run = Toy(jnp.asarray(RHO_C), jnp.asarray(0.), jnp.asarray(0.))
    runs = {'start-blocked': SimpleNamespace(liquid_step=toy_step, start_state=lambda: rest), 'no-cue': SimpleNamespace(liquid_step=toy_step, start_state=lambda: run)}
    return dict(make_run=lambda w: runs[w], run=runs['no-cue'], params0=jnp.zeros(2), gains=np.ones(3))


def test_float_split_roundtrip_excludes_time_and_keeps_non_float_leaves():
    import jax.numpy as jnp
    State = namedtuple('State', 'a b time count')
    s = State(jnp.arange(3.), jnp.ones((2, 2)), jnp.asarray(5.), jnp.asarray(7))
    sp = ap.float_split(s)
    x = sp.pack(s)
    assert sp.n == 7 and x.shape == (7,)
    t = sp.unpack(x + 1., s)
    assert np.allclose(t.a, np.arange(3.) + 1.) and np.allclose(t.b, 2.) and float(t.time) == 5. and int(t.count) == 7 and t.count.dtype == s.count.dtype
    assert [n for n, _, _ in sp.segments] == ['.a', '.b']


def test_jacobian_and_mode_table_recover_a_damped_rotation():
    import jax.numpy as jnp
    jax = pytest.importorskip('jax')
    jax.config.update('jax_enable_x64', True)
    a, w = .5, 3.
    c, s = np.cos(w*DT), np.sin(w*DT)
    M = np.exp(-a*DT)*np.array([[c, -s], [s, c]])
    F = lambda x: jnp.asarray(M)@x
    J = ap.jacobian(F, jnp.asarray([.3, -.2]), block=1)
    assert np.allclose(J, M)
    t = ap.mode_table(np.linalg.eigvals(J), DT)
    assert t['leading'][0]['re_per_s'] == pytest.approx(-a, rel=1e-6) and t['leading'][0]['hz'] == pytest.approx(w/(2*np.pi), rel=1e-6) and t['outside'] == 0


def test_matrix_free_leading_spectrum_matches_the_dense_one_on_a_larger_linear_map():
    import jax.numpy as jnp
    jax = pytest.importorskip('jax')
    jax.config.update('jax_enable_x64', True)
    rng = np.random.default_rng(0)
    blocks = []
    mods = np.concatenate([[.995, .99, .98, .97, .96, .95], rng.uniform(.1, .9, 294)])
    for i, r in enumerate(mods[:150]):
        th = rng.uniform(.01, 2.)
        blocks.append(r*np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]]))
    M = np.zeros((300, 300))
    for i, b in enumerate(blocks):
        M[2*i:2*i + 2, 2*i:2*i + 2] = b
    Q, _ = np.linalg.qr(rng.normal(size=(300, 300)))
    A = Q@M@Q.T
    F = lambda x: jnp.asarray(A)@x
    dense = np.sort(np.abs(np.linalg.eigvals(A)))[::-1][:10]
    vals, ok = ap.spectrum(F, jnp.zeros(300), k=10, dense_max=0)
    assert ok and np.allclose(np.sort(np.abs(vals))[::-1], dense, atol=1e-6)


def test_lambda_star_and_classify():
    lams = [0., .1, .2, .3]
    assert ap.lambda_star(lams, ['rest', 'running', 'rest', 'running']) == .3
    assert ap.lambda_star(lams, ['rest', 'running', 'running', 'running']) == .1
    assert ap.lambda_star(lams, ['rest', 'rest', 'rest', 'rest']) is None
    out = ap.classify(np.array([2., 1e-9, .5]), 2.)
    assert list(out) == ['running', 'rest', 'other']


def test_all_stages_recover_the_toy_attractors_and_the_basin_boundary(tmp_path):
    import json
    env = toy_env()
    ap.persist(env, tmp_path, 20.)
    p = json.loads((tmp_path/'persist.json').read_text())
    assert p['rest'][-1]['ptp_max_rad'] < 1e-4 and p['running'][-1]['ptp_max_rad'] == pytest.approx(2*RHO_C, rel=1e-3) and p['running'][-1]['hz'] == pytest.approx(2., abs=.02)
    f = ap.fixed(env, tmp_path)
    lead = f['modes']['leading'][0]
    assert f['dimension'] == 2 and lead['re_per_s'] == pytest.approx(MU, rel=1e-3) and lead['hz'] == pytest.approx(2., rel=1e-3) and f['residual_max'] < 1e-9
    c = ap.cycle(env, tmp_path)
    assert c['period_steps'] == 250 and c['frequency_hz'] == pytest.approx(2., abs=.02)
    fl = c['floquet']['250']
    assert fl['closest_to_one'][0]['distance'] < 1e-5
    others = sorted(r['abs'] for r in fl['leading'])
    assert others[0] == pytest.approx(.994**250, abs=.01) and fl['outside_unit_circle_excluding_phase'] == 0
    b = ap.basin(env, tmp_path, 30.)
    assert all(v['lambda_star'] == .6 for v in b['axis'].values())
    assert b['random']['around_running@0.01'] == dict(running=8, rest=0, other=0) and b['random']['around_rest@0.01'] == dict(running=0, rest=8, other=0)


def test_phases_only_stage_lets_the_basin_scan_run_without_the_floquet_stage(tmp_path):
    env = toy_env()
    ap.persist(env, tmp_path, 20.)
    out = ap.cycle(env, tmp_path, floquet=False)
    assert out['floquet'] == {} and (tmp_path/'phases.json').exists() and not (tmp_path/'cycle.json').exists() and (tmp_path/'cycle_phases.npz').exists()
    b = ap.basin(env, tmp_path, 30.)
    assert all(v['lambda_star'] == .6 for v in b['axis'].values())
