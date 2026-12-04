from collections import namedtuple
import json
from types import SimpleNamespace

import numpy as np
import pytest

from scripts import gradient_fit as gf
from scripts import latch_fit as lf

DT = gf.DT
Brain = namedtuple('Brain', 'voltage_mV gates calcium_uM')
BrainBody = namedtuple('BrainBody', 'brain')
Toy = namedtuple('Toy', 'xy brain_body time')
W = 2*np.pi*2.*DT


def make_step(amp):
    import jax.numpy as jnp

    def step(state, params, gains):
        b = state.brain_body.brain
        h = b.gates[0, 1]
        x, y = state.xy[0], state.xy[1]
        rho2 = x**2 + y**2
        t = state.time
        cue = jnp.where((t >= 58.) & (t < 60.), 1., 0.)
        dh = DT*((.3 + .36*jnp.minimum(1., rho2) - h)/1.4 + 5.*params[0]*amp*cue)
        g = 1. + DT*2.*(h - .5)*(1. - rho2)
        c, s = np.cos(W), np.sin(W)
        xn, yn = g*(c*x - s*y), g*(s*x + c*y)
        gates = b.gates.at[0, 1].add(dh)
        new = Toy(jnp.stack([xn, yn]), BrainBody(Brain(jnp.stack([xn, yn]), gates, b.calcium_uM)), t + DT)
        return new, (jnp.zeros(()), jnp.stack([xn]*11), jnp.stack([xn, yn]))
    return step


def toy_env():
    import jax
    import jax.numpy as jnp
    jax.config.update('jax_enable_x64', True)

    def mk(xy, h):
        return Toy(jnp.asarray(xy), BrainBody(Brain(jnp.zeros(2), jnp.zeros((2, 3)).at[0, 1].set(h), jnp.zeros(2))), jnp.asarray(0.))
    rest, run = mk([.01, 0.], .27), mk([1., 0.], .66)
    worlds = {'nominal': SimpleNamespace(liquid_step=make_step(1.), start_state=lambda: rest), 'stop-blocked': SimpleNamespace(liquid_step=make_step(1.), start_state=lambda: run),
              'start-blocked': SimpleNamespace(liquid_step=make_step(0.), start_state=lambda: rest), 'no-cue': SimpleNamespace(liquid_step=make_step(0.), start_state=lambda: run)}
    return dict(make_run=lambda w: worlds[w], run=worlds['no-cue'], params0=jnp.zeros(1), gains=np.ones(3), jspec=SimpleNamespace(size=1), apply=lambda p, vec, spec: p + vec,
                table=[], masks=None, routes={})


def test_gate_loss_kinds():
    import jax.numpy as jnp
    h = jnp.asarray(np.concatenate([np.full(100, .3), np.full(100, .7)]))
    assert float(gf.gate_loss(h, (0, 200), 'floor_mean', .6)) == pytest.approx(.1)
    assert float(gf.gate_loss(h, (0, 200), 'floor_min', .6)) == pytest.approx(.3)
    assert float(gf.gate_loss(h, (0, 200), 'ceil_mean', .4)) == pytest.approx(.1)
    assert float(gf.gate_loss(h, (0, 200), 'ceil_max', .4)) == pytest.approx(.3)
    assert float(gf.gate_loss(h, (100, 200), 'ceil_max', .8)) == 0.


def test_rollout_gate_records_the_requested_gate_at_every_step():
    import jax.numpy as jnp
    env = toy_env()
    state = env['make_run']('no-cue').start_state()
    a, h = gf.rollout_gate(make_step(0.), state, jnp.zeros(1), jnp.ones(3), 2, 0, 1, chunk_length=10)
    assert a.shape == (20, 11) and h.shape == (20,) and abs(float(h[-1]) - .66) < .01


def test_edge_coordinates_keep_only_existing_new_edges():
    chem = np.zeros((4, 4), bool)
    chem[1, 0] = chem[2, 1] = True
    masks = dict(chemical=chem, channels=np.zeros((4, 2), bool) | np.eye(4, 2, dtype=bool))
    out = lf.edge_coordinates(masks, [(1, 0), (2, 1), (3, 0), (1, 0)], list('ABCD'))
    assert [t['label'] for t in out] == ['A->B', 'B->C'] and [t['index'] for t in out] == [2 + 0, 2 + 1]


def test_fit_runs_end_to_end_with_a_gate_problem_and_improves_the_start_part(tmp_path):
    env = toy_env()
    snaps = tmp_path/'snapshots.npz'
    gf.snapshot(env, snaps)
    table = [dict(kind='edge', index=0, bound=1., label='cue->h')]
    problem = lf.make_problem(table, 0)
    problem['probe'] = dict(index=0, column=1)
    out = gf.fit(env, snaps, tmp_path, minutes=10., lr=.3, max_steps=3, validate_every=0, zmax=3., problem=problem, max_step=1.)
    rows = [json.loads(l) for l in (tmp_path/'history.jsonl').read_text().splitlines()]
    assert out['steps'] == 3 and set(rows[0]['parts']) == {'start', 'runh', 'hold', 'stop', 'nocue', 'nocuef'}
    assert rows[0]['parts']['start'] > .2 and rows[0]['accepted'] and rows[-1]['parts']['start'] < rows[0]['parts']['start']
    assert (tmp_path/'ceilings.json').exists() and (tmp_path/'best.npz').exists()
