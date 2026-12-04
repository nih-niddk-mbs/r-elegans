from collections import namedtuple
from types import SimpleNamespace

import numpy as np
import pytest

from scripts import attractor_probe as ap
from scripts import cue_paths as cp
from scripts import gradient_fit as gf

DT = cp.DT
MU = -.75
W = 2*np.pi*2.*DT
Brain = namedtuple('Brain', 'voltage_mV')
BrainBody = namedtuple('BrainBody', 'brain')
Toy = namedtuple('Toy', 'brain_body time')
RHO_C = float(np.sqrt(1.5))


def make_step(amp):
    import jax.numpy as jnp

    def step(state, params, gains):
        v = state.brain_body.brain.voltage_mV
        t = state.time
        rho2 = v[0]**2 + v[1]**2
        g = 1. + DT*(MU + 2*rho2 - rho2**2)
        c, s = np.cos(W), np.sin(W)
        u = jnp.where((t >= 1.) & (t < 3.), amp, 0.)
        th = W*(t/DT)
        x = g*(c*v[0] - s*v[1]) + DT*u*jnp.cos(th)
        y = g*(s*v[0] + c*v[1]) + DT*u*jnp.sin(th)
        z = v[2] + DT*4.*(-v[2] + rho2/1.5)
        new = jnp.stack([x, y, z])
        return Toy(BrainBody(Brain(new)), t + DT), (jnp.zeros(()), jnp.stack([x]*11), new)
    return step


def toy_env():
    import jax
    import jax.numpy as jnp
    jax.config.update('jax_enable_x64', True)
    rest = Toy(BrainBody(Brain(jnp.zeros(3))), jnp.asarray(0.))
    worlds = {'nominal': SimpleNamespace(liquid_step=make_step(1.), start_state=lambda: rest), 'weak': SimpleNamespace(liquid_step=make_step(.3), start_state=lambda: rest),
              'no-cue': SimpleNamespace(liquid_step=make_step(0.), start_state=lambda: rest)}
    return dict(make_run=lambda w: worlds[w], run=worlds['no-cue'], params0=jnp.zeros(2), gains=np.ones(3)), rest


def test_axis_coordinate_and_boundary_lambda():
    R = np.zeros(3)
    Cs = [np.array([1., 0., 1.]), np.array([-1., 0., 1.])]
    c = np.mean(Cs, axis=0)
    assert cp.axis_coordinate(np.array([5., 5., .5]), R, c) == pytest.approx(.5)
    lam = [0., .5, .6, 1.]
    b, per = cp.boundary_lambda(R, Cs, lam, [['rest', 'rest', 'running', 'running']]*2)
    assert b == pytest.approx(.55) and per == pytest.approx([.55, .55])


def test_summarise_reports_extremes_inside_each_window():
    t = np.arange(0., 10., 1.)
    lam = np.array([0, .1, .5, .2, .0, .0, .9, .3, .0, .0])
    s = cp.summarise(t, lam, {'a': (0., 5.), 'b': (5., 10.)})
    assert s['a']['max'] == .5 and s['a']['t_max'] == 2. and s['b']['max'] == .9 and s['b']['min'] == 0.


def test_cue_paths_show_the_strong_cue_crossing_and_the_weak_and_absent_cues_not(tmp_path):
    import json
    env, rest = toy_env()
    import jax.numpy as jnp
    runs = []
    for k in range(ap.PHASES):
        th = 2*np.pi*k/ap.PHASES
        runs.append(Toy(BrainBody(Brain(jnp.asarray([RHO_C*np.cos(th), RHO_C*np.sin(th), 1.]))), jnp.asarray(0.)))
    gf.save_states(tmp_path/'attractor_states.npz', {'rest': rest, 'running': runs[0]}, np.zeros(11))
    gf.save_states(tmp_path/'cycle_phases.npz', {f'ph{k}': runs[k] for k in range(ap.PHASES)}, np.zeros(11))
    outcomes = ['rest' if lam < .55 else 'running' for lam in ap.LAMBDAS]
    (tmp_path/'basin.json').write_text(json.dumps(dict(axis={f'ph{k}': dict(outcomes=outcomes) for k in range(ap.PHASES)})))
    out = cp.run(env, tmp_path, 20., worlds=('nominal', 'weak', 'no-cue'), windows={'all': (0., 20.)})
    assert out['boundary_lambda'] == pytest.approx(.55, abs=.05)
    mx = {w: out['worlds'][w]['summary']['all']['max'] for w in ('nominal', 'weak', 'no-cue')}
    assert mx['nominal'] > .8 and mx['weak'] < .55 and abs(mx['no-cue']) < 1e-9
    assert (tmp_path/'cue_paths.npz').exists() and out['voltage_segment'] is not None
