from collections import namedtuple
from types import SimpleNamespace

import numpy as np
import pytest

from scripts import attractor_probe as ap
from scripts import boundary_dissection as bd
from scripts import gradient_fit as gf
from scripts import state_difference as sd

DT = bd.DT
Toy = namedtuple('Toy', 'xy z time')
W = 2*np.pi*2.*DT
RHO_C = float(np.sqrt(1.5))


def toy_step(state, params, gains):
    import jax.numpy as jnp
    x, y = state.xy[0], state.xy[1]
    rho2 = x**2 + y**2
    mu = -.75 + .5*state.z[0]
    g = 1. + DT*(mu + 2*rho2 - rho2**2)
    c, s = np.cos(W), np.sin(W)
    xn = g*(c*x - s*y)
    yn = g*(s*x + c*y)
    zn = state.z + DT*4.*(-state.z + rho2/1.5)
    return Toy(jnp.stack([xn, yn]), zn, state.time + DT), (jnp.zeros(()), jnp.stack([xn]*11), jnp.concatenate([jnp.stack([xn, yn]), zn]))


def toy_setup():
    import jax
    import jax.numpy as jnp
    jax.config.update('jax_enable_x64', True)
    rest = Toy(jnp.zeros(2), jnp.zeros(1), jnp.asarray(0.))
    run = SimpleNamespace(liquid_step=toy_step, start_state=lambda: rest)
    env = dict(make_run=lambda w: run, params0=jnp.zeros(2), gains=np.ones(3))
    phases = [Toy(jnp.asarray([RHO_C*np.cos(t), RHO_C*np.sin(t)]), jnp.ones(1), jnp.asarray(0.)) for t in 2*np.pi*np.arange(8)/8]
    split = ap.float_split(rest)
    R = np.asarray(split.pack(rest))
    Cs = [np.asarray(split.pack(p)) for p in phases]
    return env, rest, split, R, Cs


def test_decomposition_finds_that_the_toy_boundary_is_an_oscillation_amplitude_gate():
    env, rest, split, R, Cs = toy_setup()
    X, labels = bd.decomposition_starts(R, Cs)
    out, _ = bd.run_starts(env, rest, split, X, 2*RHO_C, 30., batch=100)
    t = bd.decomposition_table(labels, out)
    assert t[0][0] == 0 and t[-1][-1] == 8 and t[0][-1] == 8 and t[-1][0] == 0


def test_transplant_shows_which_leaf_carries_the_oscillation_in_the_toy():
    env, rest, split, R, Cs = toy_setup()
    X, labels = bd.transplant_starts(R, Cs, split.segments)
    out, _ = bd.run_starts(env, rest, split, X, 2*RHO_C, 30., batch=64)
    t = bd.transplant_table(labels, out)
    assert t['.xy'] == dict(to_running=8, to_rest=8) and t['.z'] == dict(to_running=0, to_rest=0) and t['group:non_brain'] == dict(to_running=8, to_rest=8)
    assert 'group:brain' not in t


def test_per_neuron_distance_uses_the_neuron_axis_wherever_it_is():
    d = np.zeros((3, 4))
    d[1, 2] = 5.
    pn = sd.per_neuron(d.ravel(), (3, 4), 3)
    assert list(pn) == [0., 5., 0.]
    assert list(sd.per_neuron(d.ravel(), (3, 4), 4)) == [0., 0., 5., 0.]
    assert sd.per_neuron(np.zeros(5), (5,), 7) is None
