from collections import namedtuple
from types import SimpleNamespace

import numpy as np
import pytest

from scripts import crossing_map as cm

DT = cm.DT
MU = -.75
W = 2*np.pi*2.*DT
Brain = namedtuple('Brain', 'voltage_mV')
BrainBody = namedtuple('BrainBody', 'brain')
Toy = namedtuple('Toy', 'brain_body time')
RHO_C = float(np.sqrt(1.5))


def toy_step(state, params, gains):
    import jax.numpy as jnp
    v = state.brain_body.brain.voltage_mV
    rho2 = jnp.sum(v[:2]**2)
    g = 1. + DT*(MU + 2*rho2 - rho2**2)
    c, s = np.cos(W), np.sin(W)
    x = g*(c*v[0] - s*v[1])
    y = g*(s*v[0] + c*v[1])
    new = jnp.concatenate([jnp.stack([x, y]), v[2:]])
    return Toy(BrainBody(Brain(new)), state.time + DT), (jnp.zeros(()), jnp.stack([x]*11), new)


def toy_env():
    import jax
    import jax.numpy as jnp
    jax.config.update('jax_enable_x64', True)
    run = SimpleNamespace(liquid_step=toy_step)
    return dict(make_run=lambda w: run, params0=jnp.zeros(2), gains=np.ones(3))


def toy_rest():
    import jax.numpy as jnp
    return Toy(BrainBody(Brain(jnp.zeros(3))), jnp.asarray(0.))


def test_make_cases_covers_every_neuron_sign_magnitude_and_the_groups_present():
    cases = cm.make_cases(3, ['A', 'B', 'RIS'], magnitudes=(1., 2.), groups={'g': {'A': 1., 'B': -1.}, 'missing': {'ZZZ': 1.}})
    assert len([c for c in cases if c['kind'] == 'neuron']) == 3*2*2 and len([c for c in cases if c['kind'] == 'group']) == 4
    g = [c for c in cases if c['kind'] == 'group' and c['sign'] > 0 and c['mag'] == 2.][0]
    assert list(g['kick']) == [2., -2., 0.]


def test_kicked_batch_shifts_only_the_chosen_voltages():
    b = cm.kicked_batch(toy_rest(), np.array([[1., 0., 0.], [0., -2., 0.]]))
    assert np.allclose(b.brain_body.brain.voltage_mV, [[1., 0., 0.], [0., -2., 0.]]) and b.time.shape == (2,)


def test_crossing_map_finds_the_toy_boundary_for_the_active_neurons_only():
    env = toy_env()
    ref = 2*RHO_C
    cases = cm.make_cases(3, ['A', 'B', 'C'], magnitudes=(.5, 1., 2.), groups={})
    res = cm.run_cases(env, toy_rest(), cases, ref, 30., batch=7)
    table = cm.summarise(cases, res, 'running', magnitudes=(.5, 1., 2.))
    assert table['neuron:A']['threshold'] == {'+': 1., '-': 1.} and table['neuron:B']['threshold'] == {'+': 1., '-': 1.}
    assert table['neuron:C']['threshold'] == {'+': None, '-': None}
    assert [r['name'] for r in cm.ranked(table)][:2] in (['A', 'B'], ['B', 'A']) and cm.ranked(table)[-1]['name'] == 'C'
