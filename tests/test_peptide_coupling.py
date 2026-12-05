from types import SimpleNamespace
from typing import NamedTuple

import numpy as np
import pytest

jax = pytest.importorskip('jax')
import jax.numpy as jnp

from r_elegans.body.embodied_sensory import EmbodiedSensoryState, PeptideSensoryState
from r_elegans.brain import peptide_coupling as pc


def coupling(g=.5, tau=2.):
    ids = ['A', 'B', 'C', 'D']
    return pc.build_coupling(ids, np.array([0., 0., 0., 0.]), np.array([1., 1., 1., 1.]), ['A', 'B'], ['C', 'D'], g, tau, -85.)


def test_unset_level_takes_the_release_and_a_set_level_is_kept():
    c = coupling()
    v = jnp.array([0., 100., 0., 0.])
    assert np.allclose(pc.current_level(jnp.array([-1., -1.]), v, c), [.5, 1.], atol=1e-6)
    assert np.allclose(pc.current_level(jnp.array([.2, .3]), v, c), [.2, .3])


def test_membrane_input_puts_the_summed_level_on_receivers_only():
    c = coupling(g=.5)
    m = pc.membrane_input(jnp.array([.2, .6]), c)
    assert np.allclose(m.conductance_nS, [0, 0, .4, .4]) and np.allclose(m.weighted_reversal_pA, [0, 0, -34., -34.])


def test_advance_level_relaxes_to_the_release_with_the_time_constant():
    c = coupling(tau=2.)
    v = jnp.array([100., 100., 0., 0.])
    level = jnp.array([0., 0.])
    for _ in range(10):
        level = pc.advance_level(level, v, c, .2)
    assert np.allclose(level, 1. - np.exp(-2./2.), atol=1e-6)


def test_attach_peptide_adds_an_unset_level_once_and_preserves_the_other_leaves():
    class Brain(NamedTuple):
        voltage_mV: object

    class BrainBody(NamedTuple):
        brain: object

    class State(NamedTuple):
        brain_body: object
        sensory: object

    s = State(BrainBody(Brain(jnp.zeros(4))), EmbodiedSensoryState(jnp.ones(3), jnp.zeros(3), jnp.zeros(11)))
    out = pc.attach_peptide(s, coupling())
    assert isinstance(out.sensory, PeptideSensoryState) and np.allclose(out.sensory.peptide, [-1., -1.])
    assert out.sensory.receptor is s.sensory.receptor
    assert pc.attach_peptide(out, coupling()) is out
    assert len(jax.tree_util.tree_leaves(out)) == len(jax.tree_util.tree_leaves(s)) + 1


def test_embodied_step_adds_the_peptide_conductance_and_updates_the_level(monkeypatch):
    import r_elegans.body.closed_loop as loop
    from r_elegans.brain.conductance_network import MembraneConductanceInput
    c = coupling(g=.5, tau=2.)
    brain = SimpleNamespace(voltage_mV=jnp.array([100., 0., -60., -60.]))
    sensory_in = PeptideSensoryState(jnp.ones(3), jnp.zeros(3), jnp.zeros(11), jnp.array([-1., -1.]))
    state = SimpleNamespace(sensory=sensory_in, brain_body=SimpleNamespace(brain=brain, body='body'))
    sensed = MembraneConductanceInput(jnp.array([.1, .1, .1, .1]), jnp.zeros(4))
    seen = []
    monkeypatch.setattr(loop, 'transduce_sensory_signals', lambda *a, **k: (sensory_in, sensed, 'observation'))
    monkeypatch.setattr(loop, 'advance_network', lambda *a, **k: (seen.append(k['membrane_input']), brain)[1])
    monkeypatch.setattr(loop, 'channel_muscle_activations', lambda *a: 'nmj')
    out = loop.embodied_neural_step(state, None, None, None, None, None, None, None, None, .2, 20, peptide=c)
    level0 = np.array([1., .5])  # release of the senders at the first step
    np.testing.assert_allclose(seen[0].conductance_nS, [.1, .1, .1 + .5*level0.sum(), .1 + .5*level0.sum()], atol=1e-6)
    np.testing.assert_allclose(out[1].peptide, level0, atol=1e-6)  # unchanged voltage keeps the level at the release
    assert out[1].peptide.shape == (2,)
