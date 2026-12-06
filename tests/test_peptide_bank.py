from types import SimpleNamespace
from typing import NamedTuple

import numpy as np
import pytest

jax = pytest.importorskip('jax')
import jax.numpy as jnp

from r_elegans.body.embodied_sensory import EmbodiedSensoryState, PeptideSensoryState
from r_elegans.brain import peptide_bank as pb


IDS = ['A', 'B', 'C', 'D']


def bank():
    groups = [dict(senders=['A', 'B'], receivers=['C'], reversal=0.), dict(senders=['A'], receivers=['C', 'D'], reversal=-85.)]
    return pb.build_bank(IDS, np.zeros(4), np.ones(4), groups, g0=.5, tau0=2.)


def held(level, g=(.5, .2), tau=(2., 2., 3.)):
    return pb.BankState(jnp.asarray(level), jnp.asarray(g), jnp.asarray(tau))


def test_structure_has_one_sender_entry_per_group_member():
    b = bank()
    assert b.entry_group == (0, 0, 1) and b.groups.shape == (2, 3) and b.receivers.shape == (2, 4)
    assert np.allclose(b.groups, [[1, 1, 0], [0, 0, 1]]) and np.allclose(b.receivers, [[0, 0, 1, 0], [0, 0, 1, 1]])


def test_pre_sums_the_group_level_with_the_group_gain_and_reversal_on_its_receivers():
    b = bank()
    v = jnp.array([100., 0., 0., 0.])
    level, m = pb.pre(held([-1., -1., -1.]), v, b)
    assert np.allclose(level, [1., .5, 1.], atol=1e-6)
    # group 0: .5*(1+.5) on C; group 1: .2*1 on C and D, reversal -85
    assert np.allclose(m.conductance_nS, [0, 0, .75 + .2, .2], atol=1e-6)
    assert np.allclose(m.weighted_reversal_pA, [0, 0, -17., -17.], atol=1e-6)


def test_post_uses_the_per_entry_time_constants_and_keeps_gains():
    b = bank()
    h = held([0., 0., 0.], tau=(2., 4., 1e9))
    v = jnp.array([100., 100., 0., 0.])
    out = pb.post(jnp.zeros(3), v, b, .2, h)
    assert np.allclose(out.level, [1. - np.exp(-.1), 1. - np.exp(-.05), 0.], atol=1e-6)
    assert out.g_nS is h.g_nS and out.tau_s is h.tau_s


def test_attach_and_with_candidates_batch_gains_and_time_constants():
    class Brain(NamedTuple):
        voltage_mV: object

    class BrainBody(NamedTuple):
        brain: object

    class State(NamedTuple):
        brain_body: object
        sensory: object

    s = State(BrainBody(Brain(jnp.zeros(4))), EmbodiedSensoryState(jnp.ones(3), jnp.zeros(3), jnp.zeros(11)))
    b = bank()
    from r_elegans.brain import peptide_coupling as pc
    a = pc.attach_peptide(s, b)
    assert isinstance(a.sensory, PeptideSensoryState) and np.allclose(a.sensory.peptide.level, -1.) and np.allclose(a.sensory.peptide.g_nS, .5)
    assert pc.attach_peptide(a, b) is a
    batched = jax.tree_util.tree_map(lambda x: jnp.broadcast_to(x, (3,) + x.shape), a)
    batched = pb.with_candidates(batched, np.arange(6.).reshape(3, 2), np.ones((3, 3)))
    assert batched.sensory.peptide.g_nS.shape == (3, 2) and np.allclose(batched.sensory.peptide.g_nS[2], [4., 5.])
    assert batched.sensory.peptide.level.shape == (3, 3)


def test_embodied_step_with_a_bank_adds_the_conductance_and_updates_the_held_state(monkeypatch):
    import r_elegans.body.closed_loop as loop
    from r_elegans.brain.conductance_network import MembraneConductanceInput
    b = bank()
    brain = SimpleNamespace(voltage_mV=jnp.array([100., 0., 0., 0.]))
    sensory_in = PeptideSensoryState(jnp.ones(3), jnp.zeros(3), jnp.zeros(11), held([-1., -1., -1.]))
    state = SimpleNamespace(sensory=sensory_in, brain_body=SimpleNamespace(brain=brain, body='body'))
    sensed = MembraneConductanceInput(jnp.full(4, .1), jnp.zeros(4))
    seen = []
    monkeypatch.setattr(loop, 'transduce_sensory_signals', lambda *a, **k: (sensory_in, sensed, 'observation'))
    monkeypatch.setattr(loop, 'advance_network', lambda *a, **k: (seen.append(k['membrane_input']), brain)[1])
    monkeypatch.setattr(loop, 'channel_muscle_activations', lambda *a: 'nmj')
    out = loop.embodied_neural_step(state, None, None, None, None, None, None, None, None, .2, 20, peptide=b)
    assert np.allclose(seen[0].conductance_nS, [.1, .1, .1 + .95, .1 + .2], atol=1e-6)
    new = out[1].peptide
    assert np.allclose(new.level, [1., .5, 1.], atol=1e-6) and new.g_nS is sensory_in.peptide.g_nS


def test_per_candidate_reversal_in_the_state_overrides_the_bank_reversal():
    b = bank()
    v = jnp.array([100., 0., 0., 0.])
    h = pb.BankState(jnp.asarray([-1., -1., -1.]), jnp.asarray([.5, .2]), jnp.asarray([2., 2., 3.]), jnp.asarray([-20., -30.]))
    _, m = pb.pre(h, v, b)
    assert np.allclose(m.weighted_reversal_pA, [0, 0, .75*-20. + .2*-30., .2*-30.], atol=1e-6)
    _, m0 = pb.pre(pb.BankState(h.level, h.g_nS, h.tau_s), v, b)
    assert np.allclose(m0.weighted_reversal_pA, [0, 0, -17., -17.], atol=1e-6)


def test_with_candidates_accepts_reversals_and_keeps_the_default_otherwise():
    class Brain(NamedTuple):
        voltage_mV: object

    class BrainBody(NamedTuple):
        brain: object

    class State(NamedTuple):
        brain_body: object
        sensory: object

    from r_elegans.brain import peptide_coupling as pc
    s = State(BrainBody(Brain(jnp.zeros(4))), EmbodiedSensoryState(jnp.ones(3), jnp.zeros(3), jnp.zeros(11)))
    a = pc.attach_peptide(s, bank())
    batched = jax.tree_util.tree_map(lambda x: jnp.broadcast_to(x, (2,) + x.shape), a)
    kept = pb.with_candidates(batched, np.ones((2, 2)), np.ones((2, 3)))
    assert np.allclose(kept.sensory.peptide.rev_mV, [[0., -85.], [0., -85.]])
    changed = pb.with_candidates(batched, np.ones((2, 2)), np.ones((2, 3)), np.array([[0., -12.], [0., -20.]]))
    assert np.allclose(changed.sensory.peptide.rev_mV, [[0., -12.], [0., -20.]])
