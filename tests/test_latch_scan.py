from collections import namedtuple

import numpy as np
import pytest

from scripts import latch_scan as ls

Brain = namedtuple('Brain', 'voltage_mV gates calcium_uM')
BrainBody = namedtuple('BrainBody', 'brain')
Toy = namedtuple('Toy', 'brain_body time')
DT = ls.DT


def toy_step(state, params, gains):
    import jax.numpy as jnp
    b = state.brain_body.brain
    gates = b.gates.at[0, 1].add(DT*params[0])
    v = b.voltage_mV + DT
    new = Toy(BrainBody(Brain(v, gates, b.calcium_uM)), state.time + DT)
    return new, (jnp.zeros(()), jnp.stack([v[0]]*11), v)


def test_h_chunk_records_the_requested_gate_and_voltage_per_step_and_batch():
    import jax
    import jax.numpy as jnp
    jax.config.update('jax_enable_x64', True)
    s0 = Toy(BrainBody(Brain(jnp.zeros(2), jnp.zeros((2, 3)), jnp.zeros(2))), jnp.asarray(0.))
    from scripts import benchmark_gpu_rollout as bg
    state = bg.broadcast_tree(s0, 2)
    params = jnp.asarray([[1.], [2.]])
    chunk = ls.h_chunk(toy_step, 0, column=1, length=10)
    state, (a, h, v) = chunk(state, params, jnp.ones((2, 3)))
    assert h.shape == (2, 10) and v.shape == (2, 10) and a.shape == (2, 10, 11)
    assert np.allclose(h[:, -1], [10*DT*1., 10*DT*2.]) and np.allclose(v[:, -1], 10*DT)


def test_summarize_reports_the_gate_at_the_cue_offset_and_the_outcome():
    t = ls.T0 + (np.arange(7000) + 1)*DT
    h = np.stack([np.where(t > 60., .7, .3), np.full(len(t), .3)])
    v = np.zeros_like(h)
    rows = ls.summarize(t, h, v, np.array([.04, 1e-9]), .04, 'start')
    assert rows[0]['h_at_60'] == pytest.approx(.3) and rows[0]['h_max'] == pytest.approx(.7) and rows[0]['outcome'] == 'running' and rows[1]['outcome'] == 'rest'
    run = ls.summarize(t, h, v, np.array([.04, .04]), .04, 'on_running')
    assert run[1]['h_min'] == pytest.approx(.3) and 'h_at_60' not in run[1]


def test_summarize_stop_condition_reports_the_gate_before_the_end_of_the_stop_window():
    t = 40. + (np.arange(7000) + 1)*DT
    h = np.stack([np.where(t > 45., .3, .7)])
    rows = ls.summarize(t, h, np.zeros_like(h), np.array([1e-9]), .04, 'stop')
    assert rows[0]['h_52'] == pytest.approx(.3) and rows[0]['outcome'] == 'rest' and 'h_at_60' not in rows[0]
