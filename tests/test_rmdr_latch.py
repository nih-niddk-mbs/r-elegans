from collections import namedtuple
from types import SimpleNamespace

import numpy as np
import pytest

from scripts import attractor_probe as ap
from scripts import boundary_dissection as bd
from scripts import gradient_fit as gf
from scripts import rmdr_latch as rl

DT = rl.DT
Brain = namedtuple('Brain', 'voltage_mV gates calcium_uM')
BrainBody = namedtuple('BrainBody', 'brain')
Toy = namedtuple('Toy', 'xy brain_body time')
W = 2*np.pi*2.*DT


def toy_step(state, params, gains):
    import jax.numpy as jnp
    h = state.brain_body.brain.gates[0, 1]
    x, y = state.xy[0], state.xy[1]
    rho2 = x**2 + y**2
    g = 1. + DT*2.*(h - .5)*(1. - rho2)
    c, s = np.cos(W), np.sin(W)
    xn = g*(c*x - s*y)
    yn = g*(s*x + c*y)
    new = Toy(jnp.stack([xn, yn]), state.brain_body, state.time + DT)
    return new, (jnp.zeros(()), jnp.stack([xn]*11), jnp.stack([xn, yn]))


def toy_setup():
    import jax
    import jax.numpy as jnp
    jax.config.update('jax_enable_x64', True)

    def mk(xy, h):
        return Toy(jnp.asarray(xy), BrainBody(Brain(jnp.zeros(2), jnp.zeros((2, 3)).at[0, 1].set(h), jnp.zeros(2))), jnp.asarray(0.))
    rest = mk([.01, 0.], 0.)
    phases = [mk([np.cos(t), np.sin(t)], 1.) for t in 2*np.pi*np.arange(8)/8]
    run = SimpleNamespace(liquid_step=toy_step, start_state=lambda: rest)
    env = dict(make_run=lambda w: run, run=run, params0=jnp.zeros(2), gains=np.ones(3))
    split = ap.float_split(rest)
    return env, rest, split, np.asarray(split.pack(rest)), [np.asarray(split.pack(p)) for p in phases]


def test_gate_flat_index_points_at_the_requested_gate():
    env, rest, split, R, Cs = toy_setup()
    idx = rl.gate_flat_index(split, 2, 0, 1)
    assert R[idx] == 0. and Cs[0][idx] == 1. and rl.gate_flat_index(split, 2, 1, 2) == idx + 3 + 1


def test_scan_starts_and_thresholds_recover_the_toy_latch_threshold():
    env, rest, split, R, Cs = toy_setup()
    idx = rl.gate_flat_index(split, 2, 0, 1)
    X, labels = rl.scan_starts(R, Cs, idx)
    out, _ = bd.run_starts(env, rest, split, X, 2.*1., 90., batch=128)
    th = rl.thresholds(labels, out)
    assert all(.45 <= v <= .75 for v in th['to_running'].values())
    assert all(v is not None and .25 <= v <= .75 for v in th['to_rest'].values())


def test_thresholds_report_none_when_the_largest_fraction_does_not_switch():
    labels = [[0, f, 'to_running'] for f in rl.FS]
    assert rl.thresholds(labels, ['rest']*len(rl.FS))['to_running'][0] is None
