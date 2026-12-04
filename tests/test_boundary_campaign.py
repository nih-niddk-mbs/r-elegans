from collections import namedtuple
from types import SimpleNamespace

import numpy as np
import pytest

from scripts import attractor_probe as ap
from scripts import boundary_campaign as bc
from scripts import gradient_fit as gf

DT = bc.bd.DT
Toy = namedtuple('Toy', 'xy gates z time')
W = 2*np.pi*2.*DT
RHO_C = float(np.sqrt(1.5))
IDS = ['AVAL', 'RMDDL']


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
    return Toy(jnp.stack([xn, yn]), state.gates, zn, state.time + DT), (jnp.zeros(()), jnp.stack([xn]*11), jnp.concatenate([jnp.stack([xn, yn]), zn]))


def toy_setup(tmp_path):
    import jax
    import jax.numpy as jnp
    import json
    jax.config.update('jax_enable_x64', True)
    rest = Toy(jnp.zeros(2), jnp.zeros((2, 3)), jnp.zeros(1), jnp.asarray(0.))
    run = SimpleNamespace(liquid_step=toy_step, start_state=lambda: rest)
    env = dict(make_run=lambda w: run, run=run, params0=jnp.zeros(2), gains=np.ones(3))
    phases = [Toy(jnp.asarray([RHO_C*np.cos(t), RHO_C*np.sin(t)]), jnp.ones((2, 3)), jnp.ones(1), jnp.asarray(0.)) for t in 2*np.pi*np.arange(8)/8]
    gf.save_states(tmp_path/'attractor_states.npz', {'rest': rest, 'running': phases[0]}, np.zeros(11))
    gf.save_states(tmp_path/'cycle_phases.npz', {f'ph{k}': phases[k] for k in range(8)}, np.zeros(11))
    (tmp_path/'persist.json').write_text(json.dumps(dict(running=[dict(ptp_max_rad=2*RHO_C)])))
    return env


def test_neuron_class_rules():
    assert [bc.neuron_class(n) for n in ('AVAL', 'RMDDL', 'DA01', 'VB11', 'AS03', 'SMDVR', 'PVCL', 'IL1DL')] == ['AVA', 'RMD', 'DA', 'VB', 'AS', 'SMD', 'PVC', 'IL1']


def test_index_helpers_follow_the_neuron_axis(tmp_path):
    env = toy_setup(tmp_path)
    split = ap.float_split(env['run'].start_state())
    lists = bc.neuron_index_lists(split, 2)
    assert [list(l) for l in lists] == [[0, 2, 3, 4], [1, 5, 6, 7]]
    cols = bc.column_items(split, 2)
    assert [n for n, _ in cols] == ['.gates[col0]', '.gates[col1]', '.gates[col2]'] and list(cols[1][1]) == [3, 6]


def test_swap_starts_swap_only_the_chosen_indices():
    R, C = np.zeros(4), np.ones(4)
    X, lab = bc.swap_starts(R, [C], [('s', [1, 3])])
    assert lab == [['s', 0, 'to_running'], ['s', 0, 'to_rest']] and list(X[0]) == [0, 1, 0, 1] and list(X[1]) == [1, 0, 1, 0]


def test_every_stage_runs_sharded_and_the_summary_merges_the_shards(tmp_path):
    env = toy_setup(tmp_path)
    for stage in bc.STAGES:
        for k in (0, 1):
            bc.run_stage(env, tmp_path, stage, 20., (k, 2), IDS)
    s = bc.summarize(tmp_path)
    assert set(s) == {'decomposition', 'transplant', 'gatetype', 'topk', 'classes', 'neurons'}
    dec = np.array(s['decomposition'])
    assert dec.shape == (9, 9) and dec[0, 0] == 0 and dec[-1, -1] == 8
    assert set(s['neurons']) == set(IDS) and set(s['classes']) == {'class:AVA', 'class:RMD'} and set(s['topk']) == {'top1', 'top2'}
    assert s['transplant']['.xy'] == dict(to_running=8, to_rest=8) or s['transplant']['.xy']['to_running'] >= 6
    bc.print_summary(s)
