import numpy as np
import pytest

from scripts import evoked_drive as ed
from scripts import settle_map as sm
from scripts import stop_fit as sf
from test_stop_search import metrics, routes


def decays(t, tau_by_column, amp=1.):
    """Columns oscillate at 2 Hz until 40 s, then decay exponentially with the given time constant."""
    t = np.asarray(t)
    tau = np.asarray(tau_by_column, float)
    env = np.ones((len(t), len(tau)))
    late = t >= 40.
    env[late] = np.exp(-(t[late, None] - 40.)/tau[None, :])
    return amp*env*np.sin(2*np.pi*2*t)[:, None]


def test_settle_times_follow_the_time_constant_and_ignore_columns_that_never_move():
    t = np.arange(0., 90., .05)
    x = decays(t, [1., 3.])
    x = np.hstack([x, np.zeros((len(t), 1))])
    s = sm.settle_times(t, x, floor=0.)
    assert s[0] < s[1] and s[2] == 0.
    assert s[1] == pytest.approx(3.*np.log(100.), rel=.25)     # 1% threshold of the pre-cue peak-to-peak (2.0): amplitude 0.02
    assert s[0] == pytest.approx(1.*np.log(100.), rel=.5)


def test_settle_map_names_the_slow_columns_and_checks_the_pre_cue_match():
    t = np.arange(0., 90., .05)
    v = decays(t, [.5, 6., .5])
    q = decays(t, [2., 2.], amp=.04)
    mu = decays(t, [1., 1., 1.])
    out = sm.settle_map(t, v, q, mu, ['A', 'B', 'C'], nocue_v=v.copy())
    assert out['neurons']['slowest'][0]['name'] == 'B' and out['neurons']['count'] == 3
    assert out['joints']['max_residual_rad'] >= 0. and len(out['joints']['settle_time_s']) == 2
    assert out['pre_cue_identical'] and out['muscles']['count'] == 3
    changed = v.copy()
    changed[10, 0] += 1.
    assert not sm.settle_map(t, v, q, None, ['A', 'B', 'C'], nocue_v=changed)['pre_cue_identical']


def test_rows_probe_every_neuron_with_joints_and_use_the_e146_best():
    rows = sm.settle_rows(routes(), 6)
    assert [r['protocol'] for r in rows] == ['nominal', 'no-cue'] and all(r['kind'] == 'settle-map' and not r['save'] for r in rows)
    assert rows[0]['drive_probe']['nodes'] == list(range(6)) and rows[0]['drive_probe']['joints']
    assert rows[0]['cfg'] == sf.BASE
    assert ed.changed_fields(rows[0], dict(rows[0], duration=90.)) == []


def test_hook_saves_joints_and_muscles_when_requested(tmp_path, monkeypatch):
    from types import SimpleNamespace
    import r_elegans.brain.conductance_network as cn
    chemical = np.zeros((3, 3))
    monkeypatch.setattr(cn, 'network_synapses', lambda p, f, c: (chemical, chemical))
    fixed = SimpleNamespace(synapse_reversal_mV=np.zeros(3), release_threshold_mV=np.full(3, -40.), release_slope_mV=np.full(3, 5.))
    t = np.arange(0., 1.001, .002)
    trace = dict(dense_time_s=t, dense_voltage_mV=np.zeros((len(t), 3)), dense_joints=np.ones((len(t), 11)), dense_muscles=np.ones((len(t), 95)))
    row = dict(id='X', drive_probe=dict(targets=['A'], nodes=[0, 1, 2], step_s=.05, joints=True))
    info = ed.save_reduction(tmp_path, row, trace, dict(fixed=fixed, config='cfg'), 'params', dict(ids=['A', 'B', 'C']))
    with np.load(info['path']) as z:
        assert z['q'].shape == (len(z['t']), 11) and z['muscle'].shape == (len(z['t']), 95) and z['v_nodes'].shape[1] == 3


def test_audit_and_digest_on_synthetic_results(tmp_path):
    root = tmp_path/'run'
    (root/'results').mkdir(parents=True)
    (root/'tasks').mkdir()
    (root/'drive').mkdir()
    ids = ['A', 'B', 'C', 'D', 'E', 'F']
    ed.sb.write_json(root/'neurons.json', ids)
    t = np.arange(0., 90., .05)
    for row in sm.settle_rows(routes(), 6):
        ed.sb.write_json(root/'tasks'/(row['id']+'.json'), row)
        path = root/'drive'/(row['id']+'.npz')
        v = decays(t, [.5, 6., .5, .5, .5, .5])
        np.savez_compressed(path, t=t, v_nodes=v, q=decays(t, [2.]*11, amp=.04), muscle=decays(t, [1.]*95), v=np.zeros((len(t), 4)))
        record = dict(row, status='ok', duration=90., drive=dict(path=str(path), sha256=ed.sb.digest(path)),
                      metrics=dict(metrics(2.6e-4), transition_latencies=[dict(settled_stop_latency_s=10.5)]))
        ed.sb.write_json(root/'results'/(row['id']+'.json'), record)
    result = sm.audit(root, check=False)
    assert result['integrity_passed'] and result['map']['neurons']['slowest'][0]['name'] == 'B' and result['map']['pre_cue_identical']
    assert 'Joints' in sm.markdown(result) and 'Muscles' in sm.markdown(result)
    (root/'drive'/next((root/'drive').iterdir()).name).write_bytes(b'x')
    assert not sm.audit(root, check=False)['integrity_passed']
