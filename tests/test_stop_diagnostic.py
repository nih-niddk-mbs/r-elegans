import numpy as np
import pytest

from scripts import evoked_drive as ed
from scripts import stop_diagnostic as sd


def routes():
    route = lambda post: dict(hops=2, hop1=[[2, 1]], later=[[post, 2]])
    return dict(stop=dict(hops=2, hop1=[[2, 7]], later=[[6, 2]]), RIS=route(3), RIVR=route(4), RMDL=route(5), RMDR=route(6))


def test_tasks_cover_four_protocols_per_variant_and_probe_only_the_recipe_cue_pair():
    rows = sd.stop_tasks(routes())
    labels = [label for label, _ in sd.variants()]
    assert len(rows) == 4*len(labels) and len({r['id'] for r in rows}) == len(rows)
    for label in labels:
        assert sorted(r['protocol'] for r in rows if r['label'] == label) == sorted(sd.PROTOCOLS)
    probed = [r for r in rows if 'drive_probe' in r]
    assert {(r['label'], r['protocol']) for r in probed} == {('recipe', 'stop-blocked'), ('recipe', 'no-cue')}
    assert all(r['drive_probe']['levels'][0] == [7] and r['kind'] == 'stop-diag' and not r['save'] for r in probed)
    base = next(r for r in rows if r['label'] == 'base')
    assert base['groups'] == [] and base['cfg']['knobs'] == {}


def metrics(passed, rest=5e-5, ranges=(.04, .04, .04)):
    on = [dict(window=[a, a+10], amplitudes=list(ed.E134_BASE['cycles']), frequency_hz=[1.9]*3 if p else [None]*3, passed=p, maximum_raw_joint_range_rad=r)
          for a, p, r in zip((30, 68, 78), passed, ranges)]
    return dict(on=on, off=[dict(window=[48, 58], maximum_raw_joint_range_rad=rest, passed=rest <= 1e-4)], control_passed=False,
                transition_latencies=[dict(settled_stop_latency_s=3.5)])


def test_config_row_flags_diacetyl_collapse_and_rest_depth():
    recs = {'nominal': dict(metrics=metrics((True, False, False), rest=3e-4), cfg={}, pre_cue_joints_sha256='h'),
            'start-blocked': dict(metrics=metrics((True, False, False), rest=3e-4), cfg={}, pre_cue_joints_sha256='h'),
            'stop-blocked': dict(metrics=metrics((True, False, False), ranges=(.04, 2e-4, 5e-6)), cfg={}, pre_cue_joints_sha256='h'),
            'no-cue': dict(metrics=metrics((True, True, True)), cfg={}, pre_cue_joints_sha256='h')}
    row = sd.config_row('recipe', recs)
    assert row['diacetyl_alone_silences_gait'] and not row['stop_blocked_keeps_gait'] and row['no_cue_keeps_gait']
    assert not row['rest_ok'] and not row['stop_specific'] and row['stop_latency_s'] == 3.5
    recs['nominal']['metrics'] = metrics((True, False, False), rest=5e-5)
    recs['stop-blocked']['metrics'] = metrics((True, True, True))
    good = sd.config_row('x', recs)
    assert good['rest_ok'] and good['stop_specific'] and not good['diacetyl_alone_silences_gait']
    recs['no-cue']['pre_cue_joints_sha256'] = 'other'
    assert not sd.config_row('x', recs)['stop_specific']


def test_audit_and_digest_on_synthetic_results(tmp_path, monkeypatch):
    rows = sd.stop_tasks(routes())
    root = tmp_path/'run'
    (root/'results').mkdir(parents=True)
    (root/'drive').mkdir()
    ed.sb.write_json(root/'tasks.json', rows)
    t = np.arange(0., 90., .05)
    k = len(t)

    def drive(task):
        probe = task['drive_probe']
        n = len(probe['nodes'])
        arrays = dict(t=t, v=np.full((k, 4), -50.), g_exc=np.zeros((k, 4)), g_inh=np.zeros((k, 4)), i_chem=np.zeros((k, 4)), i_gap=np.zeros((k, 4)),
                      v_nodes=np.zeros((k, n)), r_nodes=np.zeros((k, n)))
        if task['protocol'] == 'stop-blocked':
            arrays['v_nodes'][(t >= 60) & (t < 70), probe['nodes'].index(7)] = 2.
        path = root/'drive'/(task['id']+'.npz')
        np.savez_compressed(path, **arrays)
        return dict(path=str(path), sha256=ed.sb.digest(path))

    for task in rows:
        collapse = task['label'] == 'recipe' and task['protocol'] == 'stop-blocked'
        m = metrics((True, not collapse, not collapse) if task['protocol'] in ('stop-blocked', 'no-cue') else (True, False, False),
                    rest=3e-4 if task['label'] == 'recipe' else 5e-5)
        extra = dict(drive=drive(task)) if 'drive_probe' in task else {}
        ed.sb.write_json(root/'results'/(task['id']+'.json'), dict(task, status='ok', duration=90., pre_cue_joints_sha256='h', metrics=m, **extra))
    result = sd.audit(root, check=False)
    assert result['integrity_passed'] and result['execution_complete'] and len(result['configs']) == len(sd.variants())
    assert result['diacetyl_silences'] == ['recipe'] and 'recipe' not in result['stop_specific'] and 'base' in result['stop_specific']
    assert result['recipe_route']['attenuation'][0]['peak_abs_dv_mV'] == pytest.approx(2.)
    text = sd.markdown(result)
    assert 'stop-specific configurations' in text and 'diacetyl-only response' in text
    path = next((root/'drive').glob('*.npz'))
    path.write_bytes(b'x')
    assert not sd.audit(root, check=False)['integrity_passed']
