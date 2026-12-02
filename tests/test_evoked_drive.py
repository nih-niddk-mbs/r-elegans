import json
from pathlib import Path

import numpy as np
import pytest

from scripts import evoked_drive as ed


def toy():
    # 3 cells; post 0 receives from pre 1 (excitatory, E=0) and pre 2 (inhibitory, E=-80); gap 0<->1.
    chemical = np.zeros((3, 3)); chemical[0, 1], chemical[0, 2] = 2., 3.
    gap = np.zeros((3, 3)); gap[0, 1] = gap[1, 0] = .5
    reversal = np.array([0., 0., -80.])           # per presynaptic cell
    threshold, slope = np.full(3, -40.), np.full(3, 5.)
    return chemical, gap, reversal, threshold, slope


def test_synaptic_drive_matches_hand_computation():
    chemical, gap, reversal, threshold, slope = toy()
    voltage = np.array([[-60., -40., -40.], [-50., -35., -45.]])
    out = ed.synaptic_drive(voltage, chemical, gap, reversal, threshold, slope, [0])
    r = 1/(1+np.exp(-(voltage-threshold)/slope))
    assert np.allclose(out['v'][:, 0], voltage[:, 0])
    assert np.allclose(out['g_exc'][:, 0], 2*r[:, 1]) and np.allclose(out['g_inh'][:, 0], 3*r[:, 2])
    expected_chem = 2*r[:, 1]*(0-voltage[:, 0]) + 3*r[:, 2]*(-80-voltage[:, 0])
    assert np.allclose(out['i_chem'][:, 0], expected_chem)
    assert np.allclose(out['i_gap'][:, 0], .5*(voltage[:, 1]-voltage[:, 0]))
    per_edge = np.broadcast_to(reversal[None, :], (3, 3))
    assert np.allclose(ed.synaptic_drive(voltage, chemical, gap, per_edge, threshold, slope, [0])['i_chem'], out['i_chem'])


def test_reduce_trace_uses_fixed_grid_and_node_release():
    chemical, gap, reversal, threshold, slope = toy()
    t = np.arange(0., 2.001, .002)
    voltage = np.tile(np.array([-60., -40., -45.]), (len(t), 1)) + t[:, None]
    out = ed.reduce_trace(t, voltage, chemical, gap, reversal, threshold, slope, [0, 1], [1, 2], .05)
    assert np.allclose(np.diff(out['t']), .05) and out['t'][0] == 0.
    assert out['v'].shape == (len(out['t']), 2) and out['v_nodes'].shape == (len(out['t']), 2)
    assert np.allclose(out['r_nodes'][:, 0], 1/(1+np.exp(-(out['v_nodes'][:, 0]+40.)/5.)))
    assert ed.reduce_trace(t, voltage, chemical, gap, reversal, threshold, slope, [0], [])['v_nodes'].shape[1] == 0


def test_levels_are_breadth_first_from_hop_one_sources():
    route = dict(hop1=[[3, 0], [4, 0], [5, 1]], later=[[6, 3], [6, 4], [7, 6]])
    assert ed.levels_of(route) == [[0, 1], [3, 4, 5], [6], [7]]


def test_dose_tasks_stay_inside_the_probe_envelope_and_do_not_touch_the_source():
    template = dict(id='stop-only', cfg=dict(a=256.), groups=[], pulses=[], protocol='pulse', duration=80., windows={}, gated=['early'], diagnostic_cue='NaCl')
    ids = ['A', 'RIS', 'RIVR', 'RMDL', 'RMDR']
    tasks = ed.dose_tasks(template, ids)
    assert len(tasks) == len(ed.SITES)*len(ed.STRENGTHS)*len(ed.DURATIONS) + 2 and len({t['id'] for t in tasks}) == len(tasks)
    assert template['pulses'] == [] and template['gated'] == ['early']
    for t in tasks[:-2]:
        (p,) = t['pulses']
        assert 0 < p['strength_nS'] <= 1. and -80. <= p['reversal_mV'] <= 0. and p['onset_s'] == ed.ONSET and t['gated'] == ed.DOSE_GATED
        assert ids[p['neuron']] == p['name']
    assert next(t for t in tasks if t['id'] == 'C__no-stop')['diagnostic_cue'] is None
    assert next(t for t in tasks if t['id'] == 'C__stop-only')['pulses'] == []
    assert {t['pulses'][0]['polarity'] for t in tasks[:-2] if t['pulses'][0]['name'] == 'RMDR'} == {'inhibit'}


def test_evoked_pair_dose_and_threshold():
    t = np.arange(50., 80., .05)
    k = len(t)
    base = dict(t=t, v=np.full((k, 1), -50.), g_exc=np.zeros((k, 1)), g_inh=np.zeros((k, 1)), i_chem=np.zeros((k, 1)), i_gap=np.zeros((k, 1)))
    cue = {q: v.copy() for q, v in base.items()}
    on = (t >= 58.) & (t < 60.)
    cue['g_exc'][on, 0] = .01
    cue['v'][on, 0] += 2.
    cue['i_chem'][on, 0] = 5.
    out = ed.evoked_pair(cue, base, ['RIS'], {'RIS': 'excite'})['RIS']
    assert out['4s']['peak_dv_mV'] == pytest.approx(2.)
    assert out['4s']['effective_dose_nS_s'] == pytest.approx(.01*2., rel=.05)
    assert out['12s']['effective_dose_nS_s'] == pytest.approx(out['4s']['effective_dose_nS_s'])
    assert out['4s']['mean_dg_exc_nS'] == pytest.approx(.01*2./4., rel=.05)
    assert out['4s']['charge_chem_pC'] == pytest.approx(10., rel=.05)
    inhibitory = ed.evoked_pair(cue, base, ['RIS'], {'RIS': 'inhibit'})['RIS']
    assert inhibitory['4s']['effective_dose_nS_s'] == 0.
    shifted = dict(cue, t=t+.01)
    with pytest.raises(ValueError, match='grids differ'):
        ed.evoked_pair(shifted, base, ['RIS'], {'RIS': 'excite'})
    cells = [dict(strength_nS=1., duration_s=4., restart_ok=True), dict(strength_nS=.3, duration_s=2., restart_ok=True),
             dict(strength_nS=1., duration_s=8., restart_ok=False)]
    threshold = ed.dose_threshold(cells)
    assert threshold['dose_nS_s'] == pytest.approx(.6) and threshold['min_strength_nS'] == .3
    assert ed.dose_threshold([dict(strength_nS=1., duration_s=8., restart_ok=False)]) is None


def test_attenuation_reports_each_level():
    t = np.arange(50., 80., .05)
    k = len(t)
    zeros = lambda n: np.zeros((k, n))
    blocked = dict(t=t, v_nodes=zeros(3), r_nodes=zeros(3))
    cue = dict(t=t, v_nodes=zeros(3), r_nodes=zeros(3))
    cue['v_nodes'][(t >= 60) & (t < 61), 0] = 4.
    cue['v_nodes'][(t >= 60) & (t < 61), 2] = -.1
    out = ed.attenuation_by_level(cue, blocked, [[10], [11, 12]], [10, 11, 12])
    assert out[0]['peak_abs_dv_mV'] == pytest.approx(4.) and out[1]['peak_abs_dv_mV'] == pytest.approx(.1) and out[1]['nodes'] == 2


def test_gait_row_compares_with_the_e134_base():
    m = dict(on=[dict(frequency_hz=[1.9, 1.9, None], amplitudes=list(ed.E134_BASE['cycles']), passed=True)])
    row = ed.gait_row(m)
    assert row['hz'] == pytest.approx(1.9) and np.allclose(row['cycle_ratio'], 1.) and row['passed']


def gates(passed, hz=1.9):
    return {f'gait_{w}': dict(passed=passed, median_hz=hz, min_cycles_rad=[.004, .04, .013]) for w in ed.DOSE_GATED}


def dose_records(restarting=()):
    template = dict(id='stop-only', cfg=dict(a=256.), groups=[], pulses=[], protocol='pulse', duration=80., windows={}, diagnostic_cue='NaCl')
    ids = ['A', 'RIS', 'RIVR', 'RMDL', 'RMDR']
    records = {}
    for task in ed.dose_tasks(template, ids):
        ok = task['id'] in restarting
        ranges = dict(pre=.04, settled=.04 if ok else 1e-6, late=.04 if ok else 1e-6)
        if task['id'] == 'C__no-stop':
            ranges, ok = dict(pre=.04, settled=.04, late=.04), True
        record = dict(task, status='ok', diagnostic_pre_cue_sha256='same', metrics=dict(finite=True, ranges_rad=ranges, **gates(ok)))
        records[task['id']] = record
    return records


def test_dose_report_requires_controls_and_finds_the_minimal_dose():
    good = ['D__excite_RIS__s0.3_d4', 'D__excite_RIS__s1_d1', 'D__excite_RIS__s1_d4']
    r = ed.dose_report(dose_records(good))
    assert r['controls_ok']
    ris = r['sites']['RIS']
    assert ris['threshold']['dose_nS_s'] == pytest.approx(1.) and ris['threshold']['min_strength_nS'] == pytest.approx(.3)
    assert r['sites']['RIVR']['threshold'] is None
    records = dose_records(good)
    records['C__stop-only']['metrics']['ranges_rad']['late'] = .02
    broken = ed.dose_report(records)
    assert not broken['controls_ok'] and all(s['threshold'] is None for s in broken['sites'].values())
    records = dose_records(good)
    records['D__excite_RIS__s1_d4']['diagnostic_pre_cue_sha256'] = 'different'
    assert ed.dose_report(records)['sites']['RIS']['threshold']['dose_nS_s'] == pytest.approx(1.)  # other doses still count
    assert not next(c for c in ed.dose_report(records)['sites']['RIS']['cells'] if c['id'] == 'D__excite_RIS__s1_d4')['restart_ok']


def routes_and_ids():
    ids = ['A', 'AWA0', 'M', 'RIS', 'RIVR', 'RMDL', 'RMDR', 'ASE0']
    route = lambda post: dict(hops=2, hop1=[[2, 1]], later=[[post, 2]])
    routes = dict(stop=dict(hops=2, hop1=[[2, 7]], later=[[6, 2]]), RIS=route(3), RIVR=route(4), RMDL=route(5), RMDR=route(6))
    return routes, ids


def test_drive_tasks_pair_every_route_with_a_start_blocked_control():
    routes, ids = routes_and_ids()
    stop_cfg = dict(a=256., b=6., gain=1000., knobs={'SHK1': -.04})
    rows = ed.drive_tasks(stop_cfg, routes, ids)
    drive = [r for r in rows if r['kind'] == 'drive']
    assert len(drive) == 2*(1 + 4*len(ed.START_A)*len(ed.START_B)) and len({r['id'] for r in rows}) == len(rows)
    assert {r['protocol'] for r in drive} == {'nominal', 'start-blocked'}
    assert sorted(r['protocol'] for r in rows if r['kind'] == 'entangle') == ['no-cue', 'stop-blocked']
    for r in drive:
        assert r['drive_probe']['targets'] == ['RIS', 'RIVR', 'RMDL', 'RMDR'] and not r['save']
        if r['route_target']:
            assert r['drive_probe']['levels'][0] == [1] and set(sum(r['drive_probe']['levels'], [])) == set(r['drive_probe']['nodes'])
    missing = dict(routes, RMDL=None)
    assert all(r.get('route_target') != 'RMDL' for r in ed.drive_tasks(stop_cfg, missing, ids))


def test_audit_digest_on_synthetic_results(tmp_path, monkeypatch):
    routes, ids = routes_and_ids()
    stop_cfg = dict(a=256., b=6., gain=1000., knobs={'SHK1': -.04})
    tasks = ed.drive_tasks(stop_cfg, routes, ids)
    only = [r for r in tasks if r['kind'] == 'entangle' or r.get('route_target') in (None, 'RIVR')]
    root = tmp_path/'run'
    (root/'results').mkdir(parents=True)
    (root/'drive').mkdir()
    ed.sb.write_json(root/'tasks.json', only)
    (root/'manifest.json').write_text('{}')
    t = np.arange(0., 90., .05)
    k = len(t)

    def drive_file(task, excited):
        probe = task['drive_probe']
        arrays = dict(t=t, v=np.full((k, 4), -50.), g_exc=np.zeros((k, 4)), g_inh=np.zeros((k, 4)), i_chem=np.zeros((k, 4)), i_gap=np.zeros((k, 4)),
                      v_nodes=np.zeros((k, len(probe['nodes']))), r_nodes=np.zeros((k, len(probe['nodes']))))
        if excited:
            on = (t >= 58.) & (t < 62.)
            arrays['g_exc'][on, 1] = .05
            arrays['v'][on, 1] += 1.
            if probe['nodes']:
                arrays['v_nodes'][on, 0] = 3.
        path = root/'drive'/(task['id']+'.npz')
        np.savez_compressed(path, **arrays)
        return dict(path=str(path), sha256=ed.sb.digest(path), targets=probe['targets'], nodes=probe['nodes'], step_s=.05)

    def metrics(passed):
        on = [dict(window=[30, 40], amplitudes=list(ed.E134_BASE['cycles']), frequency_hz=[1.95, 1.95, 1.95], passed=True, maximum_raw_joint_range_rad=.04),
              dict(window=[68, 78], amplitudes=[.004, .04, .013], frequency_hz=[1.9]*3, passed=passed, maximum_raw_joint_range_rad=.04 if passed else 1e-6),
              dict(window=[78, 88], amplitudes=[.004, .04, .013], frequency_hz=[1.9]*3, passed=passed, maximum_raw_joint_range_rad=.04 if passed else 1e-6)]
        return dict(control_passed=passed, on=on, off=[dict(window=[48, 58], maximum_raw_joint_range_rad=1e-6, passed=True)])

    for task in only:
        extra = {}
        if task['kind'] == 'drive':
            extra['drive'] = drive_file(task, task['protocol'] == 'nominal' and task['route_target'] == 'RIVR')
        ed.sb.write_json(root/'results'/(task['id']+'.json'), dict(task, status='ok', duration=90., pre_cue_joints_sha256='a', pre_start_joints_sha256='b',
                         metrics=metrics(task['protocol'] == 'nominal' and task['route_target'] == 'RIVR'), **extra))
    monkeypatch.setattr(ed.rr, 'verify', lambda r: None)
    result = ed.audit(root)
    assert result['integrity_passed'] and result['execution_complete'] and not result['dose']['controls_ok']
    # Dose map controls are absent here, so no thresholds exist and margins are None, but the digest is complete.
    pairs = [p for p in result['drive'] if p['route_target'] == 'RIVR']
    assert pairs and all(p['pre_start_identical'] for p in result['drive'])
    best = next(p for p in pairs if p['evoked']['RIVR']['4s']['effective_dose_nS_s'] > 0)
    assert best['evoked']['RIVR']['4s']['effective_dose_nS_s'] == pytest.approx(.2, rel=.05)
    assert best['evoked']['RIVR']['4s']['dose_margin'] is None
    assert best['attenuation'][0]['peak_abs_dv_mV'] == pytest.approx(3.) and best['late_windows_passed'] == [True, True]
    assert set(result['entanglement']['rows']) == {'no-cue', 'stop-blocked'}
    blocked_row = result['entanglement']['rows']['stop-blocked']
    assert len(blocked_row['windows']) == 3 and blocked_row['rest_ranges_rad'] == [1e-6] and blocked_row['hz_headroom_to_gate'] == pytest.approx(1.98-1.95)
    assert result['evoked_summary']['best_margin_by_target'] == {} and result['evoked_summary']['target_level_peak_dv_mV'] == 0.
    text = ed.markdown(json.loads(json.dumps(result)))
    assert 'Dose map' in text and 'Evoked drive' in text and 'entanglement' in text
    path = root/'drive'/(best['id']+'.npz')
    path.write_bytes(b'changed')
    changed = ed.audit(root)
    assert not changed['integrity_passed'] and any('Drive file missing or changed' in p for p in changed['problems'])
    first = root/'results'/(only[0]['id']+'.json')
    broken = ed.read(first)
    broken.update(status='error', error='boom')
    ed.sb.write_json(first, broken)
    reported = ed.audit(root)
    assert any('status error, error boom' in p for p in reported['problems'])
    altered = ed.read(first)
    altered.update(status='ok', gain_changed=True, cfg=dict(altered['cfg'], gain=1.))
    ed.sb.write_json(first, altered)
    assert 'cfg' in ed.changed_fields(only[0], altered)


def test_reaudit_accepts_only_audit_module_code_change(tmp_path):
    here = Path(ed.__file__)
    other = tmp_path/'other.py'
    other.write_text('x = 1\n')
    root = tmp_path/'run'
    root.mkdir()
    manifest = dict(source_hashes={}, input_hashes={}, code_hashes={str(here): 'old-hash', str(other): ed.sb.digest(other)})
    ed.sb.write_json(root/'manifest.json', manifest)
    assert ed.verify_for_reaudit(root) == [str(here)]
    other.write_text('x = 2\n')
    with pytest.raises(ValueError, match='code_hashes mismatch'):
        ed.verify_for_reaudit(root)
