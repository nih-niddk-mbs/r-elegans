import json
from copy import deepcopy

import pytest

from scripts import replay_gait_restart as rr


def source(tmp_path):
    root = tmp_path/'source'
    (root/'results').mkdir(parents=True)
    levels = {0: [], 1: []}
    for level, name, polarity in rr.SITES:
        ident = f'{level}-{name}-{polarity}'
        levels[level].append(dict(id=ident, name=name, polarity=polarity))
        rr.sb.write_json(root/'results'/(ident+'.json'), dict(id=ident, status='ok', protocol='pulse',
            cfg=dict(a=256., b=6., gain=1000., knobs={'SHK1': -.04}), groups=[dict(edges=[[1,2]], scale=256.)],
            pulses=[dict(neuron=1, name=name, polarity=polarity, onset_s=36., offset_s=38. if level == 0 else 40.)]))
    rr.sb.write_json(root/'restart.json', dict(restart=[dict(level=k, top=v) for k,v in levels.items()]))
    return root


def test_replay_preserves_source_parameters_and_corrects_duration(tmp_path):
    root = source(tmp_path)
    before = {p: p.read_bytes() for p in root.rglob('*.json')}
    tasks, hashes = rr.tasks_from_source(root)
    assert len(tasks) == 9 and len({t['id'] for t in tasks}) == 9
    for t in tasks:
        assert t['duration'] == 80. and t['windows']['early'] == [42.,52.]
        assert t['windows']['late'] == [70.,80.] and not t['save']
        assert t['cfg']['knobs'] == {'SHK1': -.04}
    assert next(t for t in tasks if t['id'] == 'no-stop')['diagnostic_cue'] is None
    assert next(t for t in tasks if t['id'] == 'stop-only')['pulses'] == []
    assert len(hashes) == 7 and all(p.read_bytes() == b for p,b in before.items())
    for t in tasks[:7]:
        old = rr.read(root/'results'/(t['source_id']+'.json'))
        assert all(t[k] == old[k] for k in ('groups','cfg','pulses'))


def test_source_configuration_mismatch_is_not_substituted(tmp_path):
    root = source(tmp_path)
    p = next((root/'results').glob('*.json'))
    d = rr.read(p); d['cfg']['gain'] = 10.; rr.sb.write_json(p,d)
    with pytest.raises(ValueError, match='Unexpected E141'):
        rr.tasks_from_source(root)


def completed(tmp_path, monkeypatch):
    tasks,_ = rr.tasks_from_source(source(tmp_path))
    root = tmp_path/'output'; (root/'results').mkdir(parents=True)
    rr.sb.write_json(root/'tasks.json',tasks)
    (root/'manifest.json').write_text('{}')
    monkeypatch.setattr(rr, 'verify', lambda r: None)
    for task in tasks:
        gates = {f'gait_{w}': dict(passed=True,median_hz=1.9,min_cycles_rad=[.004,.04,.013]) for w in task['gated']}
        ranges = {w: .04 for w in task['windows']}
        if task['id'] == 'stop-only':
            ranges.update(early=1e-6,settled=1e-6,late=1e-6)
            for w in ('early','settled','late'):
                gates['gait_'+w]['passed'] = False
        rr.sb.write_json(root/'results'/(task['id']+'.json'),dict(task,status='ok',diagnostic_pre_cue_sha256='same-pre-cue-trace',metrics=dict(finite=True,ranges_rad=ranges,**gates)))
    return root


def test_audit_requires_baseline_stop_control_and_true_late_gait(tmp_path, monkeypatch):
    root = completed(tmp_path,monkeypatch)
    a = rr.audit(root)
    assert a['integrity_passed'] and a['diagnostic_controls_passed'] and a['imposed_restart_passes'] == 7
    path = root/'results'/'L1-RIS-excite.json'
    r = rr.read(path); r['metrics']['gait_late']['passed'] = False; rr.sb.write_json(path,r)
    assert rr.audit(root)['imposed_restart_passes'] == 6
    path = root/'results'/'stop-only.json'
    r = rr.read(path);r['metrics']['ranges_rad']['late'] = .02;rr.sb.write_json(path,r)
    a = rr.audit(root)
    assert a['integrity_passed'] and not a['stop_only_holds'] and a['imposed_restart_passes'] == 0


def test_audit_detects_truncated_duration_and_missing_results(tmp_path, monkeypatch):
    root = completed(tmp_path,monkeypatch)
    path = root/'results'/'L1-RIS-excite.json'
    r = rr.read(path);r['duration'] = 50.;rr.sb.write_json(path,r)
    (root/'results'/'L0-RIS-excite.json').unlink()
    a = rr.audit(root)
    assert not a['integrity_passed'] and not a['execution_complete'] and len(a['problems']) == 2


def test_report_does_not_create_or_restart_work(tmp_path,monkeypatch,capsys):
    monkeypatch.setattr('sys.argv',['replay','report','--output-dir',str(tmp_path/'missing')])
    assert rr.main() == 0 and not (tmp_path/'missing').exists()
    assert 'not written yet' in capsys.readouterr().out


def test_audit_rejects_pre_cue_trajectory_mismatch(tmp_path, monkeypatch):
    root = completed(tmp_path, monkeypatch)
    path = root/'results'/'L1-RIS-excite.json'
    row = rr.read(path); row['diagnostic_pre_cue_sha256'] = 'changed-pre-cue-trace'
    rr.sb.write_json(path, row)
    result = rr.audit(root)
    assert not result['integrity_passed'] and not result['diagnostic_controls_passed']
    assert result['imposed_restart_passes'] == 0
