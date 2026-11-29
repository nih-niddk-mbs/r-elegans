import json
from pathlib import Path
import tarfile

import numpy as np
import pytest

from scripts import behavior_scoreboard as sb


def amplitude(cycles=(.004, .04, .015), guard=True, freq=1.8, safe=True, amp_mv=5.):
    values = [list(cycles), list(cycles)]
    profile = dict(amplitude_mV=amp_mv, frequency_hz=freq, peaks=20, troughs=20)
    ok = guard and safe and all(c >= .003 for c in cycles)
    return dict(window_cycle_excursions_rad=values, minimum_cycle_excursions_rad=list(cycles),
                reference_motor_profiles=[profile, dict(profile)], neural_guard=guard, safety_passed=safe, target_passed=ok)


def body(freq=1.8):
    region = dict(joints=[0, 1], frequencies_hz=[freq, freq], median_hz=freq)
    return [[dict(region) for _ in range(3)] for _ in range(2)]


def record(kind='case', name='ordinary', seed=0, model='m', **kw):
    amp = amplitude(**{k: v for k, v in kw.items() if k in ('cycles', 'guard', 'freq', 'safe', 'amp_mv')})
    return dict(id=f'{model}__{kind}__{name}__{seed}', model=model, kind=kind, name=name, seed=seed, status='ok',
                amplitude=amp, body_frequency=body(kw.get('body_freq', kw.get('freq', 1.8))), max_abs_joint_rad=.05,
                duration_seconds=60., window_seconds=15.)


def held():
    r = record(name='held-voltage', cycles=(1e-9, 1e-9, 1e-9), guard=False, amp_mv=0.)
    for p in r['amplitude']['reference_motor_profiles']:
        p.update(peaks=0, troughs=0, amplitude_mV=0.)
    return r


def full_set(model='m', overrides=None):
    rows = {}
    for name in sb.CASES:
        rows[('case', name, 0)] = held() if name == 'held-voltage' else record(name=name, model=model)
    rows[('polarity', 'polarity', 0)] = dict(status='ok', model=model, kind='polarity', name='polarity', seed=0,
                                             polarity=dict(compliance_fraction=.7, determined_edges=2921))
    for level in sb.ROBUST_LEVELS:
        for seed in sb.ROBUST_SEEDS:
            rows[('robust', level, seed)] = record(kind='robust', name=level, seed=seed, model=model)
    rows.update(overrides or {})
    return rows


def test_timing_band_bounds():
    assert sb.timing_ok([1.8] * 6) and sb.timing_ok([1.62] * 6) and sb.timing_ok([1.98] * 6)
    assert not sb.timing_ok([1.61] + [1.8] * 5) and not sb.timing_ok([1.99] + [1.8] * 5)
    assert not sb.timing_ok([None] + [1.8] * 5) and not sb.timing_ok([1.8] * 5)


def test_absolute_gate_requires_amplitude_guard_safety_and_band():
    assert sb.absolute_gate(record())['passed']
    assert not sb.absolute_gate(record(cycles=(.002, .04, .015)))['passed']           # tail below .003 rad
    assert not sb.absolute_gate(record(freq=2.4))['passed']                            # outside the 1.62-1.98 Hz band
    assert not sb.absolute_gate(record(safe=False))['passed']
    assert not sb.absolute_gate(record(guard=False))['passed']


def test_e071_gate_uses_the_ordinary_case_as_retention_baseline():
    base = record()
    assert sb.e071_gate(record(name='long'), base)['passed']
    weak = record(name='neural-half', cycles=(.0032, .015, .015))                      # middle fell below .8 of baseline
    gate = sb.e071_gate(weak, base)
    assert not gate['middle_head_preserved'] and not gate['passed']
    half = record(name='body-half', cycles=(.0032, .04, .015), amp_mv=1.)              # reference amplitude below half
    assert not sb.e071_gate(half, base)['rhythmic']


def test_refinement_checks_amplitude_motor_and_frequency():
    ordinary = record()
    assert sb.refinement_check(ordinary, record(name='neural-half'))['passed']
    assert not sb.refinement_check(ordinary, record(name='neural-half', cycles=(.004, .02, .015)))['body_cycle_amplitudes_consistent']
    assert not sb.refinement_check(ordinary, record(name='neural-half', body_freq=2.1))['body_frequency_consistent']
    assert not sb.refinement_check(ordinary, record(name='neural-half', freq=2.1))['motor_frequency_consistent']


def test_held_control():
    assert sb.held_control_ok(held())
    bad = held()
    bad['amplitude']['window_cycle_excursions_rad'] = [[1e-3] * 3] * 2
    assert not sb.held_control_ok(bad)


def test_summarize_model_full_and_failing():
    summary = sb.summarize_model(full_set())
    assert summary['e071_style_pass'] is True and summary['e071_style_pass_complete']
    assert summary['ordinary']['median_frequency_hz'] == pytest.approx(1.8)
    assert all(v['passed'] == v['completed'] == len(sb.ROBUST_SEEDS) for v in summary['robustness'].values())
    assert summary['polarity']['compliance_fraction'] == .7
    failing = sb.summarize_model(full_set(overrides={('case', 'long', 0): record(name='long', cycles=(.001, .04, .015))}))
    assert failing['e071_style_pass'] is False
    partial = sb.summarize_model({('case', 'ordinary', 0): record()})
    assert partial['e071_style_pass'] is None and not partial['e071_style_pass_complete']
    assert partial['robustness']['density-1pct']['completed'] == 0


def test_e071_reference_deviation_reported():
    ref = sb.E071_REFERENCE
    rows = full_set(overrides={('case', 'ordinary', 0): record(freq=ref['frequency_hz'], cycles=tuple(ref['cycle_excursions_rad']))})
    deviation = sb.summarize_model(rows)['e071_reference_deviation']
    assert deviation['frequency_relative'] == pytest.approx(0.) and max(deviation['cycle_excursion_relative']) == pytest.approx(0.)


def test_robustness_counts_failures():
    rows = full_set(overrides={('robust', 'density-10pct', 1): record(kind='robust', name='density-10pct', seed=1, cycles=(.0005, .01, .01))})
    robust = sb.summarize_model(rows)['robustness']['density-10pct']
    assert robust['passed'] == len(sb.ROBUST_SEEDS) - 1 and robust['completed'] == len(sb.ROBUST_SEEDS)


def test_task_list_covers_every_model_once_in_priority_order():
    tasks = sb.task_list(['a', 'b'])
    ids = [t['id'] for t in tasks]
    assert len(ids) == len(set(ids)) == 2 * (1 + len(sb.CASES) + len(sb.ROBUST_LEVELS) * len(sb.ROBUST_SEEDS))
    assert [t['kind'] for t in tasks[:2]] == ['polarity', 'polarity']
    assert tasks[2]['name'] == 'ordinary' and tasks[4]['name'] == 'long'                # long cases start early
    assert all(t['kind'] == 'robust' for t in tasks[-10:])


def test_to_jsonable_converts_numpy_and_nonfinite():
    value = sb.to_jsonable(dict(a=np.float64(1.5), b=np.int64(3), c=np.array([1., np.nan]), d=np.bool_(True), e=float('inf')))
    assert value == dict(a=1.5, b=3, c=[1., None], d=True, e=None)
    json.dumps(value, allow_nan=False)


def test_resolve_models_reports_missing_inputs_and_checks_hashes(tmp_path):
    vault = tmp_path/'vault'
    (vault/'params').mkdir(parents=True)
    repo = tmp_path/'repo'
    asset = repo/'r_elegans/assets/mac_rhythm_v1'
    asset.mkdir(parents=True)
    (asset/'network.npz').write_bytes(b'asset-bytes')
    resolved = sb.resolve_models(vault, repo, tmp_path/'models')
    assert resolved['mac_rhythm_v1']['status'] == 'ok'
    assert resolved['mac_rhythm_v1']['network_sha256'] == sb.digest(asset/'network.npz')
    assert resolved['e071']['status'] == 'missing' and 'FileNotFoundError' in resolved['e071']['error']
    (vault/'params'/(sb.MODELS['e071']['sha256'] + '.npz')).write_bytes(b'wrong content')
    assert 'hash mismatch' in sb.resolve_models(vault, repo, tmp_path/'models2')['e071']['error']


def test_extract_base_network_drops_peptide_keys(tmp_path):
    bundle = tmp_path/'bundle.npz'
    np.savez(bundle, schema_version=np.array(2), network_schema_version=np.array(1), network_keys_json=np.array(json.dumps(['x', 'y'])),
             x=np.arange(3), y=np.ones(2), peptide_raw_exc=np.zeros(4))
    target = tmp_path/'base.npz'
    sb.extract_base_network(bundle, target)
    with np.load(target) as z:
        assert sorted(z.files) == ['schema_version', 'x', 'y'] and int(z['schema_version']) == 1


def test_vault_member_json_reads_exact_member(tmp_path):
    vault = tmp_path/'vault'
    (vault/'records').mkdir(parents=True)
    run = 'swim-continuation-test'
    inner = tmp_path/'m.json'
    inner.write_text(json.dumps(dict(gain_multipliers=[1., 2., 3.])))
    other = tmp_path/'o.json'
    other.write_text(json.dumps(dict(gain_multipliers=[9.])))
    with tarfile.open(vault/'records'/(run + '.tar.gz'), 'w:gz') as tar:
        tar.add(other, arcname=f'{run}/inputs/parent_lineage/inputs/manifest.json')
        tar.add(inner, arcname=f'{run}/inputs/manifest.json')
    assert sb.vault_member_json(vault, run, 'inputs/manifest.json')['gain_multipliers'] == [1., 2., 3.]
    with pytest.raises(FileNotFoundError):
        sb.vault_member_json(vault, run, 'inputs/absent.json')


def test_assemble_report_and_markdown_roundtrip(tmp_path):
    run = tmp_path/'run'
    (run/'results').mkdir(parents=True)
    sb.write_json(run/'models.json', dict(m=dict(label='model m', status='ok', network_sha256='ab'),
                                         gone=dict(label='gone', status='missing', error='FileNotFoundError: x')))
    for key, rec in full_set().items():
        rec = dict(rec, id='m__' + '_'.join(map(str, key)), model='m')
        sb.write_json(run/'results'/(rec['id'] + '.json'), rec)
    sb.write_json(run/'results'/'m__case__broken.json', dict(id='m__case__broken', model='m', kind='case', name='x', seed=0,
                                                              status='error', error='boom'))
    board = sb.report(run)
    assert board['models']['m']['e071_style_pass'] is True and board['models']['gone']['model_status'] == 'missing'
    assert board['task_errors'][0]['error'] == 'boom'
    text = (run/'scoreboard.md').read_text()
    assert '| m |' in text and '| gone |' in text and 'FileNotFoundError' in text
    assert json.loads((run/'scoreboard.json').read_text())['experiment'] == 'E131-J1a'


def test_task_done_semantics(tmp_path):
    (tmp_path/'results').mkdir()
    assert not sb.task_done(tmp_path, 't', False)
    sb.write_json(tmp_path/'results'/'t.json', dict(status='error'))
    assert sb.task_done(tmp_path, 't', False) and not sb.task_done(tmp_path, 't', True)
    sb.write_json(tmp_path/'results'/'t.json', dict(status='ok'))
    assert sb.task_done(tmp_path, 't', True)


def test_networks_with_bias_get_an_autonomy_variant(tmp_path):
    vault = tmp_path/'vault'
    (vault/'params').mkdir(parents=True)
    repo = tmp_path/'repo'
    for name, bias in (('mac_rhythm_v1', [0., 1.5, -2.]), ('mac_rhythm_v1_polarized', [0., 0., 0.])):
        folder = repo/'r_elegans/assets'/name
        folder.mkdir(parents=True)
        np.savez(folder/'network.npz', fixed_bias_pA=np.array(bias))
    resolved = sb.resolve_models(vault, repo, tmp_path/'models')
    native, zeroed = resolved['mac_rhythm_v1'], resolved['mac_rhythm_v1-zerobias']
    assert native['bias_mode'] == 'as-is' and zeroed['bias_mode'] == 'zeroed'
    assert native['bias_nonzero_cells'] == 2 and native['bias_max_abs_pA'] == 2.0
    assert 'diagnostic' in native['label'] and 'autonomy test' in zeroed['label']
    assert zeroed['path'] == native['path'] and zeroed['network_sha256'] == native['network_sha256']
    assert resolved['mac_rhythm_v1_polarized']['bias_nonzero_cells'] == 0
    assert 'mac_rhythm_v1_polarized-zerobias' not in resolved                   # already zero-bias: one variant only


def test_variant_names_give_unique_task_ids_and_table_shows_bias(tmp_path):
    tasks = sb.task_list(['m', 'm-zerobias'])
    ids = [t['id'] for t in tasks]
    assert len(ids) == len(set(ids)) and any(i.startswith('m-zerobias__case__ordinary') for i in ids)
    run = tmp_path/'run'
    (run/'results').mkdir(parents=True)
    sb.write_json(run/'models.json', {'m': dict(label='m', status='ok', network_sha256='a', bias_mode='as-is', bias_nonzero_cells=7,
                                                bias_max_abs_pA=3.5)})
    for key, rec in full_set().items():
        rec = dict(rec, id='m__' + '_'.join(map(str, key)), model='m')
        sb.write_json(run/'results'/(rec['id'] + '.json'), rec)
    board = sb.report(run)
    assert board['models']['m']['bias_nonzero_cells'] == 7
    assert '7 (3.5)' in (run/'scoreboard.md').read_text()
