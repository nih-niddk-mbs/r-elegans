import json
from pathlib import Path

import numpy as np
import pytest

from scripts import behavior_scoreboard as sb
from scripts import build_gait_candidates as bc
from scripts import gait_subspace as ss
from tests import test_gait_subspace as t

IDS = t.IDS


def network(tmp_path, seed=0):
    m = t.masks(seed)
    sign, reversal = t.polarity(m, seed + 1)
    cond = np.where(m['channels'], 1., 0.)
    cond[:, 16] = 1.
    cond[:, bc.CCA1] = 1.
    cond[0, bc.CCA1] = 0.                                             # one cell without CCA1
    arrays = dict(schema_version=np.array(1), neuron_ids=np.array(IDS), cells_conductances_nS=cond,
                  fixed_chemical_mask=m['chemical'].astype(float), fixed_gap_mask=m['gap'].astype(float),
                  fixed_synapse_reversal_mV=reversal.astype(np.float64), params_log_channel_scale=np.zeros((len(IDS), 17)),
                  fixed_bias_pA=np.zeros(len(IDS)))
    path = tmp_path/'net.npz'
    np.savez(path, **arrays)
    return path, arrays, m, sign, reversal


def test_build_candidate_changes_only_intended_arrays(tmp_path):
    path, arrays, m, sign, reversal = network(tmp_path)
    contra, determined = ss.contradicting_mask(m['chemical'], sign, reversal)
    flip_members = ['pre:AVA', 'post:DA']
    built, summary = bc.build_candidate(arrays, sign, reversal, contra, determined, IDS, flip_members, .03)
    changed = bc.verify(arrays, built)
    assert set(changed) <= {'fixed_synapse_reversal_mV', 'params_log_channel_scale'}
    flip = ss.union_mask(contra, IDS, flip_members)
    assert summary['edges_flipped'] == int(flip.sum()) and summary['compliance_after'] >= summary['compliance_before']
    new = built['fixed_synapse_reversal_mV']
    assert new.shape == (len(IDS), len(IDS)) and np.isin(new[flip], [0., -85.]).all()
    scale = built['params_log_channel_scale']
    assert scale[:, bc.CCA1].tolist() == [0.] + [.03] * (len(IDS) - 1) and np.count_nonzero(scale) == len(IDS) - 1
    plain, plain_summary = bc.build_candidate(arrays, sign, reversal, contra, determined, IDS, flip_members, 0.)
    assert np.array_equal(plain['params_log_channel_scale'], arrays['params_log_channel_scale']) and plain_summary['cca1_cells_changed'] == 0


def test_verify_rejects_unexpected_changes(tmp_path):
    _, arrays, *_ = network(tmp_path)
    bad = {k: v.copy() for k, v in arrays.items()}
    bad['fixed_bias_pA'] = bad['fixed_bias_pA'] + 1.
    bad['fixed_synapse_reversal_mV'] = np.zeros((len(IDS), len(IDS)))
    with pytest.raises(ValueError):
        bc.verify(arrays, bad)


def test_members_for_modes():
    safe = dict(pre=[dict(member='pre:A', edges=3)], post=[dict(member='post:B', edges=2)])
    assert bc.members_for(safe, 'pre') == ['pre:A'] and bc.members_for(safe, 'union') == ['pre:A', 'post:B']


def test_build_all_writes_candidates_and_arguments(tmp_path, monkeypatch):
    path, arrays, m, sign, reversal = network(tmp_path)
    monkeypatch.setattr(ss, 'polarity_inputs', lambda p: (sign, reversal))
    run = tmp_path/'run'
    rows = [t.flip('flip__pre__AVA', 'flip-pre', ['pre:AVA'], 6), t.flip('flip__post__DA', 'flip-post', ['post:DA'], 3)]
    t.write(run, rows)
    out = tmp_path/'out'
    built = bc.build_all(path, run, out)
    assert [r['name'] for r in built] == [c[0] for c in bc.CANDIDATES]
    args = (out/'extra_model_args.txt').read_text().split()
    assert args[:2] == ['--models', 'e071'] and sum(a == '--extra-model' for a in args) == len(bc.CANDIDATES)
    meta = json.loads((out/'candidates.json').read_text())
    assert meta['source_sha256'] == sb.digest(path) and all(Path(c['path']).exists() and sb.digest(c['path']) == c['sha256'] for c in meta['candidates'])
    assert json.loads((out/'individually_safe.json').read_text())['pre'][0]['member'] == 'pre:AVA'
    pre_only = next(r for r in built if r['name'] == 'polar-pre')
    union = next(r for r in built if r['name'] == 'polar-union')
    assert pre_only['members'] == 1 and union['members'] == 2 and union['edges_flipped'] >= pre_only['edges_flipped']
    with pytest.raises(ValueError):
        bc.build_all(path, tmp_path/'no-results', tmp_path/'out2')


def test_scoreboard_accepts_extra_models_and_selection(tmp_path):
    path, *_ = network(tmp_path)
    vault = tmp_path/'vault'
    (vault/'params').mkdir(parents=True)
    class Args:
        models = 'e071'
        extra_model = [f'cand-1={path}', f'missing={tmp_path}/nope.npz']
    only, extra = sb.model_selection(Args)
    assert only == ['e071'] and extra == {'cand-1': str(path), 'missing': f'{tmp_path}/nope.npz'}
    resolved = sb.resolve_models(vault, tmp_path/'repo', tmp_path/'models', only=only, extra=extra)
    assert list(resolved) == ['e071', 'cand-1', 'missing']
    assert resolved['e071']['status'] == 'missing' and resolved['cand-1']['status'] == 'ok' and resolved['cand-1']['bias_nonzero_cells'] == 0
    assert resolved['cand-1']['network_sha256'] == sb.digest(path) and resolved['missing']['status'] == 'missing'
    class Bad:
        models = None
        extra_model = ['no-equals-sign']
    with pytest.raises(ValueError):
        sb.model_selection(Bad)


def test_new_robustness_levels_exclude_rmd_and_extend_tasks():
    assert all(len(v) == 3 for v in sb.ROBUST_LEVELS.values())
    assert sb.ROBUST_LEVELS['nonrmd-dens-10pct'][2] is True and sb.ROBUST_LEVELS['edges-5pct'][2] is True
    assert list(sb.ROBUST_LEVELS)[:5] == ['density-1pct', 'density-3pct', 'density-10pct', 'edges-3pct', 'all-3pct']   # earlier level streams unchanged
    tasks = sb.task_list(['m'])
    assert sum(t_['kind'] == 'robust' for t_ in tasks) == len(sb.ROBUST_LEVELS) * len(sb.ROBUST_SEEDS)
