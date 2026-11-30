import json

import numpy as np
import pytest

from scripts import behavior_scoreboard as sb
from scripts import gait_sensitivity as gs
from scripts import gait_subspace as ss

IDS = ['AVAL', 'AVAR', 'DA01', 'DA02', 'RMDL', 'RMDR', 'I1L', 'X1']
N = len(IDS)


def masks(seed=0):
    rng = np.random.default_rng(seed)
    channels = rng.random((N, 17)) < .6
    channels[:, gs.CHANNEL_NAMES.index('LEAK')] = False
    chemical = rng.random((N, N)) < .5
    np.fill_diagonal(chemical, False)
    gap = np.triu(rng.random((N, N)) < .3, 1)
    return dict(ids=list(IDS), channels=channels, chemical=chemical, gap=gap | gap.T)


def polarity(m, seed=1):
    rng = np.random.default_rng(seed)
    sign = np.where(m['chemical'], rng.choice([-1, 0, 1], size=(N, N), p=[.4, .2, .4]), 0)
    reversal = rng.choice([-85., 0., -30.], size=N)                # per-presynaptic vector, as in the saved networks
    return sign.astype(np.int8), reversal


def test_noise_offsets_respect_subspaces_and_layout():
    m = masks()
    ci = np.nonzero(m['channels'])
    a, b, c = ci[0].size, int(m['chemical'].sum()), int(np.triu(m['gap'], 1).sum())
    rmd_rows = np.isin(ci[0], ss.rmd_cells(IDS))
    for variant, (se, sd, sr) in ss.NOISE_VARIANTS.items():
        o = ss.noise_offsets(m, variant, 0)
        assert o.shape == (a + b + c,)
        assert (np.count_nonzero(o[a:]) > 0) == (se > 0)
        assert (np.count_nonzero(o[:a][~rmd_rows]) > 0) == (sd > 0)
        assert (np.count_nonzero(o[:a][rmd_rows]) > 0) == (sr > 0)
    assert np.array_equal(ss.noise_offsets(m, 'edges-0.10', 1), ss.noise_offsets(m, 'edges-0.10', 1))
    assert not np.array_equal(ss.noise_offsets(m, 'edges-0.10', 1), ss.noise_offsets(m, 'edges-0.10', 2))
    assert ss.rmd_cells(IDS) == [4, 5]


def test_contradicting_mask_and_flip_matrix():
    m = masks()
    sign, reversal = polarity(m)
    contra, determined = ss.contradicting_mask(m['chemical'], sign, reversal)
    assert determined.sum() == (m['chemical'] & (sign != 0)).sum() and (contra <= determined).all()
    model_sign = np.where(np.broadcast_to(reversal[None, :], (N, N)) > ss.THRESHOLD_MV, 1, -1)
    assert np.array_equal(contra, determined & (model_sign != sign))
    matrix = ss.flip_matrix(reversal, sign, contra)
    assert matrix.shape == (N, N) and np.array_equal(np.where(matrix > ss.THRESHOLD_MV, 1, -1)[determined], sign[determined])
    untouched = ~contra
    assert np.array_equal(matrix[untouched], np.broadcast_to(reversal[None, :], (N, N))[untouched])
    assert np.isin(matrix[contra], [ss.EXCITATORY_MV, ss.INHIBITORY_MV]).all()
    partial = np.zeros_like(contra)
    first = tuple(np.argwhere(contra)[0])
    partial[first] = True
    assert (ss.flip_matrix(reversal, sign, partial) != np.broadcast_to(reversal[None, :], (N, N))).sum() == 1


def test_member_masks_and_groups():
    m = masks()
    sign, reversal = polarity(m)
    contra, _ = ss.contradicting_mask(m['chemical'], sign, reversal)
    pre = ss.member_mask(contra, IDS, 'pre:AVA')
    assert not pre[:, [i for i in range(N) if IDS[i] not in ('AVAL', 'AVAR')]].any() and (pre <= contra).all()
    post = ss.member_mask(contra, IDS, 'post:DA')
    assert not post[[i for i in range(N) if IDS[i] not in ('DA01', 'DA02')], :].any()
    union = ss.union_mask(contra, IDS, ['pre:AVA', 'post:DA'])
    assert np.array_equal(union, pre | post)
    groups = ss.flip_groups(contra, IDS)
    assert all(g['edges'] > 0 and g['members'] == [f"{g['kind']}:{g['group']}"] for g in groups)
    assert sum(g['edges'] for g in groups if g['kind'] == 'pre') == int(contra.sum())      # pre groups partition the edges
    assert sum(g['edges'] for g in groups if g['kind'] == 'post') == int(contra.sum())


def test_round1_tasks():
    m = masks()
    sign, reversal = polarity(m)
    contra, _ = ss.contradicting_mask(m['chemical'], sign, reversal)
    tasks = ss.round1_tasks(m, contra)
    ids = [t['id'] for t in tasks]
    assert ids[0] == 'baseline' and ids[1] == 'flip__all__contradicting' and len(ids) == len(set(ids))
    assert sum(t['kind'] == 'noise' for t in tasks) == len(ss.NOISE_VARIANTS) * len(ss.SEEDS)
    assert sum(t['kind'] == 'flip' for t in tasks) == 1 + len(ss.flip_groups(contra, IDS))


def body(f):
    return [[dict(joints=[0], frequencies_hz=[f], median_hz=f) for _ in range(3)] for _ in range(2)]


def result(task_id, kind, family, f=1.87, cycles=(.0032, .039, .013), **extra):
    guard = f is not None
    amp = dict(window_cycle_excursions_rad=[list(cycles)] * 2, minimum_cycle_excursions_rad=list(cycles), neural_guard=guard, safety_passed=True,
               target_passed=guard and all(c >= .003 for c in cycles), reference_motor_profiles=[dict(amplitude_mV=5., frequency_hz=f or 0., peaks=9, troughs=9)] * 2)
    empty = [[dict(joints=[], frequencies_hz=[], median_hz=None) for _ in range(3)] for _ in range(2)]
    return dict(id=task_id, kind=kind, family=family, status='ok', amplitude=amp, body_frequency=body(f) if f else empty,
                determined_edges=100, contradicting_total=25, compliance_before=.75, **extra)


def write(run, rows):
    (run/'results').mkdir(parents=True, exist_ok=True)
    for r in rows:
        sb.write_json(run/'results'/(r['id'] + '.json'), r)


def flip(task_id, family, members, edges, **kw):
    return result(task_id, 'flip', family, members=members, edges=edges, edges_flipped=edges, compliance_after=.75 + edges / 100.,
                  weight_fraction_of_contradicting_flipped=edges / 25., **kw)


def test_round2_uses_only_individually_safe_groups(tmp_path):
    m = masks()
    sign, reversal = polarity(m)
    contra, _ = ss.contradicting_mask(m['chemical'], sign, reversal)
    run = tmp_path/'run'
    rows = [flip('flip__pre__AVA', 'flip-pre', ['pre:AVA'], 6), flip('flip__pre__DA', 'flip-pre', ['pre:DA'], 5),
            flip('flip__pre__RMD', 'flip-pre', ['pre:RMD'], 4, f=None, cycles=(0., 0., 0.)),
            flip('flip__post__DA', 'flip-post', ['post:DA'], 3), flip('flip__all__contradicting', 'flip-control', ['all'], 25, f=None, cycles=(0., 0., 0.))]
    write(run, rows)
    safe = ss.individually_safe(run)
    assert [r['member'] for r in safe['pre']] == ['pre:AVA', 'pre:DA'] and [r['member'] for r in safe['post']] == ['post:DA']
    tasks, _ = ss.round2_tasks(run, contra, IDS)
    ids = {t['id']: t for t in tasks}
    assert 'combo__pre_safe_all' in ids and 'combo__post_safe_all' in ids and 'combo__union_safe_all' in ids
    assert ids['combo__pre_safe_all']['members'] == ['pre:AVA', 'pre:DA']
    assert ids['combo__union_safe_all']['edges'] == int(ss.union_mask(contra, IDS, ['pre:AVA', 'pre:DA', 'post:DA']).sum())
    assert all('RMD' not in t['id'] and 'RMD' not in ' '.join(t['members']) for t in tasks)
    (tmp_path/'empty-run'/'results').mkdir(parents=True)
    assert ss.round2_tasks(tmp_path/'empty-run', contra, IDS)[0] == []


def test_board_and_markdown(tmp_path):
    run = tmp_path/'run'
    rows = [result('baseline', 'baseline', 'baseline'),
            result('noise__edges-0.10__0', 'noise', 'noise', variant='edges-0.10', seed=0),
            result('noise__edges-0.10__1', 'noise', 'noise', variant='edges-0.10', seed=1, f=None, cycles=(0., 0., 0.)),
            flip('flip__pre__AVA', 'flip-pre', ['pre:AVA'], 6), flip('flip__pre__RMD', 'flip-pre', ['pre:RMD'], 4, f=None, cycles=(0., 0., 0.)),
            flip('flip__post__DA', 'flip-post', ['post:DA'], 3, cycles=(.002, .039, .013)),
            flip('flip__all__contradicting', 'flip-control', ['all'], 25, f=None, cycles=(0., 0., 0.)),
            flip('combo__pre_safe_all', 'combo-pre', ['pre:AVA'], 6)]
    write(run, rows)
    sb.write_json(run/'results'/'broken.json', dict(id='broken', status='error', error='boom'))
    board = ss.report(run)
    noise = board['noise']['edges-0.10']
    assert (noise['runs'], noise['rhythm_retained'], noise['gate_passed']) == (2, 1, 1)
    summary = board['flip_summary']
    assert summary['pre'] == dict(groups=2, pass_individually=1, rhythm_kept_but_gate_failed=0, lost=1, edges_in_passing_groups=6)
    assert summary['post']['rhythm_kept_but_gate_failed'] == 1 and board['task_errors'][0]['error'] == 'boom'
    assert summary['compliance_if_all_passing_groups_combined_untested']['pre'] == pytest.approx(.75 + 6 / 100)
    text = (run/'subspace.md').read_text()
    assert 'edges-0.10' in text and 'flip__all__contradicting' in text and 'combo__pre_safe_all' in text and 'LOST' in text
    (tmp_path/'nothing'/'results').mkdir(parents=True)
    assert ss.subspace_board(tmp_path/'nothing')['error'] == 'no baseline record'
