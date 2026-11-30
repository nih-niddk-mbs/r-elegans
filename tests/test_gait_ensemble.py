import json
from pathlib import Path

import numpy as np
import pytest

from scripts import behavior_scoreboard as sb
from scripts import gait_ensemble as ge
from scripts import gait_sensitivity as gs
from scripts import gait_subspace as ss
from tests import test_behavior_scoreboard as tb
from tests import test_gait_subspace as tg

IDS = tg.IDS
orig_sampling = ge.sampling_tasks


def result(freq=1.87, cycles=(.0050, .039, .013), **spec_fields):
    r = tg.result('x', 'sample40', 'x', f=freq, cycles=cycles)
    r.update(spec_fields)
    return r


def test_record_metrics_margins_and_lost():
    m = ge.record_metrics(result(freq=1.87, cycles=(.0050, .039, .013)))
    assert m['gate_passed'] and m['freq_margin_hz'] == pytest.approx(.11) and m['tail_margin_rad'] == pytest.approx(.002)
    assert m['margin'] == pytest.approx(min(1.1, .002 / .0015))
    thin = ge.record_metrics(result(cycles=(.0032, .039, .013)))
    assert thin['margin'] == pytest.approx(.0002 / .0015)
    near_edge = ge.record_metrics(result(freq=1.629))
    assert near_edge['margin'] == pytest.approx(.09)
    lost = ge.record_metrics(result(freq=None, cycles=(0., 0., 0.)))
    assert lost['lost'] and lost['margin'] is None and not ge.acceptable(lost, 0.)
    assert ge.acceptable(m, .3) and not ge.acceptable(thin, .3) and not ge.acceptable(near_edge, .3)


def test_prefix_sizes_and_choice():
    assert ge.prefix_sizes(33) == [33, 25, 17, 9, 5, 1] and ge.prefix_sizes(1) == [1] and ge.prefix_sizes(2) == [2, 1]
    base = dict(members=['pre:A'], edges=[[0, 1]], cca1=.03)
    ordered = [[2, 3], [4, 5], [6, 7], [1, 2]]
    tasks = ge.completion_prefixes(base, ordered, 1)
    assert [t['id'] for t in tasks] == [f'prefix__r1__{k:03d}' for k in ge.prefix_sizes(4)]
    assert tasks[-1]['spec']['edges'] == [[0, 1], [2, 3]] and tasks[0]['spec']['edges'] == [[0, 1]] + ordered
    records = {'prefix__r1__004': dict(tg.result('a', 'sample40', 'x', f=None, cycles=(0., 0., 0.))),
               'prefix__r1__003': tg.result('a', 'sample40', 'x', cycles=(.0050, .039, .013)), 'prefix__r1__002': tg.result('a', 'sample40', 'x')}
    assert ge.pick_prefix(records, 1, ordered, .3) == 3
    assert ge.pick_prefix({}, 1, ordered, .3) == 0


def test_choose_delta_prefers_largest_margin_then_smaller_shift():
    records = {}
    for delta in ge.CCA1_GRID:
        freq = 1.63 + 2.5 * delta                                     # 1.58 .. 1.83: low shifts fail the band
        records[f'cca1__{delta:+.2f}'] = tg.result('x', 'sample40', 'x', f=freq, cycles=(.0050, .039, .013))
    best = ge.choose_delta(records)
    margins = {d: ge.record_metrics(records[f'cca1__{d:+.2f}'])['margin'] for d in ge.CCA1_GRID if ge.record_metrics(records[f'cca1__{d:+.2f}'])['gate_passed']}
    assert best[0] == max(margins, key=lambda d: (margins[d], -abs(d))) and best[1] == pytest.approx(max(margins.values()))
    assert ge.record_metrics(records['cca1__-0.02'])['gate_passed'] is False
    assert ge.choose_delta({}) is None


def test_sampling_tasks_unique_seeds_and_subspace_noise():
    base = dict(members=['pre:A'], edges=[], cca1=.03)
    tasks = ge.sampling_tasks(base, per_pair=4)
    assert len(tasks) == 4 * len(ge.SAMPLING_GRID) and len({t['id'] for t in tasks}) == len(tasks) and len({t['seed'] for t in tasks}) == len(tasks)
    assert all(t['spec']['members'] == ['pre:A'] and 'noise' in t['spec'] for t in tasks)
    m = tg.masks()
    ci = np.nonzero(m['channels'])
    a = ci[0].size
    rmd_rows = np.isin(ci[0], ss.rmd_cells(IDS))
    o = ge.sample_offsets(m, .05, .10, 3)
    assert not o[:a][rmd_rows].any() and o[:a][~rmd_rows].any() and o[a:].any()
    assert np.array_equal(o, ge.sample_offsets(m, .05, .10, 3)) and not np.array_equal(o, ge.sample_offsets(m, .05, .10, 4))
    assert not ge.sample_offsets(m, 0., .10, 3)[a:].any() and not ge.sample_offsets(m, .05, 0., 3)[:a].any()


def test_flip_mask_and_compliance_with_explicit_edges():
    m = tg.masks()
    sign, reversal = tg.polarity(m)
    contra, determined = ss.contradicting_mask(m['chemical'], sign, reversal)
    spec = dict(members=['pre:AVA'], edges=[])
    base = ge.flip_mask_for(spec, contra, IDS)
    extra = next(tuple(e) for e in np.argwhere(contra & ~base))
    both = ge.flip_mask_for(dict(members=['pre:AVA'], edges=[list(extra), [0, 0]]), contra, IDS)     # [0, 0] is not a contradicting edge
    assert both.sum() == base.sum() + 1 and both[extra] and not both[0, 0]
    assert ge.compliance_of(dict(members=[], edges=[]), contra, determined, IDS) == pytest.approx(1 - contra.sum() / determined.sum())
    assert ge.compliance_of(dict(members=['pre:AVA'], edges=[list(extra)]), contra, determined, IDS) > ge.compliance_of(spec, contra, determined, IDS)


def case_record(case, freq=1.87, cycles=(.0050, .039, .013)):
    return tb.held() if case == 'held-voltage' else tb.record(name=case, freq=freq, cycles=cycles)


def fake_eval(spec_row, poison, weak):
    spec = spec_row['spec']
    edges = {tuple(e) for e in spec.get('edges', [])}
    freq = 1.64 + 2.5 * spec.get('cca1', 0.)
    cycles = (.0060, .039, .013)            # tail margin saturates, so the frequency margin decides the CCA1 choice
    lost = bool(edges & poison)
    if edges & weak:
        cycles = (.0020, .039, .013)
    noise = spec.get('noise')
    if noise and noise['sigma_edges'] + noise['sigma_dens'] >= .15:
        lost = lost or noise['seed'] % 2 == 0
    if lost:
        return tg.result('x', 'sample40', 'x', f=None, cycles=(0., 0., 0.))
    if spec_row['kind'] == 'case':
        return case_record(spec_row['case'], freq, cycles)
    return tg.result('x', 'sample40', 'x', f=freq, cycles=cycles)


def test_pipeline_finds_the_right_delta_edges_and_members(tmp_path, monkeypatch):
    m = tg.masks(5)
    sign, reversal = tg.polarity(m, 6)
    contra, determined = ss.contradicting_mask(m['chemical'], sign, reversal)
    members = ['pre:AVA', 'post:DA']
    flipped = ge.flip_mask_for(dict(members=members, edges=[]), contra, IDS)
    remaining = [tuple(map(int, e)) for e in np.argwhere(contra & ~flipped)]
    assert len(remaining) >= 4
    poison, weak = {remaining[0]}, {remaining[1]}
    good = set(remaining) - poison - weak
    monkeypatch.setattr(ge, 'polarity_arrays', lambda run_dir: (m, sign, reversal, contra, determined))
    monkeypatch.setattr(ge, 'sampling_tasks', lambda base: orig_sampling(base, per_pair=3))
    run = tmp_path/'run'
    (run/'results').mkdir(parents=True)

    def fake_execute(run_dir, tasks, module, cpu, allowance_end, retry_errors, started):
        for t in tasks:
            if not (Path(run_dir)/'results'/f"{t['id']}.json").exists():
                rec = fake_eval(t, poison, weak)
                rec.update(t, status='ok', compliance=ge.compliance_of(t['spec'], contra, determined, IDS), edges_flipped=0)
                sb.write_json(Path(run_dir)/'results'/f"{t['id']}.json", rec)
        return dict(finished=len(tasks), errors=0, abort_reason=None)
    monkeypatch.setattr(gs, 'execute', fake_execute)
    decisions, base = ge.run_stages(run, members, ['cpu'], float('inf'), 0., False)
    assert decisions['errors'] == [] and base['cca1'] == pytest.approx(.06)          # the fake band centre: freq = 1.64 + 2.5 * delta
    accepted = {tuple(e) for e in base['edges']}
    assert accepted == good                                              # poison and weak edges are rejected, everything else accepted
    assert decisions['stages']['stage2']['compliance'] == pytest.approx(ge.compliance_of(base, contra, determined, IDS))
    records = ge.load_records(run)
    assert any(k.startswith('final__base__') for k in records) and sum(k.startswith('sample__') for k in records) == 3 * len(ge.SAMPLING_GRID)
    board = ge.report(run)
    assert board['stage1']['e071_control']['e071_style_pass'] is True and board['stage5_validation']['base']['e071_style_pass'] is True
    text = (run/'ensemble.md').read_text()
    assert '## Stage 1' in text and '## Stage 2' in text and '## Stage 4' in text and '## Stage 5' in text
    assert json.loads((run/'decisions.json').read_text())['final_base']['cca1'] == base['cca1']



def test_top_members_filters_failures_and_orders_by_margin():
    records = {}
    for i, cycles in enumerate([(.0050, .039, .013), (.0040, .039, .013), (.0020, .039, .013), (.0045, .039, .013)]):
        r = tg.result('x', 'sample40', 'x', cycles=cycles)
        r['spec'] = dict(members=[], edges=[], cca1=0., noise=dict(sigma_edges=.02, sigma_dens=.05, seed=i))
        records[f'sample__0__{i:04d}'] = r
    order = ge.top_members(records, 3)
    assert order == ['sample__0__0000', 'sample__0__0003', 'sample__0__0001']
    tasks = ge.validation_tasks(dict(members=[], edges=[], cca1=0.), records, 2)
    assert len(tasks) == 3 * len(sb.CASES) and tasks[0]['id'].startswith('final__base__') and tasks[-1]['spec']['noise']['seed'] == 3
