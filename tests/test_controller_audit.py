import numpy as np

from r_elegans import behavior_control as bc
from scripts import controller_audit as ca


def test_block_vector_scales_only_edges_leaving_the_named_cells_and_their_gap_pairs():
    ids = ['A', 'B', 'C']
    chem_idx = (np.array([1, 2, 0]), np.array([0, 0, 2]))   # (post, pre): A->B, A->C, C->A
    gap_idx = (np.array([0, 1]), np.array([1, 2]))
    sizes = (2, 3, 2)
    v = ca.block_vector(chem_idx, gap_idx, sizes, ids, ['A'], .01)
    assert np.allclose(v[:2], 0) and np.allclose(v[2:5], [np.log(.01), np.log(.01), 0.]) and np.allclose(v[5:], [np.log(.01), 0.])
    both = ca.block_vector(chem_idx, gap_idx, sizes, ids, ['A', 'C'], .01)
    assert np.allclose(both[2:5], [np.log(.01)]*2 + [np.log(.01)])


def test_verdict_separates_causal_marginal_no_effect_baseline_lost_and_failing_intact():
    ok = dict(control=True, initial=True, active=[True]*3, rest=[9.9e-5])
    lost = dict(control=False, initial=True, active=[True, False, False], rest=[9e-5])
    assert ca.verdict(ok, lost) == 'CAUSAL'
    assert ca.verdict(ok, dict(control=False, initial=True, active=[True]*3, rest=[1.1e-4])).startswith('marginal')
    assert ca.verdict(ok, dict(control=False, initial=True, active=[True]*3, rest=[4e-4])) == 'CAUSAL'
    assert ca.verdict(ok, dict(ok)) == 'no effect'
    assert ca.verdict(ok, dict(control=False, initial=False, active=[False]*3, rest=[1e-5])) == 'baseline lost'
    assert ca.verdict(dict(ok, control=False), lost).startswith('n/a')


def test_redundant_without_rest_stop_drops_only_the_stop_at_rest():
    full = bc.ControlProtocol(redundant=True).events()
    cut = ca.redundant_without_rest_stop().events()
    assert (52., 54., 'stop') in full and (52., 54., 'stop') not in cut
    assert [e for e in full if e != (52., 54., 'stop')] == cut and (40., 42., 'stop') in cut
    assert ca.redundant_without_rest_stop().windows() == bc.ControlProtocol(redundant=True).windows()
