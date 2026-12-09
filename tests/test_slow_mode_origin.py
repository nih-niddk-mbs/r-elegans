import pytest

from scripts import cord_evolve as ce
from scripts import slow_mode_origin as so


def test_conditions_change_one_coordinate_at_a_time_and_fit_two_candidates_in_one_batch():
    values = {n: 2. for n, _, _ in ce.DIMS}
    values['prop_B'] = 100.
    conds = so.conditions(values)
    assert len(conds) == 25 and 2*len(conds) <= ce.BATCH and conds[0][0] == 'reference'
    assert values['prop_B'] == 100. and values['gap_BB'] == 2.
    by = dict(conds)
    assert by['reset blk_BI']['blk_BI'] == 1. and by['reset blk_BI']['gap_BB'] == 2.
    assert by['prop_B off']['prop_B'] == 0. and by['prop_B x2']['prop_B'] == 200. and by['prop_B x0.5']['prop_B'] == 50.
    assert by['blk_BI off']['blk_BI'] == pytest.approx(.01)
    assert all(sum(v[n] != values[n] for n in values) <= 1 for _, v in conds)
