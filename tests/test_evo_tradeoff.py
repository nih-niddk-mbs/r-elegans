import numpy as np
import pytest

from scripts import evo_tradeoff as et


def case(control, rest, active=(False, False, False), total=1., freq=None):
    return dict(control=control, rest_range=[rest], rest_passed=[rest <= 1e-4], active=list(active), total=total, freq=freq or [[1.9, 1.92], [1.9, 1.9], [1.9, 1.9]])


def row(i, nominal, redundant, fitness=11.):
    return dict(id=i, fitness=fitness, cases=dict(nominal=nominal, redundant=redundant))


def test_trade_off_counts_window_and_rest_combinations_and_lists_the_best_on_each_side():
    rows = [row('a', case(True, 9e-5), case(False, 1.3e-4, (True, True, True))),
            row('b', case(True, 5e-5), case(False, 8e-5, (True, False, False))),
            row('c', case(False, 2e-4), case(True, 5e-5, (True, True, True))),
            row('d', case(True, 6e-5), case(False, 3e-4, (True, True, True))),
            row('e', case(True, 7e-5), dict(error='x', control=False, total=1e9))]
    t = et.trade_off(rows)
    assert t['n'] == 4 and t['n_nominal'] == 3 and t['n_redundant'] == 1 and t['n_both'] == 0
    assert t['table'][3] == [2, 1] and t['table'][1] == [0, 1] and sum(map(sum, t['table'])) == 4
    assert [r['id'] for r in t['best_windows']] == ['c', 'a', 'd'] and [r['id'] for r in t['best_rest']][:2] == ['c', 'b']
    assert et.line(rows[0]).startswith('a nominal control True rest 9.0e-05 window 2 1.900 Hz')


def test_spearman_is_one_for_monotone_data_and_nan_for_too_few_points():
    assert et.spearman([1, 2, 3, 4], [10, 20, 30, 100]) == pytest.approx(1.) and et.spearman([1, 2, 3, 4], [4, 3, 2, 1]) == pytest.approx(-1.)
    assert np.isnan(et.spearman([1, 2], [2, 1]))
