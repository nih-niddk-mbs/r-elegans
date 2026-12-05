import numpy as np
import pytest

pytest.importorskip('sklearn')
from scripts import peptide_scan as ps
from scripts import scan_forest as sf


def synthetic_rows(n=600, seed=0):
    rng = np.random.default_rng(seed)
    rows = []
    for i in range(n):
        u = rng.random(ps.D)
        ok = bool(u[0] > .6 and u[1] < .4)
        rows.append(dict(id='r%d' % i, shard=i % 2, batch=i//20, phase='A' if i < 300 else 'B', u=u.tolist(), values=ps.decode(u), control=ok,
                         total=1., active=[ok, ok, ok], rest_range=[5e-5 if ok else 3e-4], error=None))
    return rows


def test_load_dataset_builds_features_targets_and_groups():
    d = sf.load_dataset(synthetic_rows(100))
    assert d['X'].shape == (100, ps.D) and d['passed'].dtype == bool and d['groups'].shape == (100,)
    assert np.allclose(d['log_rest'][d['passed']], np.log10(5e-5)) and set(d['n_active']) <= {0, 3}


def test_forest_finds_the_two_informative_coordinates_and_the_boundary_and_correlation_summaries():
    rows = synthetic_rows(1500)
    d = sf.load_dataset(rows)
    r = sf.analyse(d, n_trees=60)
    imp = r['permutation_importance_average_precision']
    top = sorted(imp, key=imp.get, reverse=True)[:2]
    assert set(top) == {'g_RIS', 'g_URXR'} and r['classifier_cv']['auc'] > .9
    assert r['partial_dependence_on_passers']['g_RIS'][-1] > r['partial_dependence_on_passers']['g_RIS'][0]
    assert 0. < r['predicted_pass_fraction_of_uniform_cube'] < .5
    bf = sf.boundary_fractions(d['X'][d['passed']])
    assert set(bf) == {n for n, _, _ in ps.DIMS} and bf['g_RIS'][1] > 0.


def test_passer_correlations_report_strong_monotone_pairs_only():
    base = np.linspace(.1, 3., 40)
    vals = [dict({n: 1. for n, _, _ in ps.DIMS}, g_RIS=float(b), g_URXR=float(3.2 - b), tau_start=float(1. + .01*i)) for i, b in enumerate(base)]
    pairs = sf.passer_correlations(vals)
    names = {(a, b) for a, b, _ in pairs}
    assert ('g_RIS', 'g_URXR') in names and ps.DIMS[0][0] in {a for a, _ in names}
    assert all(abs(rho) >= .4 for _, _, rho in pairs)
