"""E184: what do the 17,800 E181 evaluations say about which coordinates matter? Random forest and descriptive analysis of the explore rows (no simulation, no GPU).

Features: the unit-cube coordinates of the E181 search (u; gains below 0.2 are exactly 0). Targets: nominal control passed (classification), log10 of the largest rest-window range (regression),
number of active windows that pass. Rows come from the unbiased phase A and from the phase-B resampling around the best candidates, so the data are strongly selected: the models describe the neighbourhood
that was searched, not the whole cube, and they know nothing about the redundant case (only 194 stage-2 candidates, all failing). Cross-validation is grouped by blocks of batches and by shard, which reduces
leakage between lineages but does not remove it. Needs numpy, scipy and scikit-learn only; run it in an environment that has them (the repository's jax environment is not needed).
"""
import argparse
import json
from pathlib import Path
import sys

import numpy as np

from scripts import peptide_scan as ps


def load_dataset(rows):
    rows = [r for r in rows if r.get('u') is not None and not r.get('error') and r.get('rest_range')]
    return dict(
        X=np.array([r['u'] for r in rows], float),
        passed=np.array([bool(r['control']) for r in rows]),
        log_rest=np.log10(np.clip([max(r['rest_range']) for r in rows], 1e-7, 1.)),
        n_active=np.array([sum(bool(f) for f in r['active']) for r in rows]),
        groups=np.array([r['shard']*100000 + r['batch']//10 for r in rows]),
        shard=np.array([r['shard'] for r in rows]),
        phase=np.array([r.get('phase', '?') for r in rows]),
        values=[r['values'] for r in rows])


def boundary_fractions(X_passers, margin=.03):
    """Per coordinate: share of passers within `margin` of the lower and the upper end of the unit range (search-limit indicator)."""
    return {name: (float(np.mean(X_passers[:, k] < margin)), float(np.mean(X_passers[:, k] > 1. - margin))) for k, (name, _, _) in enumerate(ps.DIMS)}


def passer_correlations(values, threshold=.4):
    """Spearman correlations between the (log) values of the coordinates among passers; pairs with |rho| >= threshold."""
    from scipy.stats import spearmanr
    names = [d[0] for d in ps.DIMS]
    m = np.array([[v[n] for n in names] for v in values], float)
    keep = [k for k in range(len(names)) if np.ptp(m[:, k]) > 0]
    out = []
    for i, a in enumerate(keep):
        for b in keep[i + 1:]:
            rho = spearmanr(m[:, a], m[:, b]).statistic
            if np.isfinite(rho) and abs(rho) >= threshold:
                out.append((names[a], names[b], float(rho)))
    return sorted(out, key=lambda t: -abs(t[2]))


def partial_dependence(model, background, k, grid):
    """Mean predicted pass probability when coordinate k is set to each grid value (other coordinates as in the background rows)."""
    out = []
    for g in grid:
        b = background.copy()
        b[:, k] = g
        out.append(float(model.predict_proba(b)[:, 1].mean()))
    return out


def analyse(data, seed=0, folds=5, n_trees=300):
    from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
    from sklearn.inspection import permutation_importance
    from sklearn.metrics import average_precision_score, roc_auc_score
    from sklearn.model_selection import GroupKFold
    X, y = data['X'], data['passed']
    names = [d[0] for d in ps.DIMS]
    clf = lambda: RandomForestClassifier(n_estimators=n_trees, min_samples_leaf=3, class_weight='balanced_subsample', n_jobs=-1, random_state=seed)
    reg = lambda: RandomForestRegressor(n_estimators=n_trees, min_samples_leaf=3, n_jobs=-1, random_state=seed)
    report = dict(n=int(len(X)), n_pass=int(y.sum()), n_phase_a=int(np.sum(data['phase'] == 'A')), n_phase_a_pass=int(np.sum((data['phase'] == 'A') & y)))
    scores, perm = [], np.zeros(len(names))
    n_perm = 0
    for tr, te in GroupKFold(n_splits=folds).split(X, y, data['groups']):
        if y[tr].sum() < 5 or y[te].sum() < 1:
            continue
        m = clf().fit(X[tr], y[tr])
        p = m.predict_proba(X[te])[:, 1]
        scores.append((roc_auc_score(y[te], p), average_precision_score(y[te], p), float(y[te].mean())))
        perm += permutation_importance(m, X[te], y[te], scoring='average_precision', n_repeats=5, random_state=seed, n_jobs=-1).importances_mean
        n_perm += 1
    report['classifier_cv'] = dict(folds_used=len(scores), auc=float(np.mean([s[0] for s in scores])) if scores else None,
                                   average_precision=float(np.mean([s[1] for s in scores])) if scores else None, base_rate=float(y.mean()))
    report['permutation_importance_average_precision'] = {n: float(v/max(n_perm, 1)) for n, v in zip(names, perm)}
    cross = {}
    for a, b in ((0, 1), (1, 0)):
        tr, te = data['shard'] == a, data['shard'] == b
        if y[tr].sum() >= 5 and y[te].sum() >= 1:
            m = clf().fit(X[tr], y[tr])
            p = m.predict_proba(X[te])[:, 1]
            cross['train_shard_%d_test_shard_%d' % (a, b)] = dict(auc=float(roc_auc_score(y[te], p)), average_precision=float(average_precision_score(y[te], p)))
    report['cross_shard'] = cross
    full = clf().fit(X, y)
    report['impurity_importance'] = {n: float(v) for n, v in zip(names, full.feature_importances_)}
    r2 = []
    for tr, te in GroupKFold(n_splits=folds).split(X, y, data['groups']):
        r2.append(float(reg().fit(X[tr], data['log_rest'][tr]).score(X[te], data['log_rest'][te])))
    report['log_rest_range_r2_cv'] = float(np.mean(r2))
    background = X[y][:300]
    grid = np.linspace(0., 1., 11)
    report['partial_dependence_on_passers'] = {n: partial_dependence(full, background, k, grid) for k, n in enumerate(names)} if len(background) else {}
    rng = np.random.default_rng(seed)
    report['predicted_pass_fraction_of_uniform_cube'] = float(np.mean(full.predict_proba(rng.random((100000, X.shape[1])))[:, 1] > .5))
    if y.sum():
        report['boundary_fractions_of_passers'] = boundary_fractions(X[y])
        report['passer_correlations'] = passer_correlations([v for v, ok in zip(data['values'], y) if ok])
    return report


def print_report(r):
    print('rows %d, nominal passers %d (phase A: %d of %d)' % (r['n'], r['n_pass'], r['n_phase_a_pass'], r['n_phase_a']))
    c = r['classifier_cv']
    print('classifier, grouped CV: folds %s, AUC %s, average precision %s (base rate %.3f)' % (c['folds_used'], None if c['auc'] is None else round(c['auc'], 3), None if c['average_precision'] is None else round(c['average_precision'], 3), c['base_rate']))
    print('cross-shard:', {k: {a: round(b, 3) for a, b in v.items()} for k, v in r['cross_shard'].items()})
    print('regression of log10(rest range), grouped CV R2: %.3f' % r['log_rest_range_r2_cv'])
    print('predicted pass fraction of a uniform cube sample: %.5f' % r['predicted_pass_fraction_of_uniform_cube'])
    print('importance (permutation, average precision) | impurity | passers at lower/upper 3 percent of the range')
    bf = r.get('boundary_fractions_of_passers', {})
    for n, v in sorted(r['permutation_importance_average_precision'].items(), key=lambda t: -t[1]):
        lo, hi = bf.get(n, (0., 0.))
        print('  %-12s %+.4f | %.3f | %3.0f%% / %3.0f%%' % (n, v, r['impurity_importance'][n], 100*lo, 100*hi))
    print('partial dependence of the predicted pass probability on each coordinate (u = 0, 0.1, ... 1), other coordinates from passers:')
    for n, v in r['partial_dependence_on_passers'].items():
        print('  %-12s %s' % (n, ' '.join('%.2f' % x for x in v)))
    print('correlations among passers (|rho| >= 0.4):')
    for a, b, rho in r.get('passer_correlations', [])[:20]:
        print('  %-12s %-12s %+.2f' % (a, b, rho))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--scan-dir', type=Path, required=True, help='E181 output directory (explore-*.jsonl)')
    p.add_argument('--out', type=Path)
    p.add_argument('--trees', type=int, default=300)
    a = p.parse_args()
    data = load_dataset(ps.load_rows(a.scan_dir, 'explore-*.jsonl'))
    report = analyse(data, n_trees=a.trees)
    print_report(report)
    (a.out or a.scan_dir/'forest-report.json').write_text(json.dumps(report, indent=1))
    return 0


if __name__ == '__main__':
    sys.exit(main())
