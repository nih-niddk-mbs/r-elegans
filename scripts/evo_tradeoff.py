"""E197: trade-off table of an evolution run from its stored rows (no simulation): how many candidates pass the nominal case, the redundant case's active windows and its rest window, and are there candidates near both.

E196: 559 candidates pass all three redundant active windows and 1,833 nominal passers have rest and frequency margin, but no candidate passes the nominal and the redundant case together (best fitness 11.05). This counts the
combinations of (active windows passed, rest window passed) in the redundant case, lists the best candidates on each side of the trade-off with their nominal margin, and gives the rank correlation between the nominal and the
redundant rest range.
"""
import argparse
from pathlib import Path
import sys

import numpy as np

from scripts import peptide_scan as ps

REST_LIMIT = 1e-4


def usable(row, case):
    c = row['cases'].get(case)
    return c is not None and not c.get('error')


def rest_ok(c):
    return bool(c['rest_passed'][0]) if c.get('rest_passed') else c['rest_range'][0] <= REST_LIMIT


def spearman(x, y):
    if len(x) < 3:
        return float('nan')
    rx, ry = np.argsort(np.argsort(x)), np.argsort(np.argsort(y))
    return float(np.corrcoef(rx, ry)[0, 1])


def trade_off(rows):
    """Counts and candidate lists of the redundant case against the nominal case."""
    rows = [r for r in rows if usable(r, 'nominal') and usable(r, 'redundant')]
    table = np.zeros((4, 2), int)            # windows passed (0-3) x rest window passed (0/1) in the redundant case
    for r in rows:
        c = r['cases']['redundant']
        table[sum(c['active']), int(rest_ok(c))] += 1
    nominal = [r for r in rows if r['cases']['nominal']['control']]
    both = [r for r in nominal if r['cases']['redundant']['control']]
    windows = [r for r in rows if all(r['cases']['redundant']['active'])]
    rest = [r for r in rows if rest_ok(r['cases']['redundant'])]
    pair = [(r['cases']['nominal']['rest_range'][0], r['cases']['redundant']['rest_range'][0]) for r in nominal]
    return dict(n=len(rows), n_nominal=len(nominal), n_redundant=sum(1 for r in rows if r['cases']['redundant']['control']), n_both=len(both), table=table.tolist(),
                best_windows=sorted(windows, key=lambda r: r['cases']['redundant']['rest_range'][0])[:6],
                best_rest=sorted(rest, key=lambda r: (-sum(r['cases']['redundant']['active']), r['cases']['redundant']['total']))[:6],
                rank_correlation=spearman([p[0] for p in pair], [p[1] for p in pair]))


def line(r):
    n, c = r['cases']['nominal'], r['cases']['redundant']
    f2 = n['freq'][1][1] if len(n.get('freq', [])) > 1 and n['freq'][1] else float('nan')
    return '%s nominal control %s rest %.1e window 2 %.3f Hz | redundant windows %s rest %.1e fitness %.3f' % (r['id'], n['control'], n['rest_range'][0], f2, c['active'], c['rest_range'][0], r['fitness'])


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--out-dir', type=Path, required=True)
    a = p.parse_args()
    t = trade_off(ps.load_rows(a.out_dir, 'evo-s*-i*-g*.jsonl'))
    print('%d candidates with both cases; nominal control passes %d; redundant control passes %d; both %d' % (t['n'], t['n_nominal'], t['n_redundant'], t['n_both']))
    print('redundant case: candidates by active windows passed (rows 0-3) and rest window (columns: fails, passes):')
    for k, row in enumerate(t['table']):
        print('  %d windows: %6d %6d' % (k, row[0], row[1]))
    print('rank correlation of the nominal and redundant rest range among nominal passers: %.2f' % t['rank_correlation'])
    print('best with all three redundant windows passing (by redundant rest range):')
    print('\n'.join('  ' + line(r) for r in t['best_windows']) or '  none')
    print('best with the redundant rest window passing (most windows, then total):')
    print('\n'.join('  ' + line(r) for r in t['best_rest']) or '  none')
    return 0


if __name__ == '__main__':
    sys.exit(main())
