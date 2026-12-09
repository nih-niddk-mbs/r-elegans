"""E231: what sets the 0.12-0.15 Hz mode of the E228 winners?

Re-runs a candidate of `final-s<k>.json` (head intact) for 90 s together with single changes of its coordinates and reports, for the window 30-90 s (1/60 Hz resolution, dominant frequency searched from 0.05 Hz), the dominant frequency, joint coverage, mean amplitude, lag proxy at that frequency, active B cells and speed:
  reference         the candidate itself;
  reset <name>      one coordinate set back to the parent value (1; for prop_B the baseline gain x1);
  <name> off        the proprioceptive gain to the B cells set to 0 (open loop), halved and doubled; the B-B gap junctions, the B-B chemical block and the B<-interneuron block (includes AVB) at 0.01.
All conditions of all candidates run in one batch. Read-only; nothing is fitted.
"""
import argparse
import json
from pathlib import Path
import sys

import numpy as np

from scripts import benchmark_gpu_rollout as bg
from scripts import cord_evolve as ce

WINDOW = ((30., 90.),)


def conditions(values):
    """(name, values) of the reference and the single changes of one candidate's coordinates."""
    out = [('reference', dict(values))]
    out += [('reset ' + name, dict(values, **{name: 1.})) for name, _, _ in ce.DIMS]
    for label, name, value in (('prop_B off', 'prop_B', 0.), ('prop_B x0.5', 'prop_B', values['prop_B']*.5), ('prop_B x2', 'prop_B', values['prop_B']*2.),
                               ('gap_BB off', 'gap_BB', .01), ('gap_BI off', 'gap_BI', .01), ('blk_BB off', 'blk_BB', .01), ('blk_BI off', 'blk_BI', .01)):
        out.append((label, dict(values, **{name: value})))
    return out


def describe(name, row, ref):
    w = row['windows'][0]
    p = w['profile']
    if p is None:
        return '   %-14s no spectral peak or non-finite' % name
    r = ref['windows'][0]['profile']
    return '   %-14s f %.3f Hz (x%.2f) cov %.2f amp %.3f (x%.2f) plag %+.3f cells %d speed %+.4f BL/s' % (
        name, p['frequency'], p['frequency']/max(r['frequency'], 1e-9), p['coverage'], p['amp_mean'], p['amp_mean']/max(r['amp_mean'], 1e-9), p['lag'], w['n_b_v5'], w['speed_BL_s'])


def main():
    from scripts import cord_coupled as cc
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--run-dir', type=Path, required=True)
    p.add_argument('--cord-dir', type=Path, required=True)
    p.add_argument('--titration-dir', type=Path, required=True)
    p.add_argument('--out-dir', type=Path, required=True)
    p.add_argument('--ids', required=True, help='comma-separated candidate ids of the final tables (at most two: 25 conditions each in one batch of 64)')
    a = p.parse_args()
    a.out_dir.mkdir(parents=True, exist_ok=True)
    wanted = a.ids.split(',')
    found = {}
    for path in sorted(a.cord_dir.glob('final-s*.json')):
        for r in json.loads(path.read_text()):
            if r['id'] in wanted:
                found[r['id']] = r['values']
    missing = [w for w in wanted if w not in found]
    if missing:
        sys.exit('ids not in the final tables: %s' % missing)
    env = bg.setup(a.run_dir)
    tables = [json.loads(path.read_text()) for path in sorted(a.titration_dir.glob('titration-s*.json'))]
    layout = cc.TitratedLayout(env['masks'], {n: v for n, v in cc.select_best(tables).items() if v[1] >= 3})
    plan = [(w, name, v) for w in wanted for name, v in conditions(found[w])]
    if len(plan) > ce.BATCH:
        sys.exit('%d conditions exceed the batch of %d' % (len(plan), ce.BATCH))
    run, chunk = ce.make_run(env, layout, False)
    rows = ce.evaluate(env, run, chunk, layout, [v for _, _, v in plan], 90., WINDOW, size=len(plan), objective='wave3')
    for w in wanted:
        idx = [i for i, (c, _, _) in enumerate(plan) if c == w]
        print('== %s (head intact; window 30-90 s)' % w)
        for i in idx:
            print(describe(plan[i][1], rows[i], rows[idx[0]]), flush=True)
    (a.out_dir/'slow-mode-origin.json').write_text(json.dumps([dict(id=c, condition=n, row=r) for (c, n, _), r in zip(plan, rows)]))
    return 0


if __name__ == '__main__':
    sys.exit(main())
