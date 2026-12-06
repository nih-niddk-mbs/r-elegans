"""E192: audit of two things the E181-E190 searches never measured, on chosen evolution candidates (and the unmodified network).

A1 controller-group test of the H1.2 qualification (behavior_control.control_report): block all outputs of one candidate group (sensory integrators, locomotor integrators, forward premotor, RIS) in the nominal
case and compare with the intact candidate. CAUSAL = the first active window still passes (baseline movement kept) and control is lost with margin (a failing active window, or a rest range at least 3 times the intact one);
control lost only by the rest range crossing the 1e-4 rad limit is 'marginal' (E192 correction). Outputs are blocked by scaling every chemical edge leaving a cell and its gap
junctions by --scale (log offsets as in E185, not the mask of the qualification worker); the cell's inputs and voltage are untouched. Nominal case only: a group that is not causal here is not causal in the panel.
A3 rest floor: the redundant case with and without its NaCl cue at 52-54 s (the nominal rest window has no cue at rest). A rest range that stays about the same without the cue is not cue-evoked movement.
Forward runs of existing parameter sets; nothing is fitted.
"""
import argparse
from dataclasses import dataclass
import math
from pathlib import Path
import sys

import numpy as np

from scripts import peptide_evolve as pe
from scripts import peptide_scan as ps
from scripts import twitch_lesion as tl
from scripts.evo_timecourse import control_values


def block_vector(chem_idx, gap_idx, sizes, ids, cells, scale):
    """Joint-fit offset vector scaling all wired outputs of the named cells by `scale`."""
    return sum((tl.cell_lesion_vector(chem_idx, gap_idx, sizes, ids.index(c), math.log(scale)) for c in cells), np.zeros(sum(sizes)))


def lesion_layout(masks):
    """chem_idx, gap_idx and segment sizes of the joint-fit coordinate vector."""
    chem_idx = np.nonzero(masks['chemical'])
    gap_idx = np.nonzero(np.triu(np.asarray(masks['gap']), 1))
    return chem_idx, gap_idx, (int(np.asarray(masks['channels']).sum()), chem_idx[0].size, gap_idx[0].size)


def summarize_row(m):
    return dict(control=bool(m['control_passed']), initial=bool(m['initial_movement_passed']), active=[bool(w['passed']) for w in m['on']],
                rest=[float(w['maximum_raw_joint_range_rad']) for w in m['off']])


def verdict(intact, blocked, margin=3.):
    """Label of a blocked row against the intact row of the same candidate; control lost only through a rest range within `margin` times the intact one with all windows passing is 'marginal'."""
    if not intact['control']:
        return 'n/a (intact fails control)'
    if not blocked['initial']:
        return 'baseline lost'
    if blocked['control']:
        return 'no effect'
    if all(blocked['active']) and max(blocked['rest']) < margin*max(intact['rest']):
        return 'marginal (rest range at the limit)'
    return 'CAUSAL'


def register_protocol(runner, case, protocol, n):
    """Cache a rollout of a custom protocol under `case` so that runner.traces(case, ...) uses it."""
    from r_elegans import behavior_control as bc
    from scripts import behavior_scoreboard as sb
    from scripts import benchmark_gpu_rollout as bg
    run = sb.make_run(dict(runner.env['run_ctx'], world=bc.bath_schedule(protocol)), .002, .1, 0., False, peptide=runner.bank)
    runner.cache[(case, n)] = (protocol, run, bg.batched_chunk(run.liquid_step, record=(1, 6, 7)))


def redundant_without_rest_stop():
    from r_elegans import behavior_control as bc

    @dataclass(frozen=True)
    class RedundantNoRestStop(bc.ControlProtocol):
        def events(self):
            return [e for e in super().events() if not (e[2] == 'stop' and 50. <= e[0] < 56.)]
    return RedundantNoRestStop(redundant=True)


def run_metrics(runner, case, vals, extra=None):
    from r_elegans import behavior_control as bc
    protocol, t, angles, position, heading = runner.traces(case, vals, extra=extra)
    return [summarize_row(bc.metrics(dict(dense_time_s=t, dense_joints=angles[i], dense_position=position[i], dense_heading=heading[i]), protocol)) for i in range(len(vals))]


def fmt_rest(x):
    return ' '.join('%.1e' % r for r in x)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--run-dir', type=Path, required=True)
    p.add_argument('--evo-dir', type=Path, required=True)
    p.add_argument('--space', choices=sorted(pe.SPACES), default='e190')
    p.add_argument('--ids', required=True, help='comma-separated candidate ids of the evolution files')
    p.add_argument('--scale', type=float, default=1e-4)
    a = p.parse_args()
    from r_elegans import behavior_control as bc
    from scripts import benchmark_gpu_rollout as bg
    space = pe.SPACES[a.space]
    env = bg.setup(a.run_dir)
    runner = pe.make_runner(env, space)
    ids = list(env['masks']['ids'])
    layout = lesion_layout(env['masks'])
    rows = {r['id']: r for r in ps.load_rows(a.evo_dir, 'evo-s*-i*-g*.jsonl')}
    names = ['control'] + a.ids.split(',')
    cands = [control_values(space)] + [rows[i]['values'] for i in a.ids.split(',')]
    zero = np.zeros(sum(layout[2]))
    variants = [('intact', zero)] + [(g, block_vector(*layout, ids, cells, a.scale)) for g, cells in bc.CONTROL_GROUPS.items()]
    members = [(n, v, c) for n, c in zip(names, cands) for v in variants]
    out = run_metrics(runner, 'nominal', [c for _, _, c in members], extra=[v[1] for _, v, _ in members])
    print('A1 controller-group block, nominal case, outputs of the group x %g' % a.scale)
    print('%-14s %-22s %-7s %-7s %-16s %-14s %s' % ('candidate', 'blocked group', 'control', 'window1', 'active flags', 'rest range', 'verdict'))
    intact = {}
    for (n, v, _), r in zip(members, out):
        if v[0] == 'intact':
            intact[n] = r
        print('%-14s %-22s %-7s %-7s %-16s %-14s %s' % (n, v[0], r['control'], r['initial'], r['active'], fmt_rest(r['rest']), '' if v[0] == 'intact' else verdict(intact[n], r)))
    nominal_rest = {n: intact[n]['rest'] for n in names}
    protocol = redundant_without_rest_stop()
    register_protocol(runner, 'redundant-no-rest-stop', protocol, len(cands))
    print('\nA3 rest window 48-58 s of the redundant case with and without the NaCl cue at 52-54 s (nominal rest range from A1: no cue at rest)')
    print('%-14s %-13s %-13s %-13s %s' % ('candidate', 'nominal', 'redundant', 'no rest cue', 'active flags redundant / without'))
    full = run_metrics(runner, 'redundant', cands)
    without = run_metrics(runner, 'redundant-no-rest-stop', cands)
    for n, f, w in zip(names, full, without):
        print('%-14s %-13s %-13s %-13s %s / %s' % (n, fmt_rest(nominal_rest[n]), fmt_rest(f['rest']), fmt_rest(w['rest']), f['active'], w['active']))
    return 0


if __name__ == '__main__':
    sys.exit(main())
