"""E195: which extra cue of the redundant case causes its failures? The nominal protocol plus every subset of the three extra events of `redundant` (start 32-34 s while running, stop 52-54 s at rest, start 74-76 s while running).

E193/E194: the best candidates pass the nominal case but fail redundant windows 2 and 3 (frequency 2.02-2.07 Hz against the 1.98 Hz limit) and the rest window (1.7-1.8e-4 rad; 3.3-3.6e-4 without the cue at 52-54 s); the windows and the
H1.2 metrics are the same in all subsets. One line per candidate and subset: active window flags, the largest regional frequency and the longest interpeak gap of each active window, and the rest-window joint range.
Forward runs of existing parameter sets; nothing is fitted.
"""
import argparse
from dataclasses import dataclass
from itertools import combinations
from pathlib import Path
import sys

import numpy as np

from r_elegans import behavior_control as bc
from scripts import controller_audit as ca
from scripts import peptide_evolve as pe
from scripts import peptide_scan as ps
from scripts.evo_timecourse import control_values

EXTRA = dict(early=(32., 34., 'start'), rest=(52., 54., 'stop'), late=(74., 76., 'start'))


@dataclass(frozen=True)
class WithEvents(bc.ControlProtocol):
    extras: tuple = ()

    def events(self):
        return super().events() + [EXTRA[e] for e in self.extras]


def subsets():
    return [c for k in range(len(EXTRA) + 1) for c in combinations(EXTRA, k)]


def format_line(m):
    """Flags, per-window largest regional frequency and longest gap, rest ranges of a metrics() result."""
    hz = '/'.join('-' if not any(f is not None for f in w['frequency_hz']) else '%.2f' % max(f for f in w['frequency_hz'] if f is not None) for w in m['on'])
    gap = '/'.join('%.2f' % max(w['maximum_interpeak_gap_s']) for w in m['on'])
    flags = ''.join('P' if w['passed'] else 'F' for w in m['on'])
    return '%-4s hz %-16s gap %-16s rest %s' % (flags, hz, gap, ' '.join('%.1e' % w['maximum_raw_joint_range_rad'] for w in m['off']))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--run-dir', type=Path, required=True)
    p.add_argument('--evo-dir', type=Path, required=True)
    p.add_argument('--space', choices=sorted(pe.SPACES), default='e190')
    p.add_argument('--ids', required=True, help='comma-separated candidate ids of the evolution files')
    a = p.parse_args()
    from scripts import benchmark_gpu_rollout as bg
    space = pe.SPACES[a.space]
    env = bg.setup(a.run_dir)
    runner = pe.make_runner(env, space)
    rows = {r['id']: r for r in ps.load_rows(a.evo_dir, 'evo-s*-i*-g*.jsonl')}
    names = a.ids.split(',')
    cands = [rows[i]['values'] for i in names]
    print('%-18s %-12s %s' % ('extra events', 'candidate', 'flags (windows 30-40, 68-78, 78-88), frequency, gap, rest 48-58 s'))
    for sub in subsets():
        protocol = WithEvents(extras=sub)
        case = 'nominal+' + '+'.join(sub) if sub else 'nominal-only'
        ca.register_protocol(runner, case, protocol, len(cands))
        _, t, angles, position, heading = runner.traces(case, cands)
        for i, n in enumerate(names):
            m = bc.metrics(dict(dense_time_s=t, dense_joints=angles[i], dense_position=position[i], dense_heading=heading[i]), protocol)
            print('%-18s %-12s %s' % ('+'.join(sub) or 'none', n, format_line(m)), flush=True)
    return 0


if __name__ == '__main__':
    sys.exit(main())
