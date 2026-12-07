"""E198: export dense traces of chosen evolution candidates (and the unmodified network) for visualization (`scripts/render_traces.py`).

Forward runs of existing parameter sets in protocol cases (named cases, or 'ev:early+rest' = the nominal protocol plus extra events of the redundant case); nothing is fitted. One compressed .npz per candidate and case with
the joint angles (full rate and every `stride`-th step), body pose, all neuron voltages, muscle activation, the RMDR gate (index 4), the calcium indicator of every neuron, the chemical receptor occupancies, the
peptide sender levels and group drives, the effective chemical and gap synapse strengths of the run's network, release thresholds and slopes, the cue schedule, the criterion windows and the H1.2 metrics of the run.
Optionally the outputs of one controller group are blocked (`--block`, as in E192).
"""
import argparse
import json
from pathlib import Path
import sys

import numpy as np

from r_elegans import behavior_control as bc
from scripts import event_decomposition as ed
from scripts import peptide_evolve as pe
from scripts import peptide_scan as ps
from scripts.evo_timecourse import control_values

SCHEMA = 1


def protocol_for(case):
    """A named case of behavior_control, or 'ev:early+rest' (nominal plus the listed extra events; 'ev:' alone is the nominal protocol)."""
    if case.startswith('ev:'):
        return ed.WithEvents(extras=tuple(x for x in case[3:].split('+') if x))
    return bc.case_protocol(case)


def metrics_summary(m):
    return dict(control_passed=bool(m['control_passed']), initial_movement_passed=bool(m['initial_movement_passed']),
                on=[dict(window=list(w['window']), passed=bool(w['passed']), frequency_hz=w['frequency_hz'], amplitudes=list(map(float, w['amplitudes'])),
                         amplitude_floor=list(map(float, w['amplitude_floor'])), maximum_interpeak_gap_s=list(map(float, w['maximum_interpeak_gap_s']))) for w in m['on']],
                off=[dict(window=list(w['window']), passed=bool(w['passed']), maximum_raw_joint_range_rad=float(w['maximum_raw_joint_range_rad'])) for w in m['off']])


def trace_chunk(step, rmdr_index, bank):
    """Batched chunk recording, per step: joint angles, voltages, muscle activation, position, heading, RMDR gate, receptor occupancies, peptide levels, group drives."""
    import jax
    from scripts import gradient_fit as gf

    def chunk(state, params, gains):
        def body(s, _):
            s, o = step(s, params, gains)
            sens = s.sensory
            return s, (o[1], o[2], o[5], o[6], o[7], s.brain_body.brain.gates[rmdr_index, 4], sens.receptor, sens.peptide.level, sens.peptide.g_nS*(bank.groups @ sens.peptide.level), o[0])
        return jax.lax.scan(body, state, None, length=gf.CHUNK)
    return jax.jit(jax.vmap(chunk))


def export_case(env, runner, space, names, vals, case, out_dir, stride, block=None):
    import jax.numpy as jnp
    from r_elegans.brain import peptide_bank as pb
    from scripts import behavior_scoreboard as sb
    from scripts import benchmark_gpu_rollout as bg
    from scripts import gradient_fit as gf
    from r_elegans.brain.conductance_network import network_synapses
    ids = list(env['masks']['ids'])
    bank = runner.bank
    protocol = protocol_for(case)
    run = sb.make_run(dict(env['run_ctx'], world=bc.bath_schedule(protocol)), .002, .1, 0., False, peptide=bank)
    chunk = trace_chunk(run.liquid_step, ids.index('RMDR'), bank)
    g, tau = ps.candidate_arrays(vals, bank.entry_group, space.gain_dims, space.tau_names)
    rev = ps.candidate_reversals(vals, space.rev_names, np.asarray(bank.reversal_mV)) if space.rev_names else None
    n = len(vals)
    state = pb.with_candidates(bg.broadcast_tree(run.start_state(), n), g, tau, rev)
    plist = runner.params(vals, None if block is None else [block]*n)
    params = bg.stack_trees(plist)
    fixed, config = env['run_ctx']['fixed'], env['run_ctx']['config']
    synapses = [network_synapses(pi, fixed, config) for pi in plist]
    gains = jnp.broadcast_to(jnp.asarray(env['gains']), (n, 3))
    parts = []
    for _ in range(int(round(protocol.duration/(gf.CHUNK*gf.DT)))):
        state, o = chunk(state, params, gains)
        parts.append([np.asarray(x) for x in o])
    full = [np.concatenate([p[i] for p in parts], axis=1) for i in range(10)]
    angles, volt, act, pos, head, h, rec, level, drive, indicator = full
    t_full = (np.arange(angles.shape[1]) + 1)*gf.DT
    keep = slice(stride - 1, None, stride)
    active, rest = protocol.windows()
    senders = [(grp['name'], s) for grp in space.groups for s in grp['senders']]
    out = []
    for i, name in enumerate(names):
        m = bc.metrics(dict(dense_time_s=t_full, dense_joints=angles[i], dense_position=pos[i], dense_heading=head[i]), protocol)
        meta = dict(schema=SCHEMA, id=name, case=case, values=vals[i], events=[list(e) for e in protocol.events()], active_windows=[list(w) for w in active], rest_windows=[list(w) for w in rest],
                    groups=[grp['name'] for grp in space.groups], senders=senders, dt=gf.DT, stride=stride, block=None if block is None else 'blocked', metrics=metrics_summary(m))
        path = Path(out_dir)/('trace-%s-%s.npz' % (case.replace(':', '_').replace('+', '_'), name))
        np.savez_compressed(path, t=t_full[keep], angles_full=angles[i].astype(np.float32), angles=angles[i][keep].astype(np.float32), position=pos[i][keep].astype(np.float32),
                            heading=head[i][keep].astype(np.float32), voltage=volt[i][keep].astype(np.float16), activation=act[i][keep].astype(np.float16), h_rmdr=h[i][keep].astype(np.float32),
                            receptor=rec[i][keep].astype(np.float32), level=level[i][keep].astype(np.float32), drive=drive[i][keep].astype(np.float32), indicator=indicator[i][keep].astype(np.float16),
                            chem=np.asarray(synapses[i][0], np.float32), gap=np.asarray(synapses[i][1], np.float32), syn_rev=np.asarray(fixed.synapse_reversal_mV, np.float32),
                            release_threshold=np.asarray(fixed.release_threshold_mV, np.float32), release_slope=np.asarray(fixed.release_slope_mV, np.float32), ids=np.array(ids), meta=np.array(json.dumps(meta)))
        out.append(path)
        flags = ''.join('P' if w['passed'] else 'F' for w in m['on'])
        print('%-14s %-22s windows %s rest %s -> %s' % (name, case, flags, ' '.join('%.1e' % w['maximum_raw_joint_range_rad'] for w in m['off']), path.name), flush=True)
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--run-dir', type=Path, required=True)
    p.add_argument('--evo-dir', type=Path, required=True)
    p.add_argument('--space', choices=sorted(pe.SPACES), default='e190')
    p.add_argument('--ids', required=True, help='comma-separated candidate ids of the evolution files; the unmodified network ("control") is always added first')
    p.add_argument('--cases', default='nominal,redundant', help='comma-separated: named cases or ev:<extras> (extras early, rest, late joined by +)')
    p.add_argument('--out-dir', type=Path, required=True)
    p.add_argument('--stride', type=int, default=10, help='keep every stride-th step (0.002 s) of the dense arrays')
    p.add_argument('--block', choices=sorted(bc.CONTROL_GROUPS), help='block all outputs of this controller group (x 1e-4, as controller_audit)')
    a = p.parse_args()
    from scripts import benchmark_gpu_rollout as bg
    from scripts import controller_audit as ca
    space = pe.SPACES[a.space]
    env = bg.setup(a.run_dir)
    runner = pe.make_runner(env, space)
    rows = {r['id']: r for r in ps.load_rows(a.evo_dir, 'evo-s*-i*-g*.jsonl')}
    names = ['control'] + a.ids.split(',')
    vals = [control_values(space)] + [rows[i]['values'] for i in a.ids.split(',')]
    block = None
    if a.block:
        layout = ca.lesion_layout(env['masks'])
        block = ca.block_vector(*layout, list(env['masks']['ids']), bc.CONTROL_GROUPS[a.block], 1e-4)
    a.out_dir.mkdir(parents=True, exist_ok=True)
    for case in a.cases.split(','):
        export_case(env, runner, space, names, vals, case, a.out_dir, a.stride, block)
    return 0


if __name__ == '__main__':
    sys.exit(main())
