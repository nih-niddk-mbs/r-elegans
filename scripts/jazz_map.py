"""E214: jazz-and-taper map of the parent: does a regime exist in which many neurons are active and the body still oscillates, and does it keep a trace after the drive is removed?

The parent (E146 best on the E134 base, no cue) is run for 200 s from the saved gait state with an imposed excitatory membrane conductance on every neuron (reversal at the model's excitatory reversal potential; optionally not on RMDL/RMDR),
stepped up in 15 s steps (0, 0.003, 0.01, 0.03, 0.1, 0.3, 1.0 nS) after a 20 s baseline and then tapered down in 15 s steps (0.3, 0.1, 0.03, 0.01, 0.003, 0 nS). The batch holds eight couplings (every chemical edge x1, x4, x16, x64, each with the
gap junctions x1 and x4). For the last 10 s of every step it reports the body oscillation in 0.5-4 Hz (peak frequency, power, flux/power = mean sine of the phase lag between neighbouring joints, largest peak-to-peak) and the cell activity
(n_v5 cells with a voltage range above 5 mV, n_rel cells with a release range above 0.1, n_cross cells whose release exceeds 0.5 at their voltage maximum). The imposed drive is a scaffold for the survey; nothing is trained or saved as a checkpoint.
"""
import argparse
import json
import math
from pathlib import Path
import sys

import numpy as np

from scripts import benchmark_gpu_rollout as bg
from scripts import breadth_evolve as be
from scripts import breadth_survey as bs
from scripts import gradient_fit as gf
from scripts import wave_sensitivity as ws

BASELINE_S = 20.
STEP_S = 15.
MEASURE_S = 10.
UP = (0., .003, .01, .03, .1, .3, 1.)
DOWN = (.3, .1, .03, .01, .003, 0.)
COUPLINGS = tuple((c, g) for g in (1., 4.) for c in (1., 4., 16., 64.))


def schedule():
    """[(label, phase, drive_nS, start_s, end_s)]: baseline, ramp up, taper down."""
    rows = [('baseline', 'base', 0., 0., BASELINE_S)]
    t = BASELINE_S
    for phase, levels in (('up', UP[1:]), ('down', DOWN)):
        for g in levels:
            rows.append(('%s %.3f' % (phase, g), phase, g, t, t + STEP_S))
            t += STEP_S
    return rows


def drive_at(t, rows):
    """Drive (nS) at time t (works on jax scalars): the level of the step containing t, 0 outside."""
    import jax.numpy as jnp
    starts = jnp.asarray([r[3] for r in rows])
    levels = jnp.asarray([r[2] for r in rows])
    index = jnp.clip(jnp.searchsorted(starts, t, side='right') - 1, 0, len(rows) - 1)
    return levels[index]


def make_probe(rows, mask, reversal_mV):
    import jax.numpy as jnp
    from r_elegans.brain.conductance_network import MembraneConductanceInput
    mask = jnp.asarray(mask, float)

    def probe(t):
        g = drive_at(t, rows)*mask
        return MembraneConductanceInput(g, g*reversal_mV)
    return probe


def chunk_window(start_s, end_s, measure_s=MEASURE_S):
    """Chunk index range [a, b) of the last `measure_s` seconds of a step (chunks are CHUNK*DT = 0.2 s)."""
    length = gf.CHUNK*gf.DT
    return int(round((end_s - measure_s)/length)), int(round(end_s/length))


def activity(vmin, vmax, threshold, slope):
    """Cells above the voltage-range and release thresholds over a window; vmin, vmax are [cells]."""
    rng = vmax - vmin
    release_max = 1./(1. + np.exp(-(vmax - threshold)/slope))
    return dict(n_v5=int((rng > 5.).sum()), n_rel=int((be.release_range(vmin, vmax, threshold, slope) > .1).sum()), n_cross=int((release_max > .5).sum()))


def main():
    import jax.numpy as jnp
    from r_elegans import behavior_control as bc
    from scripts import behavior_scoreboard as sb
    from scripts import gait_subspace as ss
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--run-dir', type=Path, required=True)
    p.add_argument('--out-dir', type=Path, required=True)
    p.add_argument('--exclude-rmd', action='store_true', help='do not drive RMDL and RMDR')
    a = p.parse_args()
    a.out_dir.mkdir(parents=True, exist_ok=True)
    env = bg.setup(a.run_dir)
    ids = list(env['masks']['ids'])
    mask = np.ones(len(ids))
    if a.exclude_rmd:
        mask[ss.rmd_cells(ids)] = 0.
    rows = schedule()
    reversal = float(env['run_ctx']['sc'].excitatory_reversal_mV)
    total_s = rows[-1][4]
    run = sb.make_run(dict(env['run_ctx'], world=bc.bath_schedule(be.GaitFull())), .002, .1, 0., False, diagnostic_membrane=make_probe(rows, mask, reversal))
    chunk = bs.survey_chunk(run.liquid_step)
    n = len(COUPLINGS)
    plist = [env['apply'](env['params0'], bs.gain_vector(env['masks'], c, g), env['jspec']) if (c, g) != (1., 1.) else env['params0'] for c, g in COUPLINGS]
    params = bg.stack_trees(plist)
    state = bg.broadcast_tree(run.start_state(), n)
    gains = jnp.broadcast_to(jnp.asarray(env['gains']), (n, 3))
    print('drive on %d of %d neurons, reversal %.1f mV, %d couplings, %.0f s' % (int(mask.sum()), len(ids), reversal, n, total_s), flush=True)
    parts = []
    for _ in range(int(round(total_s/(gf.CHUNK*gf.DT)))):
        state, o = chunk(state, params, gains)
        parts.append([np.asarray(x) for x in o])
    q = np.concatenate([p_[0] for p_ in parts], axis=1)
    vmin = np.stack([p_[3] for p_ in parts], axis=1)
    vmax = np.stack([p_[4] for p_ in parts], axis=1)
    fixed = env['run_ctx']['fixed']
    threshold, slope = np.asarray(fixed.release_threshold_mV), np.asarray(fixed.release_slope_mV)
    results = []
    for i, (c, g) in enumerate(COUPLINGS):
        print('== chemical x%g, gap x%g' % (c, g), flush=True)
        for label, phase, level, start, end in rows:
            ca, cb = chunk_window(start, end)
            window = q[i][int(round(start/gf.DT)):int(round(end/gf.DT))][-int(round(MEASURE_S/gf.DT)):]
            finite = bool(np.isfinite(window).all() and np.isfinite(vmin[i][ca:cb]).all())
            if not finite:
                row = dict(coupling=[c, g], step=label, finite=False)
                print('   %-12s non-finite' % label)
            else:
                body = ws.spectral_summary(window)
                act = activity(vmin[i][ca:cb].min(axis=0), vmax[i][ca:cb].max(axis=0), threshold, slope)
                row = dict(coupling=[c, g], step=label, phase=phase, drive_nS=level, finite=True, **body, **act)
                print('   %-12s drive %.3f nS: body %.2f Hz power %.2e flux/power %+.3f ptp %.3f rad | cells n_v5 %3d n_rel %3d n_cross %3d' % (
                    label, level, body['band_hz'], body['band_power'], body['lag_proxy'], body['ptp_max'], act['n_v5'], act['n_rel'], act['n_cross']), flush=True)
            results.append(row)
    (a.out_dir/('jazz-map%s.json' % ('-no-rmd' if a.exclude_rmd else ''))).write_text(json.dumps(dict(reversal_mV=reversal, driven=int(mask.sum()), rows=results)))
    return 0


if __name__ == '__main__':
    sys.exit(main())
