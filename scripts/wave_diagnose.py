"""E225: what is the E224 wave? Spectrum, per-joint amplitude and phase, active cells and the propulsion of the best candidates, with a kinematic check.

Re-runs the listed E224 candidates (ids of `final-s<k>.json`; shard 0 = head silenced, shard 1 = head intact) for 90 s from the saved gait state and analyses the window 30-90 s:
  spectrum    the joint power spectrum at 1/60 Hz resolution (0.05-6 Hz): the three largest peaks (E224 measured only inside 0.5-4 Hz at 0.1 Hz resolution, and its best candidates peak at the 0.5 Hz edge);
  profile     at the dominant frequency the amplitude and phase of every joint and the phase difference between neighbours (positive = phase increases with the joint index, a head-to-tail wave);
  cells       the body motor cells with a voltage range above 5 mV in the window (names and ranges) and the number of head cells above 5 mV;
  propulsion  the net displacement along and across the mean heading (body lengths, per cycle at the dominant frequency) in the simulation, and, for comparison, the displacement that the same joint-angle sequence gives in the kinematic resistive-force body model
              (`body_velocity` of the measured angles and rates; no neural or muscle dynamics): if the two agree the shape sequence itself produces little propulsion; if the kinematic value is much larger the body dynamics lose it.
Read-only; nothing is fitted.
"""
import argparse
import json
from pathlib import Path
import sys

import numpy as np

from scripts import benchmark_gpu_rollout as bg
from scripts import cord_evolve as ce
from scripts import gradient_fit as gf

SKIP_S = 30.
SAMPLE_STEP = 5


def spectrum_peaks(q, dt, fmin=.05, fmax=6., count=3):
    """The `count` largest peaks (frequency in Hz, share of the total power in the range) of the summed joint power spectrum of q [steps, joints]."""
    x = np.asarray(q, float)
    x = x - x.mean(axis=0)
    spec = np.abs(np.fft.rfft(x, axis=0))**2
    power = spec.sum(axis=1)
    freq = np.fft.rfftfreq(len(x), dt)
    sel = (freq >= fmin) & (freq <= fmax)
    f, p = freq[sel], power[sel]
    total = float(p.sum()) or 1.
    peaks = [i for i in range(1, len(p) - 1) if p[i] >= p[i - 1] and p[i] >= p[i + 1]]
    top = sorted(peaks, key=lambda i: -p[i])[:count]
    return [(float(f[i]), float(p[i])/total) for i in top]


def joint_profile(q, dt, frequency):
    """Amplitude and phase of every joint at `frequency` and the phase differences of neighbouring joints; q is [steps, joints]."""
    x = np.asarray(q, float)
    x = x - x.mean(axis=0)
    t = np.arange(len(x))*dt
    z = 2.*(x*np.exp(-2j*np.pi*frequency*t)[:, None]).mean(axis=0)
    amp, phase = np.abs(z), np.angle(z)
    diff = np.angle(np.exp(1j*np.diff(phase)))
    flux = float(np.imag(np.conj(z[:-1])*z[1:]).mean())
    power = float(np.mean(np.abs(z)**2))
    return dict(amplitude=amp, phase=phase, phase_diff=diff, lag=flux/max(power, 1e-30))


def cell_spectra(vmin, vmax, chunk_s, fmin=.05):
    """Per cell of [chunks, cells] voltage minima and maxima: dominant frequency (Hz) of the chunk midpoints (limit 1/(2 chunk_s)), their 5-95 percentile swing (mV) and the mean range inside a chunk (mV; large only for oscillations faster than about 1 Hz)."""
    vmin, vmax = np.asarray(vmin, float), np.asarray(vmax, float)
    mid = (vmax + vmin)/2.
    spec = np.abs(np.fft.rfft(mid - mid.mean(axis=0), axis=0))**2
    freq = np.fft.rfftfreq(len(mid), chunk_s)
    sel = freq >= fmin
    dominant = freq[sel][np.argmax(spec[sel], axis=0)]
    return dominant, np.percentile(mid, 95, axis=0) - np.percentile(mid, 5, axis=0), (vmax - vmin).mean(axis=0)


def kinematic_displacement(q, dt, params):
    """Net (axial, lateral) displacement in body lengths of the shape sequence q [steps, joints] in the kinematic resistive-force model (rigid-body velocity solved from the shape rates)."""
    import jax
    import jax.numpy as jnp
    from r_elegans.body.mechanics import body_velocity
    q = np.asarray(q, float)[::SAMPLE_STEP]
    h = dt*SAMPLE_STEP
    rates = np.gradient(q, h, axis=0)
    vel = np.asarray(jax.jit(jax.vmap(lambda a, r: body_velocity(a, r, params)))(jnp.asarray(q), jnp.asarray(rates)), float)      # forward, lateral, angular
    heading = np.cumsum(vel[:, 2])*h
    c, s = np.cos(heading), np.sin(heading)
    pos = np.array([np.sum((vel[:, 0]*c - vel[:, 1]*s)*h), np.sum((vel[:, 0]*s + vel[:, 1]*c)*h)])
    length = float(params.segment_length)*(q.shape[1] + 1)
    h0 = float(np.arctan2(np.mean(np.sin(heading)), np.mean(np.cos(heading))))
    return float((pos[0]*np.cos(h0) + pos[1]*np.sin(h0))/length), float((-pos[0]*np.sin(h0) + pos[1]*np.cos(h0))/length)


def main():
    import jax.numpy as jnp
    from r_elegans.body.calibration import physical_muscle_body_params
    from scripts import cord_coupled as cc
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--run-dir', type=Path, required=True)
    p.add_argument('--cord-dir', type=Path, required=True, help='E224 output directory with final-s<k>.json')
    p.add_argument('--titration-dir', type=Path, required=True)
    p.add_argument('--out-dir', type=Path, required=True)
    p.add_argument('--ids', required=True, help='comma-separated candidate ids, e.g. c1g111i43,c0g109i20 (c0 = head silenced, c1 = head intact)')
    p.add_argument('--seconds', type=float, default=90.)
    p.add_argument('--intact', action='store_true', help='run every candidate with the head intact (E228 shards; in E224/E226 shard 0 was head silenced)')
    a = p.parse_args()
    a.out_dir.mkdir(parents=True, exist_ok=True)
    wanted = a.ids.split(',')
    found = {}
    for path in sorted(a.cord_dir.glob('final-s*.json')):
        shard = int(path.stem.split('-s')[1])
        for r in json.loads(path.read_text()):
            if r['id'] in wanted:
                found[r['id']] = (shard, r['values'])
    missing = [w for w in wanted if w not in found]
    if missing:
        sys.exit('ids not in the final tables: %s' % missing)
    env = bg.setup(a.run_dir)
    tables = [json.loads(path.read_text()) for path in sorted(a.titration_dir.glob('titration-s*.json'))]
    layout = cc.TitratedLayout(env['masks'], {n: v for n, v in cc.select_best(tables).items() if v[1] >= 3})
    ids = list(env['masks']['ids'])
    body = physical_muscle_body_params(12, medium='liquid').mechanics
    body_length = ce.body_length_m()
    result = {}
    for silence in (True, False):
        cands = [w for w in wanted if (found[w][0] == 0 and not a.intact) == silence]
        if not cands:
            continue
        run, chunk = ce.make_run(env, layout, silence)
        values = [found[w][1] for w in cands]
        size = len(values)
        params = bg.stack_trees([env['apply'](env['params0'], layout.vector(v), env['jspec']) for v in values])
        gains = np.tile(np.asarray(env['gains'], float), (size, 1))
        gains[:, 1] *= [v['prop_B'] for v in values]
        state = bg.broadcast_tree(run.start_state(), size)
        parts = []
        for _ in range(int(round(a.seconds/(gf.CHUNK*gf.DT)))):
            state, o = chunk(state, params, jnp.asarray(gains))
            parts.append([np.asarray(x) for x in o])
        q = np.concatenate([p_[0] for p_ in parts], axis=1)
        pos = np.concatenate([p_[1] for p_ in parts], axis=1)
        head = np.concatenate([p_[2] for p_ in parts], axis=1)
        vmin, vmax = (np.stack([p_[i] for p_ in parts], axis=1) for i in (3, 4))
        a0, a1 = int(round(SKIP_S/gf.DT)), q.shape[1]
        c0, c1 = int(round(SKIP_S/(gf.CHUNK*gf.DT))), vmax.shape[1]
        for k, name in enumerate(cands):
            w = q[k][a0:a1]
            peaks = spectrum_peaks(w, gf.DT)
            f0 = peaks[0][0]
            prof = joint_profile(w[::SAMPLE_STEP], gf.DT*SAMPLE_STEP, f0)
            axial, lateral = ce.axial_displacement(pos[k][a0:a1], head[k][a0:a1], body_length)
            kin_axial, kin_lateral = kinematic_displacement(w, gf.DT, body)
            cycles = f0*(a.seconds - SKIP_S)
            rng = vmax[k][c0:c1].max(axis=0) - vmin[k][c0:c1].min(axis=0)
            active = [(ids[i], float(rng[i])) for i in np.argsort(-rng) if rng[i] > 5. and layout.group[i] == 3]
            act = [i for i in np.argsort(-rng) if rng[i] > 5. and layout.group[i] == 3]
            cf, cslow, cfast = cell_spectra(vmin[k][c0:c1][:, act], vmax[k][c0:c1][:, act], gf.CHUNK*gf.DT) if act else (np.zeros(0),)*3
            head_active = int(((rng > 5.) & (layout.group == 2)).sum())
            print('== %s (%s)' % (name, 'head silenced' if silence else 'head intact'))
            print('   spectrum peaks (Hz, share of power): %s' % ', '.join('%.3f Hz %.2f' % pk for pk in peaks))
            print('   at %.3f Hz: amplitude per joint (tail 0 ... head 10, rad): %s' % (f0, ' '.join('%.3f' % x for x in prof['amplitude'])))
            print('   phase difference between neighbours (rad): %s; lag proxy %+.3f' % (' '.join('%+.2f' % x for x in prof['phase_diff']), prof['lag']))
            print('   body motor cells above 5 mV: %d (%s); head cells above 5 mV: %d' % (len(active), ', '.join('%s %.0f' % c for c in active[:12]), head_active))
            if act:
                print('   cell voltage (0.2 s chunk midpoints, limit 2.5 Hz): dominant frequency of the active cells, quartiles %.3f / %.3f / %.3f Hz; slow swing (5-95 percent) median %.0f mV; mean range inside a 0.2 s chunk, median %.1f mV (above about 10 mV: fast activity)' % (
                    *np.percentile(cf, [25, 50, 75]), np.median(cslow), np.median(cfast)))
                print('   per cell (dominant Hz, slow swing mV, in-chunk range mV): %s' % ', '.join('%s %.2f %.0f %.1f' % (active[j][0], cf[j], cslow[j], cfast[j]) for j in range(min(12, len(act)))))
            print('   net displacement over %.0f s (%.1f cycles): simulation axial %+.5f BL (%+.6f per cycle), lateral %+.5f; kinematic same shapes axial %+.5f BL (%+.6f per cycle), lateral %+.5f' % (
                a.seconds - SKIP_S, cycles, axial, axial/cycles, lateral, kin_axial, kin_axial/cycles, kin_lateral), flush=True)
            result[name] = dict(peaks=peaks, frequency=f0, amplitude=prof['amplitude'].tolist(), phase_diff=prof['phase_diff'].tolist(), lag=prof['lag'], active=active, head_active=head_active,
                                axial_BL=axial, lateral_BL=lateral, kinematic_axial_BL=kin_axial, cycles=cycles,
                                cell_frequency=cf.tolist(), cell_slow_swing=cslow.tolist(), cell_inner_range=cfast.tolist())
    (a.out_dir/'wave-diagnosis.json').write_text(json.dumps(result))
    return 0


if __name__ == '__main__':
    sys.exit(main())
