"""E235: coupling ladder. Do the titrated cord cells keep, lock or lose their 2-4 Hz rhythm when the cord-cord coupling is added back, and what does the body do?

E234 showed that, driven from AVB alone, the titrated cord cells are autonomous oscillators at 2-4 Hz or faster whatever the AVB level (17 of the 32 cells that receive AVB). In the coupled network (E223-E232) the body moves at 0.12-0.30 Hz. This read-only assay (nothing is fitted) starts from the E234 preparation (every edge off except AVB -> cord chemical edges and
AVB-cord gap junctions at x4, the E222 titration, a constant imposed excitatory conductance on AVB, default 0.2 nS) and adds the coupling and the proprioception back step by step, one batch:
the B-B chemical block and the B-B gap junctions (the coordinates blk_BB and gap_BB of E215-E232, 0 = off, strengths x1 and x3: the E228 winners used about 3) and the bend gain to the B cells (prop_B x1 and x30). The 75 body motor cells of group B are the coupled set (they include the DD/VD cells, which are not titrated); the head, the sensory cells and the other interneurons stay disconnected.
Per condition (window 30-90 s, 100 Hz samples): the body (joint spectrum at 1/60 Hz resolution: the three largest peaks, the amplitude of the joints, lag proxy, net axial speed) and the cord cells (the cells with a voltage swing of at least 10 mV, their dominant frequency, per class, the share locked to the median frequency within 0.1 Hz and the share at the body fundamental within 0.1 Hz).
"""
import argparse
import json
from pathlib import Path
import sys

import numpy as np

from scripts import avb_drive_assay as aa
from scripts import benchmark_gpu_rollout as bg
from scripts import cord_coupled as cc
from scripts import cord_evolve as ce
from scripts import cord_operating_point as op
from scripts import cord_titrate as ct
from scripts import gradient_fit as gf
from scripts import jazz_map as jm
from scripts import wave_diagnose as wd

AVB_SCALE = 4.
BB_BLOCK = 15
SAMPLE_HZ = 100.
WINDOW_S = (30., 90.)
CONDITIONS = (
    ('AVB only', 0., 0., 1.), ('AVB only, bend gain x30', 0., 0., 30.),
    ('B-B gap x1', 0., 1., 1.), ('B-B gap x3', 0., 3., 1.),
    ('B-B chemical x1', 1., 0., 1.), ('B-B chemical x3', 3., 0., 1.),
    ('B-B chemical x1 and gap x1', 1., 1., 1.), ('B-B chemical x3 and gap x3', 3., 3., 1.),
    ('B-B chemical x3 and gap x3, bend gain x30', 3., 3., 30.), ('B-B chemical x3 and gap x3, bend gain x100', 3., 3., 100.))


def ladder_vector(masks, layout, cords, avb, titration, chem_bb, gap_bb, avb_scale=AVB_SCALE):
    """E234 vector (AVB-cord edges only, titration) with the B-B chemical block restored at `chem_bb` and the B-B gap junctions at `gap_bb` (0 keeps them off)."""
    v = aa.avb_vector(masks, cords, avb, titration, avb_scale)
    n_dens = int(np.asarray(masks['channels']).sum())
    n_chem = int(np.asarray(masks['chemical']).sum())
    chem, gap = v[n_dens:n_dens + n_chem], v[n_dens + n_chem:]
    if chem_bb > 0:
        chem[layout.block == BB_BLOCK] = np.log(chem_bb)
    if gap_bb > 0:
        gap[layout.gap_kind == 1] = np.log(gap_bb)
    return v


def cell_frequencies(v, hz, swing_min=10., fmin=.1, fmax=20.):
    """Per cell of v [samples, cells] sampled at `hz`: active (voltage swing at least swing_min mV), dominant frequency (Hz) of the mean-removed voltage in fmin-fmax, swing (mV)."""
    v = np.asarray(v, float)
    swing = v.max(axis=0) - v.min(axis=0)
    spec = np.abs(np.fft.rfft(v - v.mean(axis=0), axis=0))**2
    freq = np.fft.rfftfreq(len(v), 1./hz)
    sel = (freq >= fmin) & (freq <= fmax)
    return swing >= swing_min, freq[sel][np.argmax(spec[sel], axis=0)], swing


def locked_share(dominant, active, center=None, tolerance=.1):
    """Share of the active cells whose dominant frequency is within `tolerance` of `center` (default: the median of the active cells)."""
    if not active.any():
        return 0.
    f = np.asarray(dominant)[active]
    c = np.median(f) if center is None else center
    return float(np.mean(np.abs(f - c) <= tolerance))


def ladder_chunk(step, cells):
    import jax
    import jax.numpy as jnp
    idx = jnp.asarray(cells)

    def chunk(state, params, gains):
        def body(s, _):
            s, o = step(s, params, gains)
            return s, (o[1], o[2][idx], o[6], o[7])
        s, out = jax.lax.scan(body, state, None, length=gf.CHUNK)
        return s, tuple(x[::5] for x in out)
    return jax.jit(jax.vmap(chunk))


def rollout(env, run, chunk, vecs, bend_gains, seconds):
    import jax.numpy as jnp
    n = len(vecs)
    params = bg.stack_trees([env['apply'](env['params0'], v, env['jspec']) for v in vecs])
    gains = np.tile(np.asarray(env['gains'], float), (n, 1))
    gains[:, 1] *= bend_gains
    state = bg.broadcast_tree(run.start_state(), n)
    parts = []
    for _ in range(int(round(seconds/(gf.CHUNK*gf.DT)))):
        state, o = chunk(state, params, jnp.asarray(gains))
        parts.append([np.asarray(x) for x in o])
    return [np.concatenate([p[k] for p in parts], axis=1) for k in range(4)]        # joints, cell voltages, position, heading


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--run-dir', type=Path, required=True)
    p.add_argument('--titration-dir', type=Path, required=True)
    p.add_argument('--out-dir', type=Path, required=True)
    p.add_argument('--avb-drive', type=float, default=.2, help='imposed excitatory conductance on AVB (nS)')
    a = p.parse_args()
    a.out_dir.mkdir(parents=True, exist_ok=True)
    env, ids, cords, index, reversal, (bc, sb, be) = ct.setup(a)
    members = op.class_members(ids)
    avb = np.asarray(members['AVB'], int)
    tables = [json.loads(path.read_text()) for path in sorted(a.titration_dir.glob('titration-s*.json'))]
    layout = cc.TitratedLayout(env['masks'], {n: v for n, v in cc.select_best(tables).items() if v[1] >= 3})
    classes = {name: np.array([k for k, c in enumerate(cords) if int(c) in set(int(i) for i in members[name])]) for name in ct.TITRATE_CLASSES}
    vecs = [ladder_vector(env['masks'], layout, cords, avb, layout.titration, c, g) for _, c, g, _ in CONDITIONS]
    mask = np.zeros(len(ids))
    mask[avb] = 1.
    run = sb.make_run(dict(env['run_ctx'], world=bc.bath_schedule(be.GaitFull())), .002, .1, 0., False,
                      diagnostic_membrane=jm.make_probe([('drive', 'step', a.avb_drive, 0., WINDOW_S[1])], mask, reversal))
    q, v, pos, head = rollout(env, run, ladder_chunk(run.liquid_step, cords), vecs, [b for _, _, _, b in CONDITIONS], WINDOW_S[1])
    lo = int(round(WINDOW_S[0]*SAMPLE_HZ))
    length = ce.body_length_m()
    out = []
    for i, (name, chem_bb, gap_bb, bend) in enumerate(CONDITIONS):
        peaks = wd.spectrum_peaks(q[i][lo:], 1./SAMPLE_HZ)
        f0 = peaks[0][0]
        prof = wd.joint_profile(q[i][lo:], 1./SAMPLE_HZ, f0)
        axial, _ = ce.axial_displacement(pos[i][lo:], head[i][lo:], length)
        act, dom, swing = cell_frequencies(v[i][lo:], SAMPLE_HZ)
        quart = np.percentile(dom[act], [25, 50, 75]) if act.any() else np.zeros(3)
        per_class = ', '.join('%s %d/%d%s' % (c, int(act[k].sum()), len(k), '' if not act[k].any() else ' %.2f Hz' % np.median(dom[k][act[k]])) for c, k in classes.items())
        print('== %s' % name)
        print('   body: dominant %.3f Hz (share %.2f; next %s); joint amplitude mean %.3f max %.3f; lag %+.3f; axial %+.5f BL/s' % (
            f0, peaks[0][1], ', '.join('%.3f Hz %.2f' % pk for pk in peaks[1:]), float(prof['amplitude'].mean()), float(prof['amplitude'].max()), float(prof['lag']), axial/(WINDOW_S[1] - WINDOW_S[0])))
        print('   cells: active %d of %d; dominant frequency quartiles %.2f / %.2f / %.2f Hz; %.0f%% within 0.1 Hz of their median, %.0f%% within 0.1 Hz of the body fundamental; per class %s' % (
            int(act.sum()), len(cords), *quart, 100*locked_share(dom, act), 100*locked_share(dom, act, f0), per_class), flush=True)
        out.append(dict(condition=name, chem_bb=chem_bb, gap_bb=gap_bb, bend_gain=bend, peaks=peaks, joint_mean=float(prof['amplitude'].mean()), lag=float(prof['lag']), axial_BL_s=axial/(WINDOW_S[1] - WINDOW_S[0]),
                        active=[bool(x) for x in act], dominant=[float(x) for x in dom], swing=[float(x) for x in swing]))
    (a.out_dir/'coupling-ladder.json').write_text(json.dumps(out))
    return 0


if __name__ == '__main__':
    sys.exit(main())
