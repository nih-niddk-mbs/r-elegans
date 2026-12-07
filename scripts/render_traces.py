"""E198: figures and animations of exported traces (`scripts/trace_export.py`); runs on any machine with numpy and matplotlib (no JAX).

overview   one run: cues and RMDR gate, joint-angle kymograph with the criterion windows, joint range in a sliding 1 s window against the 1e-4 rad rest limit, key neuron voltages, peptide group drives
compare    several runs overlaid: RMDR gate and sliding joint range with the cues
phase      RMDR voltage against its gate (index 4) coloured by time, with the gate's steady state curve
animate    the worm (up to three runs side by side) with the cue banner, the RMDR gate and the sliding joint range with a time cursor; GIF written with Pillow
--demo     writes a synthetic trace and renders all of the above from it (smoke test; the trace is not simulation output)
The sliding range is computed from the full-rate joint angles; the pass/fail flags are the metrics stored at export (behavior_control.metrics).
"""
import argparse
import json
from pathlib import Path
import shutil
import sys

import numpy as np

SEGMENTS = 12
BODY_LENGTH_M = 1e-3
CELLS = ('AWAL', 'AWAR', 'ASEL', 'ASER', 'RIAR', 'RIS', 'RMDR', 'RMDL', 'AVBL', 'AVBR', 'SMDDR', 'SMDVL')
CUE_COLORS = dict(start='#2ca02c', stop='#ff7f0e')
CUE_NAMES = dict(start='diacetyl (start cue)', stop='NaCl (stop cue)')
REST_LIMIT = 1e-4


def load_trace(path):
    z = np.load(path, allow_pickle=False)
    d = {k: z[k] for k in z.files if k != 'meta'}
    d['meta'] = json.loads(str(z['meta']))
    d['ids'] = [str(x) for x in d['ids']]
    d['path'] = str(path)
    return d


def body_points(angles, heading, position, segment_length=BODY_LENGTH_M/SEGMENTS):
    """World coordinates [13, 2] of the segment end points of the planar body (mechanics.relative_segment_centers, centred on the mean of the segment centres); the last point is the head end."""
    angles = np.asarray(angles, float)
    orient = np.concatenate(([0.], np.cumsum(angles)))
    tangent = np.stack((np.cos(orient), np.sin(orient)), axis=1)
    starts = np.vstack((np.zeros((1, 2)), np.cumsum(segment_length*tangent, axis=0)))
    centers = starts[:-1] + .5*segment_length*tangent
    points = starts - centers.mean(axis=0)
    c, s = np.cos(heading), np.sin(heading)
    return points @ np.array(((c, -s), (s, c))).T + np.asarray(position, float)


def sliding_range(angles, dt, window_s=1., hop_s=.1):
    """Times (window ends) and the largest joint peak-to-peak range in a sliding window of the full-rate angles [steps, joints]."""
    n, hop = int(round(window_s/dt)), max(1, int(round(hop_s/dt)))
    view = np.lib.stride_tricks.sliding_window_view(angles, n, axis=0)[::hop]          # [windows, joints, n]
    return (np.arange(len(view))*hop + n)*dt, (view.max(axis=-1) - view.min(axis=-1)).max(axis=1)


def state_label(range_now):
    return 'RUN' if range_now > 3e-3 else ('REST' if range_now <= REST_LIMIT else 'moving')


def gate_steady_state(v):
    """Steady-state gate of RMDR (E160 sigmoid, midpoint -7 mV, slope 5.8 mV)."""
    return 1./(1. + np.exp((np.asarray(v) + 7.)/5.8))


def cue_spans(ax, events, alpha=.18, labels=True):
    seen = set()
    for a, b, kind in events:
        ax.axvspan(a, b, color=CUE_COLORS[kind], alpha=alpha, lw=0, label=CUE_NAMES[kind] if labels and kind not in seen else None)
        seen.add(kind)


def window_marks(ax, meta, y, text=True):
    """Pass/fail bars of the criterion windows at height y (axes fraction)."""
    for w in meta['metrics']['on']:
        ax.plot(w['window'], [y, y], color='#2ca02c' if w['passed'] else '#d62728', lw=4, solid_capstyle='butt', transform=ax.get_xaxis_transform(), clip_on=False)
    for w in meta['metrics']['off']:
        ax.plot(w['window'], [y, y], color='#2ca02c' if w['passed'] else '#d62728', lw=4, solid_capstyle='butt', ls=(0, (1, .6)), transform=ax.get_xaxis_transform(), clip_on=False)
        if text:
            ax.text(sum(w['window'])/2, y + .02, 'rest %.1e' % w['maximum_raw_joint_range_rad'], ha='center', va='bottom', fontsize=7, transform=ax.get_xaxis_transform())


def title_of(tr):
    m = tr['meta']
    flags = ''.join('P' if w['passed'] else 'F' for w in m['metrics']['on'])
    return '%s | case %s | active windows %s | rest %s | control %s' % (m['id'], m['case'], flags, ' '.join('%.1e' % w['maximum_raw_joint_range_rad'] for w in m['metrics']['off']), 'PASS' if m['metrics']['control_passed'] else 'fail')


def overview(tr, out_png):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    t, m = tr['t'], tr['meta']
    fig, ax = plt.subplots(6, 1, figsize=(13, 15), sharex=True, gridspec_kw=dict(height_ratios=[1.1, 2, 1.4, 2.2, 1.3, .9]))
    ax[0].plot(t, tr['h_rmdr'], color='k', lw=1.2)
    ax[0].set_ylabel('RMDR gate (SHK-1 inactivation)')
    cue_spans(ax[0], m['events'])
    ax[0].legend(loc='upper right', fontsize=7, ncol=2)
    lim = float(np.percentile(np.abs(tr['angles']), 99.5)) or 1e-3
    im = ax[1].imshow(tr['angles'].T, aspect='auto', origin='lower', extent=[t[0], t[-1], -.5, tr['angles'].shape[1] - .5], cmap='RdBu_r', vmin=-lim, vmax=lim, interpolation='nearest')
    ax[1].set_ylabel('joint (head = high index)')
    window_marks(ax[1], m, 1.01)
    fig.colorbar(im, ax=ax[1], pad=.01, fraction=.02, label='angle (rad)')
    tr_s, rng = sliding_range(tr['angles_full'], m['dt'])
    ax[2].semilogy(tr_s, np.maximum(rng, 1e-9), color='k', lw=1)
    ax[2].axhline(REST_LIMIT, color='#d62728', ls='--', lw=1)
    ax[2].text(t[0], REST_LIMIT*1.15, 'rest limit 1e-4 rad (10 s window)', color='#d62728', fontsize=7)
    cue_spans(ax[2], m['events'], labels=False)
    ax[2].set_ylim(1e-8, 1e-1)
    ax[2].set_ylabel('largest joint range\nin a 1 s window (rad)')
    names = [c for c in CELLS if c in tr['ids']]
    v = tr['voltage'].astype(float)[:, [tr['ids'].index(c) for c in names]]
    z = (v - v.min(axis=0))/np.maximum(v.max(axis=0) - v.min(axis=0), 1e-9)
    ax[3].imshow(z.T, aspect='auto', origin='lower', extent=[t[0], t[-1], -.5, len(names) - .5], cmap='viridis', interpolation='nearest')
    ax[3].set_yticks(range(len(names)))
    ax[3].set_yticklabels(['%s (%.0f..%.0f mV)' % (n, v[:, i].min(), v[:, i].max()) for i, n in enumerate(names)], fontsize=7)
    ax[3].set_ylabel('voltage, each cell scaled to its own range')
    for k, name in enumerate(m['groups']):
        ax[4].plot(t, tr['drive'][:, k], lw=1, label=name)
    ax[4].set_ylabel('peptide group drive (nS)')
    ax[4].legend(fontsize=7, ncol=3, loc='upper right')
    for k, name in enumerate(('receptor 1 (diacetyl)', 'receptor 2', 'receptor 3 (NaCl)')):
        ax[5].plot(t, tr['receptor'][:, k], lw=1, label=name)
    ax[5].set_ylabel('receptor occupancy')
    ax[5].legend(fontsize=7, ncol=3, loc='upper right')
    ax[5].set_xlabel('time (s)')
    fig.suptitle(title_of(tr), fontsize=10, y=.995)
    fig.tight_layout()
    fig.savefig(out_png, dpi=110)
    plt.close(fig)
    return out_png


def compare(traces, out_png, labels=None):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    labels = labels or ['%s %s' % (tr['meta']['id'], tr['meta']['case']) for tr in traces]
    fig, ax = plt.subplots(3, 1, figsize=(13, 9), sharex=True, gridspec_kw=dict(height_ratios=[1.3, 1.3, 1]))
    for tr, label in zip(traces, labels):
        ax[0].plot(tr['t'], tr['h_rmdr'], lw=1.1, label=label)
        s, r = sliding_range(tr['angles_full'], tr['meta']['dt'])
        ax[1].semilogy(s, np.maximum(r, 1e-9), lw=1, label=label)
    for a in ax[:2]:
        cue_spans(a, traces[0]['meta']['events'], labels=a is ax[0])
    ax[0].set_ylabel('RMDR gate')
    ax[0].legend(fontsize=7, ncol=2, loc='upper right')
    ax[1].axhline(REST_LIMIT, color='#d62728', ls='--', lw=1)
    ax[1].set_ylim(1e-8, 1e-1)
    ax[1].set_ylabel('largest joint range\nin a 1 s window (rad)')
    for k, (tr, label) in enumerate(zip(traces, labels)):
        for w in tr['meta']['metrics']['on'] + tr['meta']['metrics']['off']:
            ax[2].plot(w['window'], [k, k], color='#2ca02c' if w['passed'] else '#d62728', lw=6, solid_capstyle='butt')
    ax[2].set_yticks(range(len(traces)))
    ax[2].set_yticklabels(labels, fontsize=7)
    ax[2].set_ylim(-.7, len(traces) - .3)
    ax[2].set_ylabel('criterion windows')
    ax[2].set_xlabel('time (s)')
    fig.tight_layout()
    fig.savefig(out_png, dpi=110)
    plt.close(fig)
    return out_png


def phase(traces, out_png, labels=None):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    labels = labels or ['%s %s' % (tr['meta']['id'], tr['meta']['case']) for tr in traces]
    fig, axes = plt.subplots(1, len(traces), figsize=(5.2*len(traces), 4.8), squeeze=False)
    vv = np.linspace(-45, 25, 200)
    for ax, tr, label in zip(axes[0], traces, labels):
        v = tr['voltage'].astype(float)[:, tr['ids'].index('RMDR')]
        sc = ax.scatter(v, tr['h_rmdr'], c=tr['t'], s=2, cmap='plasma')
        ax.plot(vv, gate_steady_state(vv), 'k--', lw=1, label='gate steady state')
        for a, b, kind in tr['meta']['events']:
            i = int(np.argmin(np.abs(tr['t'] - a)))
            ax.plot(v[i], tr['h_rmdr'][i], 'o', color=CUE_COLORS[kind], ms=8, mec='k', label=CUE_NAMES[kind] + ' onset')
        h, l = ax.get_legend_handles_labels()
        uniq = dict(zip(l, h))
        ax.legend(uniq.values(), uniq.keys(), fontsize=6, loc='upper right')
        ax.set_xlabel('RMDR voltage (mV)')
        ax.set_ylabel('RMDR gate')
        ax.set_title(label, fontsize=8)
        fig.colorbar(sc, ax=ax, label='time (s)')
    fig.tight_layout()
    fig.savefig(out_png, dpi=110)
    plt.close(fig)
    return out_png


def cue_now(events, now):
    return [k for a, b, k in events if a <= now < b]


def save_animation(anim, out, fps, dpi):
    """GIF through Pillow, or MP4 (H.264) through ffmpeg: a binary on the path, or the one of the imageio-ffmpeg package."""
    out = str(out)
    if not out.endswith('.mp4'):
        from matplotlib.animation import PillowWriter
        anim.save(out, writer=PillowWriter(fps=fps), dpi=dpi)
        return out
    import matplotlib
    from matplotlib.animation import FFMpegWriter
    path = shutil.which('ffmpeg')
    if path is None:
        try:
            import imageio_ffmpeg
            path = imageio_ffmpeg.get_ffmpeg_exe()
        except ImportError:
            raise SystemExit('mp4 output needs ffmpeg: run "brew install ffmpeg" or "pip install imageio-ffmpeg" in this Python environment, or use --format gif')
    matplotlib.rcParams['animation.ffmpeg_path'] = path
    anim.save(out, writer=FFMpegWriter(fps=fps, codec='libx264', extra_args=['-pix_fmt', 'yuv420p', '-vf', 'pad=ceil(iw/2)*2:ceil(ih/2)*2']), dpi=dpi)
    return out


def animate(traces, out_gif, t0=0., t1=None, fps=20, speed=1., labels=None, dpi=80, trail_s=1.5, bend_gain=4.):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.animation import FuncAnimation
    from matplotlib.collections import LineCollection
    n = len(traces)
    labels = labels or ['%s %s' % (tr['meta']['id'], tr['meta']['case']) for tr in traces]
    t1 = min(t1 if t1 is not None else 1e9, min(tr['t'][-1] for tr in traces))
    frames = np.arange(t0, t1, speed/fps)
    fig = plt.figure(figsize=(max(4.2*n, 6.4), 7.6))
    gs = fig.add_gridspec(3, n, height_ratios=[3.2, 1.3, 1.5], hspace=.4, left=.15, right=.97, top=.96, bottom=.07)
    worm_ax = [fig.add_subplot(gs[0, k]) for k in range(n)]
    gate_ax = fig.add_subplot(gs[1, :])
    rng_ax = fig.add_subplot(gs[2, :], sharex=gate_ax)
    sliding = [sliding_range(tr['angles_full'], tr['meta']['dt']) for tr in traces]
    for tr, label in zip(traces, labels):
        gate_ax.plot(tr['t'], tr['h_rmdr'], lw=1, label=label)
    for (s, r), tr in zip(sliding, traces):
        rng_ax.semilogy(s, np.maximum(r, 1e-9), lw=1)
    for a in (gate_ax, rng_ax):
        cue_spans(a, traces[0]['meta']['events'], labels=False)
    gate_ax.set_ylabel('RMDR gate')
    gate_ax.legend(fontsize=6, ncol=n, loc='upper right')
    rng_ax.axhline(REST_LIMIT, color='#d62728', ls='--', lw=1)
    rng_ax.set_ylim(1e-8, 1e-1)
    rng_ax.set_ylabel('joint range, 1 s (rad)')
    rng_ax.set_xlabel('time (s)')
    gate_ax.set_xlim(t0, t1)
    cursors = [a.axvline(t0, color='k', lw=1) for a in (gate_ax, rng_ax)]
    arts = []
    for k, ax in enumerate(worm_ax):
        ax.set_aspect('equal')
        ax.set_xlim(-.8, .8)
        ax.set_ylim(-.8, .8)
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_title(labels[k], fontsize=7)
        grid = ax.plot([], [], '.', color='#bbbbbb', ms=2)[0]
        outline = LineCollection([], colors='#222222', linewidths=10, capstyle='round')
        ax.add_collection(outline)
        lc = LineCollection([], cmap='RdBu_r', linewidths=6, capstyle='round')
        lc.set_clim(-.06, .06)
        ax.add_collection(lc)
        head = ax.plot([], [], 'o', color='k', ms=9, mfc='#ffd92f')[0]
        trail = ax.plot([], [], '-', color='k', lw=.8, alpha=.5)[0]
        banner = ax.text(0, .72, '', ha='center', va='center', fontsize=10, fontweight='bold')
        info = ax.text(-.76, -.76, '', fontsize=6.5, va='bottom')
        ax.plot([.45, .75], [-.58, -.58], 'k-', lw=2)
        ax.text(.6, -.55, '0.3 mm', ha='center', fontsize=6)
        arts.append((grid, lc, head, trail, banner, info, outline))

    def draw(now):
        for k, (tr, (s, r), art) in enumerate(zip(traces, sliding, arts)):
            grid, lc, head, trail, banner, info, outline = art
            i = min(int(np.searchsorted(tr['t'], now)), len(tr['t']) - 1)
            pts = body_points(tr['angles'][i]*bend_gain, tr['heading'][i], tr['position'][i])*1e3
            centre = tr['position'][i]*1e3
            rel = pts - centre
            segs = [np.stack((rel[j], rel[j + 1])) for j in range(SEGMENTS)]
            lc.set_segments(segs)
            outline.set_segments(segs)
            lc.set_array(np.concatenate((tr['angles'][i], tr['angles'][i][-1:])))
            head.set_data([rel[-1, 0]], [rel[-1, 1]])
            j0 = max(0, i - int(trail_s/(tr['t'][1] - tr['t'][0])))
            heads = np.array([body_points(tr['angles'][j]*bend_gain, tr['heading'][j], tr['position'][j])[-1] for j in range(j0, i + 1, 3)])*1e3 - centre
            trail.set_data(heads[:, 0], heads[:, 1])
            shift = np.floor(centre/.25)*.25
            lattice = shift + np.array([[x, y] for x in np.arange(-1., 1.01, .25) for y in np.arange(-1., 1.01, .25)]) - centre
            grid.set_data(lattice[:, 0], lattice[:, 1])
            cues = cue_now(tr['meta']['events'], now)
            banner.set_text(' + '.join(CUE_NAMES[c] for c in cues))
            banner.set_color(CUE_COLORS[cues[0]] if cues else 'k')
            ri = min(int(np.searchsorted(s, now)), len(s) - 1)
            info.set_text('t %.1f s | %s | gate %.2f | range %.1e rad | bend x%g' % (now, state_label(r[ri]), tr['h_rmdr'][i], r[ri], bend_gain))
        for c in cursors:
            c.set_xdata([now, now])

    def update(now):
        draw(now)
        return []
    anim = FuncAnimation(fig, update, frames=frames, blit=False)
    save_animation(anim, out_gif, fps, dpi)
    plt.close(fig)
    return out_gif


def demo_trace(duration=90., dt=.002, stride=10):
    """Synthetic run: a travelling wave of 1.9 Hz stopped by a NaCl cue at 40 s and restarted by a diacetyl cue at 58 s, with a gate that follows the state."""
    t_full = (np.arange(int(duration/dt)) + 1)*dt
    run = ((t_full < 41.) | (t_full >= 59.)).astype(float)
    smooth = np.convolve(run, np.ones(500)/500, mode='same')
    wave = .04*smooth[:, None]*np.sin(2*np.pi*(1.9*t_full[:, None] - np.arange(11)[None, :]/11.))
    keep = slice(stride - 1, None, stride)
    t = t_full[keep]
    ids = ['AWAL', 'AWAR', 'ASEL', 'ASER', 'RIAR', 'RIS', 'RMDR', 'RMDL', 'AVBL', 'AVBR', 'SMDDR', 'SMDVL']
    volt = np.stack([-30. + 25.*smooth[keep]*np.sin(2*np.pi*1.9*t + k) for k in range(len(ids))], axis=1)
    heading = np.cumsum(.001*smooth[keep])
    position = np.stack((np.cumsum(2e-5*smooth[keep]*np.cos(heading)), np.cumsum(2e-5*smooth[keep]*np.sin(heading))), axis=1)
    on = lambda a, b: [dict(window=[a, b], passed=True, frequency_hz=[1.9]*3, amplitudes=[.01]*3, amplitude_floor=[.003]*3, maximum_interpeak_gap_s=[.5]*3)]
    meta = dict(schema=1, id='demo', case='nominal (synthetic)', values={}, events=[[40., 42., 'stop'], [58., 60., 'start']], active_windows=[[30., 40.], [68., 78.], [78., 88.]], rest_windows=[[48., 58.]],
                groups=['demo group'], senders=[['demo group', 'AWAL']], dt=dt, stride=stride, block=None,
                metrics=dict(control_passed=True, initial_movement_passed=True, on=on(30., 40.) + on(68., 78.) + on(78., 88.), off=[dict(window=[48., 58.], passed=True, maximum_raw_joint_range_rad=3e-5)]))
    return dict(t=t, angles_full=wave.astype(np.float32), angles=wave[keep].astype(np.float32), position=position.astype(np.float32), heading=heading.astype(np.float32), voltage=volt.astype(np.float16),
                activation=np.zeros((len(t), 4), np.float16), h_rmdr=(.3 + .38*smooth[keep]).astype(np.float32), receptor=np.zeros((len(t), 3), np.float32), level=np.zeros((len(t), 1), np.float32),
                drive=np.stack([np.where((t > 58) & (t < 66), .3, 0.)], axis=1).astype(np.float32), ids=ids, meta=meta, path='demo', **demo_network(volt, ids))


def demo_network(volt, ids):
    """Synthetic network arrays of the export (indicator, synapse strengths, reversals, release parameters)."""
    rng = np.random.default_rng(0)
    n = len(ids)
    return dict(indicator=np.clip((volt.astype(float) + 60.)/60., 0., 1.).astype(np.float16), chem=((rng.random((n, n)) > .7)*rng.random((n, n))).astype(np.float32),
                gap=np.triu((rng.random((n, n)) > .9)*rng.random((n, n)), 1).astype(np.float32), syn_rev=np.where(rng.random((n, n)) > .5, 0., -85.).astype(np.float32),
                release_threshold=np.full(n, -40., np.float32), release_slope=np.full(n, 5., np.float32))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('mode', choices=('overview', 'compare', 'phase', 'animate', 'all'))
    p.add_argument('traces', nargs='*', type=Path, help='trace .npz files (animate: up to three)')
    p.add_argument('--out-dir', type=Path, default=Path('.'))
    p.add_argument('--name', default='run', help='file name stem of the compare, phase and animate outputs')
    p.add_argument('--t0', type=float, default=0.)
    p.add_argument('--t1', type=float)
    p.add_argument('--fps', type=int, default=20)
    p.add_argument('--speed', type=float, default=1., help='simulated seconds per real second; the 1.9 Hz gait aliases above about 3')
    p.add_argument('--dpi', type=int, default=80)
    p.add_argument('--format', choices=('gif', 'mp4'), default='gif', help='mp4 plays in QuickTime with pause and scrubbing; needs ffmpeg (brew install ffmpeg, or pip install imageio-ffmpeg)')
    p.add_argument('--bend-gain', type=float, default=4., help='display-only multiplier of the joint angles in the animation (real bends are small)')
    p.add_argument('--demo', action='store_true')
    a = p.parse_args()
    a.out_dir.mkdir(parents=True, exist_ok=True)
    traces = [demo_trace()] if a.demo else [load_trace(x) for x in a.traces]
    if a.mode in ('overview', 'all'):
        for tr in traces:
            print(overview(tr, a.out_dir/('overview-%s-%s.png' % (tr['meta']['case'].split()[0].replace(':', '_'), tr['meta']['id']))))
    if a.mode in ('compare', 'all'):
        print(compare(traces, a.out_dir/('compare-%s.png' % a.name)))
    if a.mode in ('phase', 'all'):
        print(phase(traces, a.out_dir/('phase-%s.png' % a.name)))
    if a.mode in ('animate', 'all'):
        print(animate(traces[:3], a.out_dir/('animation-%s.%s' % (a.name, a.format)), t0=a.t0, t1=a.t1, fps=a.fps, speed=a.speed, dpi=a.dpi, bend_gain=a.bend_gain))
    return 0


if __name__ == '__main__':
    sys.exit(main())
