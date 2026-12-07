"""E199: neuron-level views of exported traces (`scripts/trace_export.py`): a simulated calcium-imaging movie, a network activity movie and an all-neuron carpet.

calcium    anatomical head image: every neuron that has a canonical head position (`scripts/build_neuron_atlas.py`, Randi 2023 NeuroPAL labels) is a blob whose brightness is the model's calcium indicator
           (GCaMP-like readout: Hill function of the cell's calcium, Kd 0.3 uM, tau 0.5 s) minus the cell's resting level, on one common scale; below it the ventral cord motor neurons (schematic: ordered by neuron
           number, evenly spaced; not anatomical positions), the worm and the RMDR gate / joint-range strips with a time cursor. --signal voltage shows membrane voltage instead.
network    key cells in layers (sensory, start-route partners, integrators, command, head motor, body motor examples) with the model's own effective synapse strengths of that run; node size = release, node colour =
           calcium or voltage, edge opacity = presynaptic release x strength (red excitatory, blue inhibitory, grey gap junction)
carpet     all neurons as rows ordered by hierarchical clustering of their calcium-indicator traces (voltage in the second panel)
--demo     synthetic trace and atlas (smoke test, not simulation output)
Neurons without a head position are not drawn in the head image; positions are an anatomical display layout, not a property of the simulated cells.
"""
import argparse
from pathlib import Path
import re
import sys

import numpy as np

from scripts import render_traces as rt

KEY_LABELS = ('AWAL', 'AWAR', 'ASEL', 'ASER', 'RIAR', 'RIAL', 'RIS', 'RMDR', 'RMDL', 'AVBL', 'AVAL', 'SMDDR', 'URXR', 'IL2L', 'RMFL')
GCAMP = ['#000000', '#06280a', '#1c8c2c', '#7be07b', '#eaffea']
VC_CLASSES = ('DA', 'DB', 'VA', 'VB', 'DD', 'VD', 'AS', 'VC')
NETWORK_STAGES = (('sensory', ('AWAL', 'AWAR', 'ASEL', 'ASER')),
                  ('start-route\npartners', ('URXR', 'IL2L', 'RMFL', 'RIS')),
                  ('sensory\nintegrators', ('AIYL', 'AIYR', 'AIBL', 'AIBR', 'AIZL', 'AIZR', 'RIAL', 'RIAR')),
                  ('command and\npremotor', ('RIBL', 'RIBR', 'RIML', 'RIMR', 'AVAL', 'AVAR', 'AVBL', 'AVBR', 'PVCL', 'PVCR')),
                  ('head motor', ('SMDDL', 'SMDDR', 'SMDVL', 'SMDVR', 'RMDL', 'RMDR', 'RMDDL', 'RMDDR', 'RMDVL', 'RMDVR')),
                  ('body motor\n(examples)', ('DB01', 'DB04', 'DB07', 'DA01', 'VB01', 'VB06', 'VB11', 'VA01')))


def load_atlas(path):
    z = np.load(path, allow_pickle=False)
    return dict(names=[str(x) for x in z['names']], xyz=np.asarray(z['xyz'], float))


def demo_atlas(ids, seed=1):
    rng = np.random.default_rng(seed)
    return dict(names=list(ids), xyz=np.column_stack((rng.uniform(-.7, .7, len(ids)), rng.uniform(-.25, .25, len(ids)), rng.uniform(-.25, .25, len(ids)))))


def place(ids, atlas):
    """Indices into ids and head positions [k, 3] (x anterior, y dorsal, z right) of the neurons that have one."""
    pos = {n: i for i, n in enumerate(atlas['names'])}
    idx = [i for i, n in enumerate(ids) if n in pos]
    return idx, np.array([atlas['xyz'][pos[ids[i]]] for i in idx]).reshape(-1, 3)


def cord_layout(ids):
    """(index in ids, class row, position 0-1) of the ventral cord motor neurons; schematic: ordered by neuron number, evenly spaced."""
    out = []
    for k, cls in enumerate(VC_CLASSES):
        members = sorted((int(n[len(cls):]), i) for i, n in enumerate(ids) if re.fullmatch(cls + r'\d+', n))
        out.extend((i, k, r/max(len(members) - 1, 1)) for r, (_, i) in enumerate(members))
    return out


def activity(trace, signal='calcium', gamma=.6, scale='common'):
    """Display brightness [steps, cells] in 0-1: indicator minus each cell's 10th percentile, on one common scale (scale='common') or on each cell's own 99.5th percentile with a floor of 1e-3 indicator units
    (scale='cell', shows small signals; cells below the floor stay dim), or voltage within each cell's 1-99 percent range (floor 1 mV)."""
    if signal == 'calcium':
        f = trace['indicator'].astype(float)
        d = f - np.percentile(f, 10, axis=0)
        top = np.maximum(np.percentile(d, 99.5, axis=0), 1e-3) if scale == 'cell' else max(float(np.percentile(d, 99.5)), 1e-6)
        return np.clip(d/top, 0., 1.)**gamma
    v = trace['voltage'].astype(float)
    lo, hi = np.percentile(v, 1, axis=0), np.percentile(v, 99, axis=0)
    return np.clip((v - lo)/np.maximum(hi - lo, 1.), 0., 1.)


def release(trace):
    """Presynaptic release [steps, cells]: sigmoid((V - threshold)/slope) as in the model's chemical synapses."""
    return 1./(1. + np.exp(-(trace['voltage'].astype(float) - trace['release_threshold'])/trace['release_slope']))


def gcamp_cmap():
    from matplotlib.colors import LinearSegmentedColormap
    return LinearSegmentedColormap.from_list('gcamp', GCAMP)


def signal_cmap(signal):
    import matplotlib.pyplot as plt
    return gcamp_cmap() if signal == 'calcium' else plt.get_cmap('magma')


def carpet_order(a):
    """Row order by average-linkage clustering of correlation distance; constant rows go last."""
    from scipy.cluster.hierarchy import leaves_list, linkage
    live = np.flatnonzero(a.std(axis=0) > 1e-6*max(float(a.std(axis=0).max()), 1e-12))
    dead = np.setdiff1d(np.arange(a.shape[1]), live)
    z = (a[:, live] - a[:, live].mean(axis=0))/a[:, live].std(axis=0)
    dist = np.clip(1. - np.corrcoef(z.T), 0., 2.)
    iu = np.triu_indices(len(live), 1)
    order = live[leaves_list(linkage(dist[iu], 'average'))]
    return np.concatenate((order, dead))


def carpet(trace, out_png):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    t, ids = trace['t'], trace['ids']
    ind = trace['indicator'].astype(float)
    order = carpet_order(ind)
    fig, ax = plt.subplots(2, 1, figsize=(14, 15), sharex=True)
    a = activity(trace, 'calcium', gamma=1.)[:, order]
    ax[0].imshow(a.T, aspect='auto', origin='lower', extent=[t[0], t[-1], -.5, len(order) - .5], cmap=gcamp_cmap(), interpolation='nearest')
    v = trace['voltage'].astype(float)[:, order]
    ax[1].imshow(v.T, aspect='auto', origin='lower', extent=[t[0], t[-1], -.5, len(order) - .5], cmap='magma', interpolation='nearest')
    ax[0].set_title('calcium indicator (resting level subtracted, common scale); %s' % rt.title_of(trace), fontsize=9)
    ax[1].set_title('membrane voltage (mV)', fontsize=9)
    for a_ in ax:
        rt.cue_spans(a_, trace['meta']['events'], alpha=.12, labels=False)
        a_.set_yticks([k for k, i in enumerate(order) if ids[i] in KEY_LABELS])
        a_.set_yticklabels([ids[i] for i in order if ids[i] in KEY_LABELS], fontsize=7)
        a_.set_ylabel('neurons, clustered by activity')
    ax[1].set_xlabel('time (s)')
    fig.tight_layout()
    fig.savefig(out_png, dpi=100)
    plt.close(fig)
    return out_png


def stage_layout(ids):
    """Node positions of the layered network view: {cell: (x, y)} and the column titles."""
    pos, titles = {}, []
    for col, (title, cells) in enumerate(NETWORK_STAGES):
        present = [c for c in cells if c in ids]
        titles.append((col, title))
        for k, c in enumerate(present):
            pos[c] = (col, -(k - (len(present) - 1)/2.))
    return pos, titles


def select_edges(trace, cells, n_chem=140, n_gap=40):
    """Strongest chemical edges (pre, post, strength, excitatory) and gap junctions among the cells."""
    ids = trace['ids']
    idx = [ids.index(c) for c in cells]
    chem = trace['chem']
    rev = trace['syn_rev']
    rows = []
    for post in idx:
        for pre in idx:
            if pre != post and chem[post, pre] > 0:
                e = rev[post, pre] if rev.ndim == 2 else rev[pre]
                rows.append((pre, post, float(chem[post, pre]), bool(e > -40.)))
    rows = sorted(rows, key=lambda r: -r[2])[:n_chem]
    gaps = sorted(((i, j, float(trace['gap'][i, j] + trace['gap'][j, i])) for a, i in enumerate(idx) for j in idx[a + 1:] if trace['gap'][i, j] + trace['gap'][j, i] > 0), key=lambda r: -r[2])[:n_gap]
    return rows, gaps


def network_movie(trace, out, signal='calcium', t0=0., t1=None, fps=20, speed=1., dpi=80, scale='common'):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.animation import FuncAnimation
    from matplotlib.collections import LineCollection
    ids = trace['ids']
    pos, titles = stage_layout(ids)
    cells = list(pos)
    chem_rows, gap_rows = select_edges(trace, cells)
    a_sig, rel = activity(trace, signal, scale=scale), release(trace)
    cmap = signal_cmap(signal)
    t1 = min(t1 if t1 is not None else 1e9, trace['t'][-1])
    frames = np.arange(t0, t1, speed/fps)
    fig = plt.figure(figsize=(12, 8.4))
    gs = fig.add_gridspec(3, 1, height_ratios=[5, 1, 1.3], hspace=.3, left=.08, right=.98, top=.95, bottom=.07)
    ax = fig.add_subplot(gs[0])
    ax.set_facecolor('#0b0b0b')
    ax.set_xlim(-.6, len(NETWORK_STAGES) - .4)
    ax.set_ylim(-5.6, 5.6)
    ax.set_xticks([c for c, _ in titles])
    ax.set_xticklabels([t for _, t in titles], fontsize=8)
    ax.set_yticks([])
    gmax = max([r[2] for r in chem_rows] or [1.])
    xy = lambda i: pos[ids[i]]
    chem_lc = LineCollection([[xy(p), xy(q)] for p, q, _, _ in chem_rows], linewidths=[.4 + 2.2*w/gmax for _, _, w, _ in chem_rows])
    gap_lc = LineCollection([[xy(p), xy(q)] for p, q, _ in gap_rows], linewidths=1.2, linestyles=':')
    ax.add_collection(chem_lc)
    ax.add_collection(gap_lc)
    node_idx = [ids.index(c) for c in cells]
    pts = np.array([pos[c] for c in cells])
    nodes = ax.scatter(pts[:, 0], pts[:, 1], s=120, edgecolors='#888888', linewidths=.8, zorder=3)
    for c, (x, y) in pos.items():
        ax.text(x, y - .33, c, color='#dddddd', fontsize=6, ha='center', va='top', zorder=4)
    banner = ax.text(.5, .97, '', transform=ax.transAxes, ha='center', va='top', fontsize=11, fontweight='bold', color='w')
    clock = ax.text(.01, .97, '', transform=ax.transAxes, ha='left', va='top', fontsize=8, color='w')
    gate_ax, rng_ax = fig.add_subplot(gs[1]), fig.add_subplot(gs[2], sharex=None)
    gate_ax.plot(trace['t'], trace['h_rmdr'], 'k', lw=1)
    s, r = rt.sliding_range(trace['angles_full'], trace['meta']['dt'])
    rng_ax.semilogy(s, np.maximum(r, 1e-9), 'k', lw=1)
    for a_ in (gate_ax, rng_ax):
        rt.cue_spans(a_, trace['meta']['events'], labels=False)
        a_.set_xlim(t0, t1)
    rng_ax.axhline(rt.REST_LIMIT, color='#d62728', ls='--', lw=1)
    rng_ax.set_ylim(1e-8, 1e-1)
    gate_ax.set_ylabel('RMDR gate', fontsize=7)
    rng_ax.set_ylabel('joint range (rad)', fontsize=7)
    rng_ax.set_xlabel('time (s)')
    cursors = [a_.axvline(t0, color='k', lw=1) for a_ in (gate_ax, rng_ax)]
    base_chem = np.array([matplotlib.colors.to_rgb('#ff5a4d' if e else '#4da3ff') for _, _, _, e in chem_rows] or np.zeros((0, 3)))
    gmax_gap = max([g for _, _, g in gap_rows] or [1.])

    def update(now):
        i = min(int(np.searchsorted(trace['t'], now)), len(trace['t']) - 1)
        node_a, node_r = a_sig[i, node_idx], rel[i]
        nodes.set_facecolors(cmap(node_a))
        nodes.set_sizes(60 + 520*node_r[node_idx])
        if chem_rows:
            flow = np.array([node_r[p]*w/gmax for p, _, w, _ in chem_rows])
            chem_lc.set_colors(np.column_stack((base_chem, .05 + .95*np.clip(flow, 0, 1)**.6)))
        if gap_rows:
            gap_lc.set_colors([(.6, .6, .6, .1 + .7*min(node_r[p], node_r[q])) for p, q, _ in gap_rows])
        cues = rt.cue_now(trace['meta']['events'], now)
        banner.set_text(' + '.join(rt.CUE_NAMES[c] for c in cues))
        banner.set_color(rt.CUE_COLORS[cues[0]] if cues else 'w')
        clock.set_text('t %.1f s | %s | %s' % (now, trace['meta']['id'], trace['meta']['case']))
        for c in cursors:
            c.set_xdata([now, now])
        return []
    anim = FuncAnimation(fig, update, frames=frames, blit=False)
    rt.save_animation(anim, out, fps, dpi)
    plt.close(fig)
    return out


def calcium_movie(traces, atlas, out, signal='calcium', view='lateral', t0=0., t1=None, fps=20, speed=1., dpi=80, bend_gain=4., scale='common'):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.animation import FuncAnimation
    from matplotlib.collections import LineCollection
    n = len(traces)
    t1 = min(t1 if t1 is not None else 1e9, min(tr['t'][-1] for tr in traces))
    frames = np.arange(t0, t1, speed/fps)
    cmap = signal_cmap(signal)
    fig = plt.figure(figsize=(max(4.6*n, 7.), 10.))
    gs = fig.add_gridspec(5, n, height_ratios=[3, 1.5, 1.5, .9, 1.1], hspace=.35, left=.1, right=.98, top=.965, bottom=.06)
    head_ax, cord_ax, worm_ax, arts = [], [], [], []
    sig = [activity(tr, signal, scale=scale) for tr in traces]
    for k, tr in enumerate(traces):
        ids = tr['ids']
        idx, xyz = place(ids, atlas)
        col = 1 if view == 'lateral' else 2
        horizontal, vertical = xyz[:, 0], (xyz[:, 1] if view == 'lateral' else -xyz[:, 2])
        ax = fig.add_subplot(gs[0, k])
        ax.set_facecolor('black')
        ax.set_xlim(-.85, .85)
        ax.set_ylim(-.32, .32)
        ax.set_aspect('equal')
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_title('%s | %s\n%d of %d neurons have a head position (anterior right, %s)' % (tr['meta']['id'], tr['meta']['case'], len(idx), len(ids), 'dorsal up' if view == 'lateral' else 'left up'), fontsize=7)
        ax.scatter(horizontal, vertical, s=14, c='#1d1d1d', zorder=1)
        blobs = ax.scatter(horizontal, vertical, s=40, c=np.zeros(len(idx)), cmap=cmap, vmin=0, vmax=1, zorder=2)
        for i, h, v in zip(idx, horizontal, vertical):
            if ids[i] in KEY_LABELS:
                ax.text(h, v + .018, ids[i], color='#aaaaaa', fontsize=5, ha='center', zorder=3)
        banner = ax.text(0, .29, '', color='w', ha='center', va='top', fontsize=9, fontweight='bold')
        head_ax.append(ax)
        cax = fig.add_subplot(gs[1, k])
        cax.set_facecolor('black')
        layout = cord_layout(ids)
        cax.set_xlim(-.05, 1.05)
        cax.set_ylim(-len(VC_CLASSES) + .4, .6)
        cax.set_xticks([])
        cax.set_yticks([-j for j in range(len(VC_CLASSES))])
        cax.set_yticklabels(VC_CLASSES, fontsize=6)
        cax.set_title('ventral cord motor neurons (schematic order, not positions)', fontsize=6)
        cord_idx = [i for i, _, _ in layout]
        cord = cax.scatter([x for _, _, x in layout], [-j for _, j, _ in layout], s=30, c=np.zeros(len(layout)), cmap=cmap, vmin=0, vmax=1)
        wax = fig.add_subplot(gs[2, k])
        wax.set_aspect('equal')
        wax.set_xlim(-.8, .8)
        wax.set_ylim(-.8, .8)
        wax.set_xticks([])
        wax.set_yticks([])
        outline = LineCollection([], colors='#222222', linewidths=10, capstyle='round')
        lc = LineCollection([], cmap='RdBu_r', linewidths=6, capstyle='round')
        lc.set_clim(-.06, .06)
        wax.add_collection(outline)
        wax.add_collection(lc)
        info = wax.text(-.76, -.76, '', fontsize=6.5, va='bottom')
        arts.append(dict(idx=idx, blobs=blobs, cord=cord, cord_idx=cord_idx, banner=banner, outline=outline, lc=lc, info=info))
    gate_ax = fig.add_subplot(gs[3, :])
    rng_ax = fig.add_subplot(gs[4, :])
    sliding = [rt.sliding_range(tr['angles_full'], tr['meta']['dt']) for tr in traces]
    for tr in traces:
        gate_ax.plot(tr['t'], tr['h_rmdr'], lw=1, label=tr['meta']['id'])
    for s, r in sliding:
        rng_ax.semilogy(s, np.maximum(r, 1e-9), lw=1)
    for a_ in (gate_ax, rng_ax):
        rt.cue_spans(a_, traces[0]['meta']['events'], labels=False)
        a_.set_xlim(t0, t1)
    gate_ax.set_ylabel('RMDR gate', fontsize=7)
    gate_ax.legend(fontsize=6, ncol=n, loc='upper right')
    rng_ax.axhline(rt.REST_LIMIT, color='#d62728', ls='--', lw=1)
    rng_ax.set_ylim(1e-8, 1e-1)
    rng_ax.set_ylabel('joint range, 1 s (rad)', fontsize=7)
    rng_ax.set_xlabel('time (s)')
    cursors = [a_.axvline(t0, color='k', lw=1) for a_ in (gate_ax, rng_ax)]

    def update(now):
        for tr, a_, (s, r), art in zip(traces, sig, sliding, arts):
            i = min(int(np.searchsorted(tr['t'], now)), len(tr['t']) - 1)
            art['blobs'].set_array(a_[i, art['idx']])
            art['blobs'].set_sizes(40 + 260*a_[i, art['idx']])
            art['cord'].set_array(a_[i, art['cord_idx']])
            pts = rt.body_points(tr['angles'][i]*bend_gain, tr['heading'][i], tr['position'][i])*1e3 - tr['position'][i]*1e3
            segs = [np.stack((pts[j], pts[j + 1])) for j in range(rt.SEGMENTS)]
            art['lc'].set_segments(segs)
            art['outline'].set_segments(segs)
            art['lc'].set_array(np.concatenate((tr['angles'][i], tr['angles'][i][-1:])))
            cues = rt.cue_now(tr['meta']['events'], now)
            art['banner'].set_text(' + '.join(rt.CUE_NAMES[c] for c in cues))
            art['banner'].set_color(rt.CUE_COLORS[cues[0]] if cues else 'w')
            ri = min(int(np.searchsorted(s, now)), len(s) - 1)
            art['info'].set_text('t %.1f s | %s | gate %.2f | bend x%g' % (now, rt.state_label(r[ri]), tr['h_rmdr'][i], bend_gain))
        for c in cursors:
            c.set_xdata([now, now])
        return []
    anim = FuncAnimation(fig, update, frames=frames, blit=False)
    rt.save_animation(anim, out, fps, dpi)
    plt.close(fig)
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('mode', choices=('calcium', 'network', 'carpet'))
    p.add_argument('traces', nargs='*', type=Path)
    p.add_argument('--atlas', type=Path, help='neuron_atlas_head.npz of scripts/build_neuron_atlas.py (calcium mode)')
    p.add_argument('--out-dir', type=Path, default=Path('.'))
    p.add_argument('--name', default='run')
    p.add_argument('--signal', choices=('calcium', 'voltage'), default='calcium')
    p.add_argument('--scale', choices=('common', 'cell'), default='common', help='calcium brightness: one scale for all cells, or each cell on its own range (shows small signals)')
    p.add_argument('--view', choices=('lateral', 'dorsal'), default='lateral')
    p.add_argument('--t0', type=float, default=0.)
    p.add_argument('--t1', type=float)
    p.add_argument('--fps', type=int, default=20)
    p.add_argument('--speed', type=float, default=1.)
    p.add_argument('--dpi', type=int, default=80)
    p.add_argument('--format', choices=('gif', 'mp4'), default='gif')
    p.add_argument('--bend-gain', type=float, default=4.)
    p.add_argument('--demo', action='store_true')
    a = p.parse_args()
    a.out_dir.mkdir(parents=True, exist_ok=True)
    traces = [rt.demo_trace()] if a.demo else [rt.load_trace(x) for x in a.traces]
    if a.mode == 'carpet':
        for tr in traces:
            print(carpet(tr, a.out_dir/('carpet-%s-%s.png' % (tr['meta']['case'].split()[0].replace(':', '_'), tr['meta']['id']))))
    elif a.mode == 'network':
        for tr in traces:
            print(network_movie(tr, a.out_dir/('network-%s-%s.%s' % (tr['meta']['case'].split()[0].replace(':', '_'), tr['meta']['id'], a.format)), a.signal, a.t0, a.t1, a.fps, a.speed, a.dpi, a.scale))
    else:
        atlas = demo_atlas(traces[0]['ids']) if a.demo else load_atlas(a.atlas)
        print(calcium_movie(traces[:3], atlas, a.out_dir/('calcium-%s.%s' % (a.name, a.format)), a.signal, a.view, a.t0, a.t1, a.fps, a.speed, a.dpi, a.bend_gain, a.scale))
    return 0


if __name__ == '__main__':
    sys.exit(main())
