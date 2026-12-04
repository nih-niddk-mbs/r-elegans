"""E157b: which neurons carry each cue's effect? Differences of the saved neuron voltage blocks of the E157 worlds.

start_at_rest     nominal - start-blocked     (diacetyl start cue on the stopped worm; 58-66 s)
start_on_running  stop-blocked - no-cue       (diacetyl start cue on the running worm; 58-66 s)
stop_on_running   start-blocked - no-cue      (NaCl stop cue on the running worm; 40-48 s)
Per neuron the signed voltage difference (mV) at its largest absolute value in the window; the top neurons by absolute size are listed. Reads cue_paths.npz; nothing is simulated.
"""
import argparse
import json
from pathlib import Path
import sys

import numpy as np

DT_REC = .2
EFFECTS = {'start_at_rest': ('nominal', 'start-blocked', (58., 66.)), 'start_on_running': ('stop-blocked', 'no-cue', (58., 66.)), 'stop_on_running': ('start-blocked', 'no-cue', (40., 48.))}


def top_responders(diff, window, names, k=12, dt=DT_REC):
    """diff (T, N) voltage differences sampled every dt seconds (sample i ends at (i+1) dt); the k neurons with the largest absolute difference inside window."""
    t = (np.arange(len(diff)) + 1)*dt
    m = (t >= window[0]) & (t < window[1])
    d = diff[m]
    idx = np.argmax(np.abs(d), axis=0)
    peak = d[idx, np.arange(d.shape[1])]
    order = np.argsort(-np.abs(peak))[:k]
    return [dict(name=names[i], peak_mV=float(peak[i]), t_peak_s=float(t[m][idx[i]])) for i in order]


def sign_balance(diff, window, dt=DT_REC):
    t = (np.arange(len(diff)) + 1)*dt
    m = (t >= window[0]) & (t < window[1])
    mean = diff[m].mean(axis=0)
    return dict(mean_abs_mV=float(np.abs(mean).mean()), positive=int((mean > 0).sum()), negative=int((mean < 0).sum()))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--run-dir', type=Path, required=True)
    p.add_argument('--attractor-dir', type=Path, required=True)
    p.add_argument('--top', type=int, default=12)
    a = p.parse_args()
    from scripts import benchmark_gpu_rollout as bg
    ids = list(bg.setup(a.run_dir)['masks']['ids'])
    z = np.load(a.attractor_dir/'cue_paths.npz')
    names = ids if len(ids) == z['nominal_volt'].shape[1] else [str(i) for i in range(z['nominal_volt'].shape[1])]
    out = {}
    for name, (w1, w0, win) in EFFECTS.items():
        diff = z[f'{w1}_volt'] - z[f'{w0}_volt']
        out[name] = dict(window=win, balance=sign_balance(diff, win), top=top_responders(diff, win, names, a.top))
        print(name, json.dumps(out[name]['balance']))
        for r in out[name]['top']:
            print('   %-8s %9.3f mV at %.1f s' % (r['name'], r['peak_mV'], r['t_peak_s']))
    (a.attractor_dir/'cue_responders.json').write_text(json.dumps(out, indent=1))
    return 0


if __name__ == '__main__':
    sys.exit(main())
