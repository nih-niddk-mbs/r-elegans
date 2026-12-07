"""E205: which neurons are active in the prepared paired recordings (E049), and which behavior state drives them (analysis only, numpy).

Per recording and identified neuron: fluctuation amplitude (95th minus 5th percentile of F / median F), SNR against the frame-to-frame noise, correlations with the behavior labels of the same file (signed velocity, reversal state,
head swing |angular velocity|, head angle, |head angle|; best of lags 0-3 frames = 0-1.8 s, calcium lags behavior) and the adjusted R^2 of a linear fit on those five regressors (lag 1). Across recordings: how many recordings the neuron
appears in, the fraction in which it is active (amplitude above 0.5 and SNR above 10), mean correlations and the fraction of recordings with the same sign. Neurons seen in at least 3 recordings are classified: consistently active
(active in at least 75 % of recordings), forward-tuned (mean velocity correlation at least 0.25, same sign in at least 75 %), reversal-tuned (mean reversal correlation at least 0.25), head-swing-tuned (at least 0.2),
head-angle-tuned (absolute mean at least 0.25) and state-explained (mean adjusted R^2 at least 0.2). With --model-trace the consistently active neurons are compared with the cells whose release range exceeds 0.1 in an exported
model trace. Output: <out>/targets.json (all per-neuron statistics and the thresholds). Thresholds are arbitrary; correlation is not mechanism; identified neurons are a biased subset (head, visible cells).
"""
import argparse
import json
import os
from pathlib import Path
import sys

import numpy as np

from r_elegans.neuron_groups import GROUP_NAMES, classify

AMP, SNR = .5, 10.
LAGS = (0, 1, 2, 3)
REGRESSORS = ('velocity', 'reversal', 'head_swing', 'head_angle', 'head_bend')
MIN_RECORDINGS = 3
KEY = ('AWAL', 'AWAR', 'ASEL', 'ASER', 'AFDL', 'URXL', 'URXR', 'AIYL', 'AIBL', 'AIZL', 'RIAL', 'RIAR', 'RIS', 'RIBL', 'RIML', 'RIMR', 'AVAL', 'AVAR', 'AVBL', 'AVBR', 'AVEL', 'PVCL', 'RMDR', 'RMDL', 'RMDDL', 'RMDVR',
       'SMDDL', 'SMDVL', 'RMED', 'RMEV', 'SAADL', 'SIADL', 'VB02', 'DB01')


def data_root():
    return Path(os.environ.get('R_ELEGANS_DATA_DIR', '~/OneDrive/r-elegans')).expanduser()


def load_recording(path):
    z = np.load(path, allow_pickle=True)
    return dict(name=Path(path).stem, f=z['fluorescence'].astype(float), ok=z['fluorescence_valid'].astype(bool), idx=z['neuron_indices'], vel=z['velocity'].astype(float), vel_ok=z['velocity_valid'].astype(bool),
                rev=z['reversal_vec'].astype(float), rev_ok=z['reversal_vec_valid'].astype(bool), ha=z['head_angle'].astype(float), ha_ok=z['head_angle_valid'].astype(bool),
                av=z['angular_velocity'].astype(float), av_ok=z['angular_velocity_valid'].astype(bool))


def trace_activity(x):
    """Fluctuation amplitude and SNR of one trace (valid frames only)."""
    x = np.asarray(x, float)
    x = x/max(float(np.median(x)), 1e-6)
    amp = float(np.percentile(x, 95) - np.percentile(x, 5))
    dx = np.diff(x)
    noise = 1.4826*float(np.median(np.abs(dx - np.median(dx))))/np.sqrt(2.)
    return amp, amp/max(noise, 1e-6)


def regressors(rec):
    return dict(velocity=(rec['vel'], rec['vel_ok']), reversal=(rec['rev'], rec['rev_ok']), head_swing=(np.abs(rec['av']), rec['av_ok']), head_angle=(rec['ha'], rec['ha_ok']), head_bend=(np.abs(rec['ha']), rec['ha_ok']))


def lagged_corr(x, x_ok, y, y_ok, lag):
    """Correlation of x[t + lag] with y[t] over the frames where both are valid."""
    a, b = (x[lag:], y[:len(y) - lag]) if lag else (x, y)
    m = (x_ok[lag:] & y_ok[:len(y) - lag]) if lag else (x_ok & y_ok)
    if m.sum() < 20 or a[m].std() < 1e-9 or b[m].std() < 1e-9:
        return 0.
    return float(np.corrcoef(a[m], b[m])[0, 1])


def best_corr(x, x_ok, y, y_ok):
    """Signed correlation of the largest absolute value over the lags, and that lag."""
    rs = [lagged_corr(x, x_ok, y, y_ok, lag) for lag in LAGS]
    k = int(np.argmax(np.abs(rs)))
    return rs[k], LAGS[k]


def adjusted_r2(x, x_ok, reg, lag=1):
    """Adjusted R^2 of the trace x[t + lag] on the regressors at t (ordinary least squares with an intercept)."""
    cols = [reg[k][0][:len(x) - lag] for k in REGRESSORS]
    m = x_ok[lag:].copy()
    for k in REGRESSORS:
        m &= reg[k][1][:len(x) - lag]
    if m.sum() < 50:
        return 0.
    a = np.column_stack(cols + [np.ones(len(cols[0]))])[m]
    y = x[lag:][m]
    coef, *_ = np.linalg.lstsq(a, y, rcond=None)
    ss_res, ss_tot = float(((y - a @ coef)**2).sum()), float(((y - y.mean())**2).sum())
    if ss_tot < 1e-12:
        return 0.
    n, p = len(y), len(REGRESSORS)
    return float(1. - (ss_res/(n - p - 1))/(ss_tot/(n - 1)))


def analyse_recording(rec):
    """One dict per identified neuron of the recording."""
    reg = regressors(rec)
    out = []
    for j in range(rec['f'].shape[1]):
        ok = rec['ok'][:, j]
        x = rec['f'][:, j]/max(float(np.median(rec['f'][ok, j])), 1e-6)
        amp, snr = trace_activity(rec['f'][ok, j])
        row = dict(index=int(rec['idx'][j]), amp=amp, snr=snr, active=bool(amp > AMP and snr > SNR), r2=adjusted_r2(x, ok, reg))
        for k in REGRESSORS:
            row['r_' + k], row['lag_' + k] = best_corr(x, ok, reg[k][0], reg[k][1])
        out.append(row)
    return out


def aggregate(per_recording, ids):
    """Per canonical neuron: recordings, active rate, mean amplitude, mean correlations with same-sign fractions, mean adjusted R^2 and the class flags."""
    by = {}
    for rows in per_recording:
        for r in rows:
            by.setdefault(r['index'], []).append(r)
    out = {}
    for index, rs in by.items():
        d = dict(name=ids[index], n_rec=len(rs), active_rate=float(np.mean([r['active'] for r in rs])), amp=float(np.mean([r['amp'] for r in rs])), r2=float(np.mean([r['r2'] for r in rs])))
        for k in REGRESSORS:
            vals = np.array([r['r_' + k] for r in rs])
            mean = float(vals.mean())
            d['r_' + k] = mean
            d['same_' + k] = float(np.mean(np.sign(vals) == np.sign(mean))) if mean else 0.
        enough = d['n_rec'] >= MIN_RECORDINGS
        d['flags'] = dict(
            consistently_active=bool(enough and d['active_rate'] >= .75), quiet=bool(enough and d['active_rate'] <= .25),
            forward=bool(enough and d['r_velocity'] >= .25 and d['same_velocity'] >= .75), reversal=bool(enough and d['r_reversal'] >= .25 and d['same_reversal'] >= .75),
            head_swing=bool(enough and d['r_head_swing'] >= .2 and d['same_head_swing'] >= .75), head_angle=bool(enough and abs(d['r_head_angle']) >= .25 and d['same_head_angle'] >= .75),
            state_explained=bool(enough and d['r2'] >= .2))
        out[index] = d
    return out


def model_active(trace_path, window=(20., 38.)):
    """Cells of an exported model trace whose release range exceeds 0.1 in the window, and their release ranges."""
    z = np.load(trace_path, allow_pickle=False)
    ids = [str(x) for x in z['ids']]
    w = (z['t'] >= window[0]) & (z['t'] < window[1])
    v = z['voltage'].astype(float)[w]
    rel = 1./(1. + np.exp(-(v - z['release_threshold'])/z['release_slope']))
    r = np.ptp(rel, axis=0)
    return {ids[i]: float(r[i]) for i in range(len(ids))}


def report(table, ids, model=None, top=25):
    group = classify(ids)
    seen = [d for d in table.values() if d['n_rec'] >= MIN_RECORDINGS]
    print('%d identified neurons in total, %d in at least %d recordings' % (len(table), len(seen), MIN_RECORDINGS))
    names = ('consistently_active', 'quiet', 'forward', 'reversal', 'head_swing', 'head_angle', 'state_explained')
    print('classes among the %d (neurons can be in several): %s' % (len(seen), ', '.join('%s %d' % (n, sum(d['flags'][n] for d in seen)) for n in names)))
    print('consistently active by group: ' + ', '.join('%s %d of %d' % (GROUP_NAMES[g], sum(1 for d in seen if group[ids.index(d['name'])] == g and d['flags']['consistently_active']),
                                                           sum(1 for d in seen if group[ids.index(d['name'])] == g)) for g in range(5)))
    for title, flag, key in (('consistently active (largest mean amplitude)', 'consistently_active', 'amp'), ('forward-tuned (velocity correlation)', 'forward', 'r_velocity'),
                             ('reversal-tuned (reversal correlation)', 'reversal', 'r_reversal'), ('head-swing-tuned', 'head_swing', 'r_head_swing'), ('state-explained (adjusted R^2)', 'state_explained', 'r2')):
        rows = sorted((d for d in seen if d['flags'][flag]), key=lambda d: -d[key])[:top]
        print('%s: %s' % (title, ', '.join('%s %.2f' % (d['name'], d[key]) for d in rows) or 'none'))
    print('quiet in at least 75 %% of recordings (%d): %s' % (sum(d['flags']['quiet'] for d in seen), ', '.join(d['name'] for d in seen if d['flags']['quiet'])[:300]))
    by_name = {d['name']: d for d in table.values()}
    print('key cells: name (recordings, active rate, amplitude, r velocity / reversal / head swing, R^2%s)' % (', model release range' if model else ''))
    for n in KEY:
        d = by_name.get(n)
        if d:
            print('  %-6s %2d rec  active %.2f  amp %.2f  r %+.2f / %+.2f / %+.2f  R2 %.2f%s' % (n, d['n_rec'], d['active_rate'], d['amp'], d['r_velocity'], d['r_reversal'], d['r_head_swing'], d['r2'],
                                                                                         '  model %.2f' % model[n] if model and n in model else ''))
    if model:
        act = [d['name'] for d in seen if d['flags']['consistently_active']]
        hit = [n for n in act if model.get(n, 0.) > .1]
        print('model cells with release range above 0.1: %d (%s)' % (sum(1 for v in model.values() if v > .1), ', '.join(n for n, v in sorted(model.items(), key=lambda kv: -kv[1]) if v > .1)))
        print('of the %d consistently active neurons, %d have a model release range above 0.1; %d have a model release range below 0.02' % (len(act), len(hit), sum(1 for n in act if model.get(n, 0.) < .02)))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--root', type=Path, default=data_root())
    p.add_argument('--out-dir', type=Path)
    p.add_argument('--model-trace', type=Path, help='exported trace .npz of the model (scripts/trace_export.py) for the comparison')
    a = p.parse_args()
    ids = [str(x) for x in np.load(a.root/'processed/synapse_polarity_v1/network.npz', allow_pickle=False)['neuron_ids']]
    files = sorted((a.root/'processed/calcium/paired_E049_v1').glob('*.npz'))
    per = [analyse_recording(load_recording(f)) for f in files]
    table = aggregate(per, ids)
    print('%d recordings from %s' % (len(files), a.root/'processed/calcium/paired_E049_v1'))
    report(table, ids, model_active(a.model_trace) if a.model_trace else None)
    out = a.out_dir or a.root/'processed/neuron_activity_targets_v1'
    out.mkdir(parents=True, exist_ok=True)
    (out/'targets.json').write_text(json.dumps(dict(thresholds=dict(amplitude=AMP, snr=SNR, min_recordings=MIN_RECORDINGS, lags_frames=LAGS), recordings=[f.stem for f in files], neurons=sorted(table.values(), key=lambda d: d['name'])), indent=1))
    print('wrote %s' % (out/'targets.json'))
    return 0


if __name__ == '__main__':
    sys.exit(main())
