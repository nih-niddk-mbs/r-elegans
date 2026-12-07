import numpy as np
import pytest

from scripts import paired_activity as pa


def synthetic(seed=0, frames=1600):
    rng = np.random.default_rng(seed)
    t = np.arange(frames)
    vel = np.sin(t/80.)*.1
    rev = (vel < 0).astype(float)
    ha = np.sin(t/3.)*.8
    av = np.gradient(ha)
    f = np.column_stack([
        1. + 2.*(vel/.1) + .05*rng.standard_normal(frames),            # forward-tuned
        1. + 2.*rev + .05*rng.standard_normal(frames),                 # reversal-tuned
        1. + .02*rng.standard_normal(frames),                          # quiet
        1. + 1.5*np.sin(t/500.)**2 + .05*rng.standard_normal(frames)]) # slow, active, not behavior-driven
    ok = np.ones_like(f, bool)
    one = np.ones(frames, bool)
    return dict(name='syn%d' % seed, f=f, ok=ok, idx=np.array([0, 1, 2, 3]), vel=vel, vel_ok=one, rev=rev, rev_ok=one, ha=ha, ha_ok=one, av=av, av_ok=one)


def test_trace_activity_separates_a_fluctuating_trace_from_a_quiet_one():
    rng = np.random.default_rng(1)
    amp, snr = pa.trace_activity(1. + np.sin(np.arange(1600)/60.) + .03*rng.standard_normal(1600))
    assert amp > 1.5 and snr > 10
    amp, snr = pa.trace_activity(1. + .02*rng.standard_normal(1600))
    assert amp < .2


def test_lagged_corr_finds_a_delayed_copy_and_best_corr_reports_the_lag():
    y = np.sin(np.arange(400)/9.)
    ok = np.ones(400, bool)
    x = np.roll(y, 2)
    assert pa.lagged_corr(x, ok, y, ok, 2) > .99 and pa.lagged_corr(x, ok, y, ok, 0) < .99
    r, lag = pa.best_corr(x, ok, y, ok)
    assert lag == 2 and r > .99


def test_recording_analysis_flags_the_behavior_tuned_neurons():
    rows = pa.analyse_recording(synthetic())
    assert rows[0]['active'] and rows[0]['r_velocity'] > .9 and rows[0]['r2'] > .8
    assert rows[1]['r_reversal'] > .9 and rows[1]['active']
    assert not rows[2]['active'] and rows[2]['r2'] < .1
    assert rows[3]['active'] and abs(rows[3]['r_velocity']) < .5


def test_aggregate_classifies_neurons_seen_in_enough_recordings_and_leaves_the_rest_unflagged():
    ids = ['AVAL', 'AVBL', 'RMDR', 'AWAL']
    per = [pa.analyse_recording(synthetic(seed)) for seed in range(3)] + [pa.analyse_recording(dict(synthetic(9), idx=np.array([0, 1, 2, 3])))]
    table = pa.aggregate(per[:3], ids)
    assert table[0]['n_rec'] == 3 and table[0]['flags']['forward'] and table[0]['flags']['consistently_active']
    assert table[1]['flags']['reversal'] and not table[1]['flags']['forward']
    assert table[2]['flags']['quiet'] and not table[2]['flags']['consistently_active']
    few = pa.aggregate(per[:2], ids)
    assert not any(few[0]['flags'].values())


def test_report_runs_on_synthetic_tables(capsys):
    ids = ['AVAL', 'AVBL', 'RMDR', 'AWAL'] + ['X%d' % i for i in range(10)]
    table = pa.aggregate([pa.analyse_recording(synthetic(s)) for s in range(3)], ids)
    pa.report(table, ids, model=dict(AVAL=.5, AVBL=.0, RMDR=.7, AWAL=.0))
    out = capsys.readouterr().out
    assert 'consistently active' in out and 'forward-tuned' in out and 'AVAL' in out and 'model release range' in out
