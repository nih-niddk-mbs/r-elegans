"""Regression for E141's requested52s pulse replay being cut to50s."""
from pathlib import Path

import numpy as np
import pytest

from scripts import gait_hops as gp
from scripts import gait_restart as gr


def test_level_one_duration_covers_the_declared_late_window():
    row = gr.pulse_row(gp.mk_cfg(256, 6, 1000), {'stop': {'hop1': [], 'later': [], 'hops': 2}}, 'stop', 'RIS', 0, 'excite', 1)
    assert row['windows']['late'] == [42., 52.]
    assert gp.diagnostic_duration(row, 50.) == 52.
    with pytest.raises(ValueError, match='outside diagnostic duration'):
        gp.diagnostic_duration(dict(row, duration=50.), 50.)


@pytest.mark.parametrize('duration', [0, -1, float('nan'), float('inf')])
def test_invalid_diagnostic_duration_is_rejected(duration):
    with pytest.raises(ValueError, match='finite and positive'):
        gp.diagnostic_duration({'duration': duration}, 50.)


def test_worker_runs_and_scores_the_complete_requested_duration(monkeypatch, tmp_path):
    # Exercise run_task, with only the expensive neural/body solver replaced.
    row = dict(id='duration-regression', protocol='pulse', cfg={'gain': 1.},
               groups=[], duration=52., windows={'late': [42., 52.]}, pulses=[])
    monkeypatch.setattr(gp.gs, 'worker_context', lambda _: ({'gains': [1., 1., 1.]}, None, {'ids': ['RIS']}))
    monkeypatch.setattr(gp.ge, 'polarity_arrays', lambda _: (None, None, None, None, None))
    monkeypatch.setattr(gp.gc, 'load_base_spec', lambda: {})
    monkeypatch.setattr(gp.ge, 'build_spec_context', lambda *a: ({}, None, np.array([False])))
    monkeypatch.setattr(gp.gc, 'make_world', lambda _: (None, 50., None))
    monkeypatch.setattr(gp.ga, 'make_gait_fn', lambda _: None)
    seen = {}

    def make_run(*args, **kwargs):
        def simulate(params, times, gains):
            seen['end'] = times[-1]
            return {'dense_time_s': np.array([0., times[-1]]), 'dense_joints': np.zeros((2, 11))}
        return simulate

    def metrics(trace, windows, duration, gait, gated):
        assert duration == seen['end'] == windows['late'][1] == 52.
        return {'complete': True}

    monkeypatch.setattr(gp.sb, 'make_run', make_run)
    monkeypatch.setattr(gp.ga, 'trace_metrics', metrics)
    result = gp.run_task(Path(tmp_path), row)
    assert result['duration'] == 52. and result['metrics']['complete']
