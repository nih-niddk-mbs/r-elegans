import numpy as np
import pytest

from scripts import rmdr_inputs as ri


def test_partner_table_splits_by_reversal_and_ranks_by_weight():
    w = np.array([0., 3., 1., 2., 5., 0.5])
    e = np.array([0., 0., -80., -80., -10., -50.])
    t = ri.partner_table(w, e, list('ABCDEF'), k=2)
    assert [r['name'] for r in t['excitatory']] == ['E', 'B'] and [r['name'] for r in t['inhibitory']] == ['D', 'C'] and t['other'] == 1


def test_partner_effects_report_the_conductance_change_by_class_and_the_top_contributors():
    T = 50
    ref = np.full((T, 3), -60.)
    cue = ref.copy()
    cue[10:30, 0] = 20.     # excitatory partner active, t = 2.2 .. 6.0 s
    cue[10:30, 1] = 20.     # inhibitory partner active
    w = np.array([2., 4., 1.])
    e = np.array([0., -85., 0.])
    out = ri.partner_effects(cue, ref, w, e, np.full(3, -40.), np.full(3, 5.), (2., 6.), ['exc', 'inh', 'idle'], k=2)
    assert out['delta_g_exc_nS'] > 1.5 and out['delta_g_inh_nS'] > 3.
    assert [r['name'] for r in out['top']] == ['inh', 'exc'] and out['top'][0]['reversal_mV'] == -85.
