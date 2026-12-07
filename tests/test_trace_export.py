import numpy as np

from r_elegans import behavior_control as bc
from scripts import trace_export as te


def test_protocol_for_accepts_named_cases_and_event_subsets():
    assert te.protocol_for('redundant') == bc.case_protocol('redundant')
    ev = te.protocol_for('ev:early+rest')
    assert ev.events() == bc.ControlProtocol().events() + [(32., 34., 'start'), (52., 54., 'stop')]
    assert te.protocol_for('ev:').events() == bc.ControlProtocol().events()


def test_metrics_summary_is_json_serialisable_and_keeps_the_flags_and_rest_ranges():
    import json
    m = dict(control_passed=False, initial_movement_passed=True,
             on=[dict(window=(30., 40.), passed=True, frequency_hz=[1.9, None, 1.9], amplitudes=np.array([.01, .02, .03]), amplitude_floor=np.array([.003]*3), maximum_interpeak_gap_s=[.5, .6, .7])],
             off=[dict(window=(48., 58.), passed=False, maximum_raw_joint_range_rad=np.float64(1.7e-4))])
    s = te.metrics_summary(m)
    json.dumps(s)
    assert s['on'][0]['passed'] is True and s['off'][0]['maximum_raw_joint_range_rad'] == 1.7e-4 and s['control_passed'] is False
