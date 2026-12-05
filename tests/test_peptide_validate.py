from scripts import peptide_validate as pv


def fake_metrics():
    return dict(control_passed=False,
                on=[dict(window=[30., 40.], passed=True, frequency_hz=[1.8, 1.8, 1.8], amplitudes=[.1, .2, .3]),
                    dict(window=[68., 78.], passed=False, frequency_hz=[None, None, None], amplitudes=[0., 0., 0.])],
                off=[dict(window=[48., 58.], maximum_raw_joint_range_rad=2.8e-4, passed=False)],
                transition_latencies=[dict(settled_stop_latency_s=3.2, first_detectable_movement_latency_s=None)])


def test_summarize_case_keeps_window_flags_rest_ranges_and_latencies():
    s = pv.summarize_case(fake_metrics())
    assert s['control_passed'] is False and [w['passed'] for w in s['on']] == [True, False]
    assert s['rest_range_rad'] == [2.8e-4] and s['rest_passed'] == [False]
    assert s['stop_latency_s'] == [3.2] and s['start_latency_s'] == [None]


def test_line_formats_window_flags_and_missing_latencies():
    text = pv.line(.3, 5., 'nominal', pv.summarize_case(fake_metrics()))
    assert 'PF' in text and '2.8e-04' in text and '3.2/-' in text and 'nominal' in text
