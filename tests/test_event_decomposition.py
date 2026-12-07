from scripts import event_decomposition as ed
from r_elegans import behavior_control as bc


def test_subsets_cover_all_eight_combinations_of_the_three_extra_events():
    s = ed.subsets()
    assert len(s) == 8 and () in s and ('early', 'rest', 'late') in s and len(set(s)) == 8


def test_events_are_the_nominal_ones_plus_the_chosen_extras_and_the_full_set_is_the_redundant_case():
    nominal = bc.ControlProtocol().events()
    assert ed.WithEvents().events() == nominal
    assert ed.WithEvents(extras=('early',)).events() == nominal + [(32., 34., 'start')]
    assert sorted(ed.WithEvents(extras=('early', 'rest', 'late')).events()) == sorted(bc.ControlProtocol(redundant=True).events())
    assert ed.WithEvents(extras=('late',)).windows() == bc.ControlProtocol().windows() == bc.ControlProtocol(redundant=True).windows()


def test_format_line_reports_flags_largest_frequency_gap_and_rest():
    m = dict(on=[dict(passed=True, frequency_hz=[1.9, 1.95, None], maximum_interpeak_gap_s=[.5, .9, .7]),
                 dict(passed=False, frequency_hz=[2.06, 2.06, 2.05], maximum_interpeak_gap_s=[1., 1., .8]),
                 dict(passed=False, frequency_hz=[None, None, None], maximum_interpeak_gap_s=[10., 10., 10.])],
             off=[dict(maximum_raw_joint_range_rad=1.7e-4)])
    line = ed.format_line(m)
    assert line.startswith('PFF') and '1.95/2.06/-' in line and '0.90/1.00/10.00' in line and '1.7e-04' in line
