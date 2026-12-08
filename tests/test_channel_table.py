import numpy as np

from scripts import channel_table as ct


def test_class_channel_table_reports_free_fraction_present_fraction_and_median_conductance():
    free = np.array([[True, False], [True, True], [False, False]])
    conductance = np.array([[0., 3.], [1., 2.], [5., 0.]])
    members = {'A': np.array([0, 1]), 'B': np.array([2]), 'C': np.array([], int)}
    out = ct.class_channel_table(members, free, conductance)
    assert set(out) == {'A', 'B'}
    assert out['A'][0] == (1.0, .5, .5) and out['A'][1] == (.5, 1.0, 2.5) and out['B'][0] == (0., 1., 5.) and out['B'][1] == (0., 0., 0.)
