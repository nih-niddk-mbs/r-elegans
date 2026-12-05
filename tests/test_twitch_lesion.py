import numpy as np
import pytest

from scripts import twitch_lesion as tl


def test_cell_lesion_vector_scales_outgoing_chemical_edges_and_the_cells_gap_pairs_only():
    chem = (np.array([1, 2, 0, 2]), np.array([0, 0, 1, 2]))     # (post, pre): edges 0->1, 0->2, 1->0, 2->2
    gap = (np.array([0, 0, 1]), np.array([1, 2, 2]))            # pairs (0,1), (0,2), (1,2)
    v = tl.cell_lesion_vector(chem, gap, (3, 4, 3), cell=0, delta=-4.6)
    assert v.shape == (10,) and np.allclose(v[:3], 0.)
    assert np.allclose(v[3:7], [-4.6, -4.6, 0., 0.])           # pre == 0
    assert np.allclose(v[7:], [-4.6, -4.6, 0.])                # pairs touching cell 0


def test_twitch_rows_report_response_range_baseline_range_and_watched_voltage_change():
    t = 57.4 + (np.arange(160) + 1)*.05                         # 8 s
    angles = np.zeros((2, 160, 3))
    angles[1, (t >= 58.) & (t < 61.5), 0] = np.linspace(0., .04, int(((t >= 58.) & (t < 61.5)).sum()))
    volt = np.zeros((2, 160, 4))
    volt[1, t >= 58.2, 2] = 7.
    rows = tl.twitch_rows(['control', 'x'], t, angles, volt, ['a', 'b', 'SMDDR', 'RIAR'])
    assert rows[0]['twitch'] == 0. and rows[1]['twitch'] == pytest.approx(.04, rel=.05) and rows[1]['baseline'] == 0.
    assert rows[1]['dv']['SMDDR'] == pytest.approx(7.) and rows[1]['dv']['RIAR'] == 0.
