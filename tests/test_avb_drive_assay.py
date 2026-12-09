import numpy as np
import pytest

from scripts import avb_drive_assay as aa
from scripts import isolated_cells as ic


def masks():
    chem = np.zeros((4, 4), bool)
    for post, pre in ((1, 0), (2, 3), (3, 0), (0, 1)):
        chem[post, pre] = True
    gap = np.zeros((4, 4), bool)
    for p, q in ((0, 1), (1, 2), (0, 3)):
        gap[p, q] = gap[q, p] = True
    return dict(channels=np.ones((4, 2), bool), chemical=chem, gap=gap)


def test_only_the_avb_to_cord_edges_and_avb_cord_gap_junctions_are_restored():
    m = masks()
    v = aa.avb_vector(m, cords=np.array([1, 2]), avb=np.array([0]), titration=np.zeros(8), scale=4.)
    n_dens, n_chem = 8, 4
    post, pre = np.nonzero(m['chemical'])
    kept = [(int(a), int(b)) for a, b, x in zip(post, pre, v[n_dens:n_dens + n_chem]) if x > ic.OFF]
    assert kept == [(1, 0)] and v[n_dens:n_dens + n_chem][(post == 1) & (pre == 0)] == pytest.approx(np.log(4.))
    p, q = np.nonzero(np.triu(m['gap'], 1))
    gap_kept = [(int(a), int(b)) for a, b, x in zip(p, q, v[n_dens + n_chem:]) if x > ic.OFF]
    assert gap_kept == [(0, 1)]
    assert np.all(v[:n_dens] == 0.)


def test_titration_is_added_to_the_densities_and_receivers_follow_the_kept_edges():
    m = masks()
    t = np.arange(8, dtype=float)
    assert np.allclose(aa.avb_vector(m, np.array([1, 2]), np.array([0]), t, 1., titrate=1.)[:8], t)
    assert np.allclose(aa.avb_vector(m, np.array([1, 2]), np.array([0]), t, 1., titrate=0.)[:8], 0.)
    assert aa.receivers(m, np.array([1, 2]), np.array([0])).tolist() == [True, False]
