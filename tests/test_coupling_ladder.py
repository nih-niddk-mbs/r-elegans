from types import SimpleNamespace

import numpy as np
import pytest

from scripts import coupling_ladder as cl
from scripts import isolated_cells as ic


def test_ladder_vector_restores_the_b_b_chemical_block_and_gap_junctions_only_when_asked():
    chem = np.zeros((4, 4), bool)
    for post, pre in ((1, 0), (2, 3), (3, 0), (0, 1)):
        chem[post, pre] = True
    gap = np.zeros((4, 4), bool)
    for p, q in ((0, 1), (1, 2), (0, 3)):
        gap[p, q] = gap[q, p] = True
    masks = dict(channels=np.ones((4, 2), bool), chemical=chem, gap=gap)
    post, pre = np.nonzero(chem)
    pi, qi = np.nonzero(np.triu(gap, 1))
    layout = SimpleNamespace(block=np.where((post == 2) & (pre == 3), cl.BB_BLOCK, 16), gap_kind=np.where((pi == 1) & (qi == 2), 1, 0))
    kw = dict(masks=masks, layout=layout, cords=np.array([1, 2]), avb=np.array([0]), titration=np.zeros(8))
    off = cl.ladder_vector(chem_bb=0., gap_bb=0., **kw)
    n_chem = 4
    assert (off[8:8 + n_chem] > ic.OFF).sum() == 1 and (off[8 + n_chem:] > ic.OFF).sum() == 1          # only the AVB edge and the AVB gap
    on = cl.ladder_vector(chem_bb=3., gap_bb=2., **kw)
    assert (on[8:8 + n_chem] > ic.OFF).sum() == 2 and (on[8 + n_chem:] > ic.OFF).sum() == 2
    assert on[8:8 + n_chem][(post == 2) & (pre == 3)][0] == pytest.approx(np.log(3.))
    assert on[8 + n_chem:][(pi == 1) & (qi == 2)][0] == pytest.approx(np.log(2.))


def test_cell_frequencies_find_the_rhythm_of_active_cells_and_skip_flat_ones():
    t = np.arange(6000)/100.
    v = np.stack([-40 + 30*np.sin(2*np.pi*3.*t), -40 + 2*np.sin(2*np.pi*1.*t), np.full_like(t, -50.), -40 + 20*np.sin(2*np.pi*.15*t)], axis=1)
    act, dom, swing = cl.cell_frequencies(v, 100.)
    assert act.tolist() == [True, False, False, True]
    assert dom[0] == pytest.approx(3., abs=.03) and dom[3] == pytest.approx(.15, abs=.03) and swing[0] == pytest.approx(60., abs=1.)
    assert cl.locked_share(dom, act) == 0. and cl.locked_share(dom, act, center=3.) == pytest.approx(.5)
    assert cl.locked_share(dom, np.zeros(4, bool)) == 0.
