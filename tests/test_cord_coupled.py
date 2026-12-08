import numpy as np
import pytest

from scripts import cord_coupled as cc


def table(run, steps, z):
    return dict(run=run, validated_steps=[True]*steps + [False]*(8 - steps), z=z)


def test_select_best_prefers_longer_runs_then_more_steps_then_smaller_changes():
    a = {'DA01': table(2, 2, [3.]*16), 'DA02': table(6, 6, [3.]*16), 'DA03': table(4, 5, [1.]*16)}
    b = {'DA01': table(4, 4, [2.]*16), 'DA02': table(6, 6, [1.]*16), 'DA03': table(4, 5, [2.]*16)}
    best = cc.select_best([a, b])
    assert best['DA01'][1] == 4 and np.allclose(best['DA01'][0], 2.)
    assert np.allclose(best['DA02'][0], 1.)           # same run and steps: the smaller mean |z|
    assert np.allclose(best['DA03'][0], 1.) and best['DA03'][2] == 5


def test_titrated_layout_adds_the_scaled_titration_to_the_density_part_only():
    ids = ['RMDR', 'AVBL', 'DA01', 'DB01', 'AWAL']
    channels = np.zeros((5, 17), bool)
    channels[:, :16] = True
    chem = np.zeros((5, 5), bool)
    chem[3, 1] = True
    gap = np.zeros((5, 5), bool)
    masks = dict(ids=ids, channels=channels, chemical=chem, gap=gap)
    lay = cc.TitratedLayout(masks, {'DA01': (np.full(16, 2.), 6, 6)})
    from scripts import cord_evolve as ce
    v = lay.vector(ce.neutral())
    rows = np.nonzero(channels)[0]
    assert np.allclose(v[:80][rows == 2], 2.) and np.allclose(v[:80][rows != 2], 0.) and np.allclose(v[80:], 0.)
    off = lay.vector(dict(ce.neutral(), titrate=0.))
    assert np.allclose(off, 0.)
    scaled = lay.vector(dict(ce.neutral(), blk_BI=4.))
    assert scaled[80] == pytest.approx(np.log(4.)) and np.allclose(scaled[:80][rows == 2], 2.)
