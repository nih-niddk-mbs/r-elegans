import numpy as np
import pytest

from scripts import evoked_drive as ed
from scripts import settle_scan as sc
from scripts import stop_fit as sf
from test_stop_search import metrics, routes


def toy_masks():
    chan = np.zeros((6, 3), bool)
    chan[0, :2] = True          # ASEL
    chan[1:3, :] = True         # VB01, VB02
    chan[3, 1:] = True          # DB01
    return dict(ids=['ASEL', 'VB01', 'VB02', 'DB01', 'AVA', 'X'], channels=chan, chemical=np.zeros((6, 6), bool), gap=np.zeros((6, 6), bool))


def test_groups_cover_each_class_channel_pair_in_both_directions():
    masks = toy_masks()
    groups = sc.scan_groups(masks, classes=('ASE', 'VB', 'DB', 'DD'))
    labels = [g['label'] for g in groups]
    assert len(labels) == len(set(labels)) == 2*(2 + 3 + 2)       # ASE: 2 channels, VB: 3, DB: 2, DD: none
    vb0 = [g for g in groups if g['cls'] == 'VB' and g['sign'] == 1][0]
    assert vb0['members'] == 2 and all(abs(v - .15) < 1e-9 for _, v in vb0['offsets'])
    ci = np.nonzero(masks['channels'])
    expected = [k for k, (n, c) in enumerate(zip(*ci)) if n in (1, 2) and c == 0]
    assert [i for i, _ in vb0['offsets']] == expected
    assert not any(g['cls'] == 'DD' for g in groups)


def test_rows_start_with_the_base_and_are_unique():
    rows = sc.scan_rows(routes(), toy_masks())
    assert rows[0]['label'] == 'base' and rows[0]['sparse_offsets'] == [] and len({r['id'] for r in rows}) == len(rows)
    assert all(r['kind'] == 'settle-scan' and r['protocol'] == 'nominal' for r in rows)
    assert ed.changed_fields(rows[1], dict(rows[1], duration=90.)) == []


def test_audit_ranks_reductions_and_separates_lost_gait(tmp_path):
    root = tmp_path/'run'
    (root/'results').mkdir(parents=True)
    (root/'tasks').mkdir()
    rows = sc.scan_rows(routes(), toy_masks())
    for i, row in enumerate(rows):
        ed.sb.write_json(root/'tasks'/(row['id']+'.json'), row)
        rest = 2.76e-4 if row['label'] == 'base' else (1.5e-4 if i == 1 else 4.1e-2 if i == 2 else 3.0e-4)
        m = dict(metrics(rest), transition_latencies=[dict(settled_stop_latency_s=10.)])
        ed.sb.write_json(root/'results'/(row['id']+'.json'), dict(row, status='ok', duration=90., metrics=m))
    result = sc.audit(root, check=False)
    assert result['integrity_passed'] and result['base']['rest_range_rad'] == pytest.approx(2.76e-4)
    assert result['best'][0]['label'] == rows[1]['label'] and result['best'][0]['ratio'] == pytest.approx(1.5e-4/2.76e-4)
    assert result['lost_gait_or_stop'] == 1 and result['usable'] == len(rows) - 2
    assert 'Largest reductions' in sc.markdown(result)
