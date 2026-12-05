import numpy as np

from scripts import peptide_routes as pr


def test_route_table_lists_senders_of_pairs_received_by_the_target_with_both_cue_changes():
    ids = ['S1', 'S2', 'T', 'U']
    sender = np.array([[1, 0, 0, 0], [1, 1, 0, 0], [0, 0, 0, 1]])
    receiver = np.array([[0, 0, 1, 0], [0, 0, 1, 0], [1, 0, 0, 0]])
    ec50 = np.array([50., 5., 1.])
    d_start = dict(S1=.5, S2=.0, T=.3, U=.9)
    d_stop = dict(S1=.0, S2=.01, T=.0, U=.0)
    rows = pr.route_table(sender, receiver, ec50, ids, d_start, d_stop, 'T')
    assert [r['cell'] for r in rows] == ['S1']        # S2 changes by less than min_drive, U is not a sender to T
    assert rows[0]['pairs'] == 2 and rows[0]['best_ec50_nM'] == 5. and rows[0]['d_start'] == .5 and rows[0]['d_stop'] == 0.
    rows = pr.route_table(sender, receiver, ec50, ids, d_start, d_stop, 'S1')
    assert [r['cell'] for r in rows] == ['U']
