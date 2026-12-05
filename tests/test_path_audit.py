import numpy as np
import pytest

from scripts import path_audit as pa


def test_widest_paths_pick_the_largest_bottleneck_and_respect_polarity():
    # cells 0..4; weights[post, pre]
    w = np.zeros((5, 5))
    w[1, 0] = 5.; w[2, 1] = 1.        # 0 -> 1 -> 2, bottleneck 1
    w[3, 0] = 2.; w[2, 3] = 2.        # 0 -> 3 -> 2, bottleneck 2
    w[4, 2] = 3.                      # 2 -> 4
    exc = np.ones((5, 5), bool)
    out = pa.widest_paths(w, exc, [0])
    assert out[2]['path'] == [0, 3, 2] and out[2]['width'] == 2. and out[2]['hops'] == 2
    assert out[4]['path'] == [0, 3, 2, 4] and out[4]['width'] == 2. and out[0] is None
    exc[2, 3] = False                  # 3 -> 2 becomes inhibitory: the narrow route is the only one
    out = pa.widest_paths(w, exc, [0])
    assert out[2]['path'] == [0, 1, 2] and out[2]['width'] == 1.


def test_unreachable_cells_and_hop_limit():
    w = np.zeros((4, 4))
    w[1, 0] = 1.; w[2, 1] = 1.; w[3, 2] = 1.
    out = pa.widest_paths(w, np.ones((4, 4), bool), [0], max_hops=2)
    assert out[2]['hops'] == 2 and out[3] is None


def test_excluded_cells_cannot_be_used():
    w = np.zeros((4, 4))
    w[1, 0] = 5.; w[3, 1] = 5.        # 0 -> 1 -> 3
    w[2, 0] = 1.; w[3, 2] = 1.        # 0 -> 2 -> 3
    exc = np.ones((4, 4), bool)
    assert pa.widest_paths(w, exc, [0])[3]['path'] == [0, 1, 3]
    assert pa.widest_paths(w, exc, [0], excluded=[1])[3]['path'] == [0, 2, 3]


def test_describe_lists_names_and_edge_weights_in_path_order():
    w = np.zeros((3, 3))
    w[1, 0] = .5; w[2, 1] = .25
    d = pa.describe([0, 1, 2], w, ['A', 'B', 'C'])
    assert d['names'] == ['A', 'B', 'C'] and d['edge_weights_nS'] == [.5, .25]
