import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "scripts"))
import awa_protocol as ap


def test_count_spikes_needs_repolarization_between_spikes():
    vs = [-60, -10, -12, -30, -45, -20, -50, -5, -60]
    assert ap._count_spikes(vs) == 3
    assert ap._count_spikes([-60, -10, -12, -20, -15, -30]) == 1
    assert ap._count_spikes([-60.0] * 10) == 0
