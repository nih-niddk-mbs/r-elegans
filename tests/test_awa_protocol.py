import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "scripts"))
import awa_protocol as ap


def _gaussian_spike():
    t = np.arange(0.0, 200.0, 1.0)
    v = -40.0 + 30.0 * np.exp(-(((t - 60.0) / 5.0) ** 2))
    v = v - 6.0 * np.exp(-(((t - 90.0) / 12.0) ** 2))
    return t, v


def test_features_recover_a_known_spike():
    t, v = _gaussian_spike()
    f = ap._features(t, v)
    assert f["threshold"] == pytest.approx(-40.0, abs=1.5)
    assert f["amplitude"] == pytest.approx(30.0, abs=2.0)
    assert f["half_width"] == pytest.approx(2.0 * np.sqrt(np.log(2.0)) * 5.0, abs=1.0)
    assert f["ahp"] == pytest.approx(6.0, abs=1.5)


def test_features_reject_a_flat_trace():
    t = np.arange(0.0, 100.0, 1.0)
    assert ap._features(t, np.full_like(t, -40.0)) is None
