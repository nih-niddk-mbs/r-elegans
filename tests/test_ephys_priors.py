import json
import math
from pathlib import Path

import numpy as np
import pytest

from r_elegans.brain.ephys_priors import (
    CHANNEL_NAMES,
    SCALARS,
    Prior,
    build_priors,
    center_from_preset,
    log_prior,
    sample_prior,
)


def _center():
    c = {k: 1.0 for k in SCALARS}
    c.update(potassium_reversal_mV=-80.0, calcium_reversal_mV=60.0, sodium_reversal_mV=30.0, leak_reversal_mV=-90.0)
    c["conductances_nS"] = {n: (0.0 if n == "KVS1" else 1.0) for n in CHANNEL_NAMES}
    return c


def test_widths_follow_the_ranking():
    pri = {p.name: p for p in build_priors(_center(), {"SHL1": "whole_cell_fit"})}
    assert pri["potassium_reversal_mV"].sd < pri["sodium_reversal_mV"].sd < pri["calcium_reversal_mV"].sd
    assert pri["slope_scale_SHL1"].sd < pri["tau_scale_SHL1"].sd
    assert pri["g_SHL1"].sd < pri["g_SHK1"].sd  # whole-cell-fit evidence is tighter than other evidence
    assert pri["g_KVS1"].kind == "fixed" and pri["g_KVS1"].center == 0.0
    assert pri["calcium_reversal_mV"].center == 40.0
    assert pri["shift_SHL1_mV"].wired and pri["g_SHL1"].wired


def test_log_prob_and_truncation():
    p = Prior("x", "lognormal", 2.0, 0.5, 4)
    assert p.log_prob(2.0) > p.log_prob(4.0) > p.log_prob(10.0)
    assert p.log_prob(2.0 * math.exp(1.6)) == -math.inf  # outside 3 sd
    n = Prior("y", "normal", 0.0, 2.0, 3)
    assert n.log_prob(0.0) > n.log_prob(5.0) and n.log_prob(7.0) == -math.inf


def test_samples_lie_inside_bounds_and_have_finite_prior():
    pr = build_priors(_center(), {})
    rng = np.random.default_rng(0)
    for _ in range(50):
        s = sample_prior(pr, rng)
        assert math.isfinite(log_prior(pr, s))


def test_bundled_presets_build():
    for name in ("AWCON", "RMD"):
        try:
            c, ev = center_from_preset(name)
        except FileNotFoundError:
            pytest.skip("bundled presets live in the external data root")
        assert len(build_priors(c, ev)) == len(SCALARS) + len(CHANNEL_NAMES) + 3 * 13


def _rules():
    return json.loads((Path(__file__).resolve().parents[1] / "experiments" / "ephys_priors_v1.json").read_text())


def test_float_absent_gives_halfnormal_that_reaches_zero():
    p = {q.name: q for q in build_priors(_center(), {}, float_absent=True)}["g_KVS1"]
    assert p.kind == "halfnormal" and p.center == 0.0 and p.sd == 0.8
    assert p.value_from_z(0.0) == 0.0 and p.value_from_z(-2.0) == pytest.approx(1.6)
    assert math.isfinite(p.log_prob(0.0)) and p.log_prob(3 * 0.8 + 0.01) == -math.inf
    assert 0.0 <= sample_prior([p], np.random.default_rng(0))["g_KVS1"] <= 2.4


def test_absent_channels_stay_fixed_by_default_and_scales_cover_the_float_set():
    assert {q.name: q for q in build_priors(_center(), {})}["g_KVS1"].kind == "fixed"
    scales = _rules()["conductance_rules"]["absent_channel_float"]["scale_nS"]
    assert all(v > 0 for v in scales.values()) and set(scales) <= set(CHANNEL_NAMES)
