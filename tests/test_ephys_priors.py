import math

import numpy as np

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
        c, ev = center_from_preset(name)
        assert len(build_priors(c, ev)) == len(SCALARS) + len(CHANNEL_NAMES) + 3 * 13


def test_kinetics_arrays_match_the_model_family_order():
    from r_elegans.brain.ephys_priors import kinetics_arrays
    from r_elegans.brain.single_compartment import KINETIC_FAMILIES

    pr = build_priors(_center(), {})
    s = sample_prior(pr, np.random.default_rng(3))
    shift, slope, tau = kinetics_arrays(s, KINETIC_FAMILIES)
    assert shift.shape == slope.shape == tau.shape == (len(KINETIC_FAMILIES),)
    assert shift[KINETIC_FAMILIES.index("SHL1")] == s["shift_SHL1_mV"]
    assert {p.name for p in pr if p.name.startswith("shift_")} == {f"shift_{f}_mV" for f in KINETIC_FAMILIES}
