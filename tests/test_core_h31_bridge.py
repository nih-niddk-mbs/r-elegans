import sys
from pathlib import Path

import numpy as np
import pytest

jnp = pytest.importorskip("jax.numpy")

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))


def test_core_fitter_prior_counts_and_zero_fixed():
    import fit_core_h31 as fc

    for cls, expected in (("CORE", 194), ("VD5_IV", 68), ("AVA_IV", 68), ("RMD_GHK", 68)):
        pri, _ = fc.build(cls)
        assert len(pri) == expected
        assert not any(q.kind == "fixed" for q in pri)
        assert not any(q.name.endswith("calcium_reversal_mV") for q in pri)


def test_cengen_channels_asset_covers_all_302_neurons():
    from r_elegans.assets import load_asset_document
    from r_elegans.model import load_builtin_model

    cg = load_asset_document("cengen_channels_v1.json")
    ids = tuple(load_builtin_model().neuron_ids)
    assert tuple(cg["neuron_ids"]) == ids
    assert cg["neurons_unmapped"] == []
    assert len(cg["level"]["SLO2"]) == 302
    assert len(cg["level"]["SHK1"]) == 302


def test_h31_302_network_builds_steps_finitely_and_converges_in_dt():
    import fit_core_h31 as fc
    from r_elegans.brain.conductance_network_h31 import (
        H31NetworkConfig,
        advance_h31_network,
        build_h31_network_from_core_sample,
        initial_h31_network_state,
    )

    pri, _ = fc.build("CORE")
    base = {p.name: p.center for p in pri}
    cfg = H31NetworkConfig()
    net, meta = build_h31_network_from_core_sample(base, cfg)
    assert meta["neuron_count"] == 302
    assert meta["bias_pA"] == 0.0
    assert np.isfinite(np.asarray(net.cells.conductances_nS)).all()
    assert np.array_equal(np.asarray(net.gap_g_nS), np.asarray(net.gap_g_nS).T)

    st0 = initial_h31_network_state(net, cfg)
    st_10 = advance_h31_network(st0, net, 0.002, 10, cfg)
    st_20 = advance_h31_network(st0, net, 0.002, 20, cfg)
    st_40 = advance_h31_network(st0, net, 0.002, 40, cfg)
    v_10, v_20, v_40 = np.asarray(st_10.voltage_mV), np.asarray(st_20.voltage_mV), np.asarray(st_40.voltage_mV)
    assert np.isfinite(v_10).all() and np.isfinite(v_20).all() and np.isfinite(v_40).all()
    err_c = float(np.max(np.abs(v_10 - v_20)))
    err_f = float(np.max(np.abs(v_20 - v_40)))
    assert err_f < 0.35 * err_c  # second-order midpoint contraction (~0.25x)
    assert err_f < 0.05


def test_bridge_rollout_jit_and_probe_response():
    from functools import partial
    import jax
    import fit_core_h31 as fc
    from r_elegans.brain.conductance_network_h31 import (
        H31NetworkConfig,
        advance_h31_network,
        build_h31_network_from_core_sample,
        initial_h31_network_state,
    )

    pri, _ = fc.build("CORE")
    base = {p.name: p.center for p in pri}
    cfg = H31NetworkConfig()
    net, _ = build_h31_network_from_core_sample(base, cfg)
    st0 = initial_h31_network_state(net, cfg)

    @partial(jax.jit, static_argnums=(2, 3))
    def _rollout(st, i_ext, n_steps, substeps):
        def _body(s, _):
            s1 = advance_h31_network(s, net, 0.002, substeps, cfg, injected_current_pA=i_ext)
            return s1, s1.voltage_mV

        return jax.lax.scan(_body, st, None, length=n_steps)

    zeros = jnp.zeros((302,), dtype=jnp.float64)
    st1, vs0 = _rollout(st0, zeros, 5, 10)
    inj = zeros.at[0].set(15.0)
    _, vs1 = _rollout(st0, inj, 5, 10)
    assert np.isfinite(np.asarray(vs1)).all()
    assert float(np.asarray(vs1)[-1, 0] - np.asarray(vs0)[-1, 0]) > 1.0

