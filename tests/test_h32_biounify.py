"""Fast smoke tests for the H3.2 single-vector biological trainer (no engineered state machines)."""

import os
import sys

import jax
import jax.numpy as jnp
import numpy as np

jax.config.update("jax_enable_x64", True)

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts"))
import fit_core_h31 as fc
from r_elegans.body.h31_worm import build_worm_static_assets
from r_elegans.brain.conductance_network_h31 import H31NetworkConfig, build_h31_network_from_core_sample
from r_elegans.brain.molecular_modulators import load_molecular_modulator_assets
from train_h32_biounify import make_train_worlds, score_biounify_jax


def test_h32_biounify_smoke_on_and_off():
    c_pri, _ = fc.build("CORE")
    base_net, _ = build_h31_network_from_core_sample({p.name: p.center for p in c_pri}, H31NetworkConfig())
    ast = build_worm_static_assets(base_net, medium="agar", proprio_mode="boyle2012")
    mod_ast = load_molecular_modulator_assets()
    worlds = make_train_worlds()

    l_on, m_on = jax.jit(
        lambda z: score_biounify_jax(
            z, ast, mod_ast, worlds, enable_tyramine=True, dt_s=0.04, n_steps=100, brain_substeps=5, stride=5
        )
    )(jnp.zeros((70,), dtype=jnp.float64))
    l_off, m_off = jax.jit(
        lambda z: score_biounify_jax(
            z, ast, mod_ast, worlds, enable_tyramine=False, dt_s=0.04, n_steps=100, brain_substeps=5, stride=5
        )
    )(jnp.zeros((67,), dtype=jnp.float64))

    assert np.isfinite(float(l_on)) and np.isfinite(float(l_off))
    for k in ("fwd_f", "fwd_e", "wq_f", "wq_e", "stop_rng", "blk_rng", "ta_f", "ta_e", "rim_v_f", "rim_v_e"):
        assert k in m_on and k in m_off
    assert float(m_off["ta_e"]) >= 0.0


def test_h32_screen_arms_smoke():
    c_pri, _ = fc.build("CORE")
    base_net, _ = build_h31_network_from_core_sample({p.name: p.center for p in c_pri}, H31NetworkConfig())
    ast = build_worm_static_assets(base_net, medium="agar", proprio_mode="boyle2012")
    mod_ast = load_molecular_modulator_assets()
    worlds = make_train_worlds()

    # Smoke-test ArmAC (88-D: tyramine + 6 neuropeptides + 4 pathway rel_off) + AVB<->AVA probe + bottleneck loss
    l_ac, _ = jax.jit(
        lambda z: score_biounify_jax(
            z, ast, mod_ast, worlds,
            enable_tyramine=True, enable_peptides=True, enable_pathway_rel=True,
            probe_avb_ava_inh=True, bottleneck_loss=True,
            dt_s=0.04, n_steps=100, brain_substeps=5, stride=5,
        )
    )(jnp.zeros((88,), dtype=jnp.float64))
    assert np.isfinite(float(l_ac))
