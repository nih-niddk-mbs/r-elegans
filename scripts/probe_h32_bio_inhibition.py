"""Read-only probe of documented inhibitory polarities on the 24 s H1.2 switching sequence (no training).

Tests whether resolving specific undetermined (sign=0) or co-transmitter (+1) edges on the
command/interneuron loop to inhibitory Cl- reversal (-85 mV) breaks the post-salt UP-state
on UNI_h2_esc and UNI_seq_h1:
  1. AVB <-> AVA mutual inhibition (currently sign=0, -40 mV; ACh -> acc-1/acc-4 Cl-)
  2. RIB -> AVA / RIM (currently sign=0, -40 mV; RIB is GABAergic, RIB->AIB/AVE already -1)
  3. RIM -> AVB (currently sign=+1, 0 mV; tyramine -> LGC-55 Cl-, Pirri 2009 / Sordillo 2021)
  4. RIM -> AVA (currently sign=+1, 0 mV; eat-4 glutamate -> AVR-14 GluCl, Li 2020 / Sordillo 2021)
"""

from __future__ import annotations

import argparse
import json
import os
import sys

import jax
import jax.numpy as jnp
import numpy as np

jax.config.update("jax_enable_x64", True)

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ablate_core_h31 import sample_from_fit
from r_elegans.body.embodied_sensory import ChemicalBathSchedule
from r_elegans.body.h31_worm import build_worm_static_assets, circuit_priors_bidir
from r_elegans.brain.conductance_network_h31 import H31NetworkConfig, build_h31_network_from_core_sample
from r_elegans.brain.edge_polarity import INHIBITORY_MV
from r_elegans.brain.molecular_modulators import load_molecular_modulator_assets
from r_elegans.model import load_builtin_model
from train_h31_realistic_agar import window_bio_agar_metrics
from train_h32_unified_93d import rollout_h32_unified


def _seq_world() -> ChemicalBathSchedule:
    return ChemicalBathSchedule(
        times_s=jnp.asarray([0.0, 2.0, 6.0, 9.0, 14.0, 17.0], dtype=jnp.float64),
        concentration_um=jnp.asarray([
            [0.0, 0.0, 50000.0],
            [5.0, 0.0, 50000.0],
            [0.0, 0.0, 50000.0],
            [0.0, 0.0, 250000.0],
            [0.0, 0.0, 50000.0],
            [5.0, 0.0, 50000.0],
        ], dtype=jnp.float64),
    )


def _edge_mask(ids: list[str], pres: tuple[str, ...], posts: tuple[str, ...], chem_g: np.ndarray) -> np.ndarray:
    m = np.zeros_like(chem_g, dtype=bool)
    for pre in pres:
        j = ids.index(pre)
        for post in posts:
            i = ids.index(post)
            if chem_g[i, j] > 0:
                m[i, j] = True
    return m


def _probe_one(ckpt_path: str) -> dict:
    d = json.load(open(ckpt_path))
    z0 = np.asarray(d["z"], dtype=np.float64)
    dt_s = float(d["dt_s"])
    sub = int(d["brain_substeps"])
    stride = int(d["stride"])
    sdt = dt_s * stride
    n_24 = int(round(24.0 / dt_s))

    d_core = json.load(open(d["core_fit"]))
    base_net, _ = build_h31_network_from_core_sample(sample_from_fit(d_core, 0), H31NetworkConfig())
    ast = build_worm_static_assets(base_net, medium="agar", proprio_mode="boyle2012")
    mod_ast = load_molecular_modulator_assets()
    w_seq = _seq_world()
    priors = circuit_priors_bidir()
    idx = {p.name: i for i, p in enumerate(priors)}
    i_s2i = idx["chem_sens_to_inter"]

    ids = list(load_builtin_model().neuron_ids)
    base_g = np.asarray(base_net.chemical_g_nS, dtype=np.float64)
    base_rev = np.asarray(base_net.synapse_reversal_mV, dtype=np.float64)

    m_avb_ava = _edge_mask(ids, ("AVBL", "AVBR"), ("AVAL", "AVAR"), base_g) | _edge_mask(
        ids, ("AVAL", "AVAR"), ("AVBL", "AVBR"), base_g
    )
    m_rib_inh = _edge_mask(ids, ("RIBL", "RIBR"), ("AVAL", "AVAR", "RIML", "RIMR"), base_g)
    m_rim_avb = _edge_mask(ids, ("RIML", "RIMR"), ("AVBL", "AVBR"), base_g)
    m_rim_ava = _edge_mask(ids, ("RIML", "RIMR"), ("AVAL", "AVAR"), base_g)
    m_all4 = m_avb_ava | m_rib_inh | m_rim_avb | m_rim_ava

    run_jit = jax.jit(
        lambda zz, cg, rev: rollout_h32_unified(
            zz,
            ast._replace(base_net=ast.base_net._replace(chemical_g_nS=cg, synapse_reversal_mV=rev)),
            mod_ast,
            w_seq,
            dt_s=dt_s,
            n_steps=n_24,
            brain_substeps=sub,
            stride=stride,
        )
    )

    def _win(r, t0: float, t1: float) -> dict:
        i0 = int(round(t0 / sdt))
        i1 = min(int(round(t1 / sdt)), int(r["angles"].shape[0]))
        m = window_bio_agar_metrics(r["angles"], r["pos"], r["head"], r["cord_v"], r["head_v"], r["dv_cmd"], i0, i1, sdt)
        return {
            "fwd": round(float(m["fwd_bl_s"]), 4),
            "rng": round(float(jnp.max(jnp.abs(r["angles"][i0:i1]))), 4),
            "rim_mV": round(float(jnp.mean(r["rim_v"][i0:i1])), 2),
            "ta": round(float(jnp.mean(r["ta_level"][i0:i1])), 4),
        }

    cases: list[tuple[str, np.ndarray | None, float, float | None]] = [
        ("intact", None, 1.0, None),
        ("avb_ava_mutual_inh", m_avb_ava, 1.0, None),
        ("rib_gaba_inh", m_rib_inh, 1.0, None),
        ("rim_avb_inh", m_rim_avb, 1.0, None),
        ("rim_ava_avr14_inh", m_rim_ava, 1.0, None),
        ("all4_inh_1x", m_all4, 1.0, None),
        ("all4_inh_3x", m_all4, 3.0, None),
        ("all4_inh_10x", m_all4, 10.0, None),
        ("all4_inh_1x_s2i_2p5", m_all4, 1.0, 2.5),
        ("all4_inh_3x_s2i_2p5", m_all4, 3.0, 2.5),
        ("all4_inh_3x_s2i_2p0", m_all4, 3.0, 2.0),
    ]

    rows = []
    for label, mask, g_mult, z_s2i in cases:
        z = z0.copy()
        if z_s2i is not None:
            z[i_s2i] = z_s2i
        cg = base_g.copy()
        rev = base_rev.copy()
        if mask is not None:
            rev[mask] = INHIBITORY_MV
            cg[mask] = base_g[mask] * g_mult
        r = run_jit(jnp.asarray(z, dtype=jnp.float64), jnp.asarray(cg, dtype=jnp.float64), jnp.asarray(rev, dtype=jnp.float64))
        f1 = _win(r, 3.0, 6.0)
        s1 = _win(r, 7.0, 9.0)
        es = _win(r, 10.0, 14.0)
        s2 = _win(r, 15.0, 17.0)
        f2 = _win(r, 19.0, 24.0)
        switch_ok = bool(
            f1["fwd"] > 0.05 and s1["rng"] < 0.15 and es["fwd"] < -0.05 and s2["rng"] < 0.15 and f2["fwd"] > 0.05
        )
        rows.append({
            "case": label,
            "n_edges_modified": 0 if mask is None else int(mask.sum()),
            "switch_ok": switch_ok,
            "forage1": f1,
            "stop1": s1,
            "escape": es,
            "stop2": s2,
            "forage2": f2,
        })

    return {
        "file": ckpt_path,
        "n_switch_ok": sum(1 for r in rows if r["switch_ok"]),
        "rows": rows,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("ckpts", nargs="+")
    a = ap.parse_args()
    print(json.dumps([_probe_one(p) for p in a.ckpts], indent=2))


if __name__ == "__main__":
    main()
