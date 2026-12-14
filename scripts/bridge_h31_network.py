"""Read-only H3.1 -> 302-neuron CeNGEN-mapped network bridge and circuit diagnostic audit.

Given one or more fitted CORE JSON files (from scripts/fit_core_h31.py), builds the 302-neuron
SLO2_FREE + GHK + shared-kinetics + Fenyves-polarity network with ZERO artificial bias_pA and runs:
1. 10 s resting-state stability and voltage distribution across all 302 neurons (and key classes).
2. Timestep-refinement convergence check (dt = 0.002 s, substeps = 20 vs 40 over 1 s).
3. Sensory -> interneuron propagation assay: 5 pA and 15 pA (2 s step) into ASEL/ASER and AWCL/AWCR.
4. Command -> ventral-cord assay: 5 pA and 15 pA (2 s step) into AVBL/AVBR and AVAL/AVAR.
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
from r_elegans.brain.conductance_network_h31 import (
    H31NetworkConfig,
    advance_h31_network,
    build_h31_network_from_core_sample,
    initial_h31_network_state,
)
from r_elegans.model import load_builtin_model


def _group_indices(neuron_ids: tuple[str, ...]) -> dict[str, list[int]]:
    idx = {n: i for i, n in enumerate(neuron_ids)}
    return {
        "VA": [i for i, n in enumerate(neuron_ids) if n.startswith("VA")],
        "VB": [i for i, n in enumerate(neuron_ids) if n.startswith("VB")],
        "VD": [i for i, n in enumerate(neuron_ids) if n.startswith("VD")],
        "DA": [i for i, n in enumerate(neuron_ids) if n.startswith("DA")],
        "DB": [i for i, n in enumerate(neuron_ids) if n.startswith("DB")],
        "DD": [i for i, n in enumerate(neuron_ids) if n.startswith("DD")],
        "AVA": [idx["AVAL"], idx["AVAR"]],
        "AVB": [idx["AVBL"], idx["AVBR"]],
        "AIY": [idx["AIYL"], idx["AIYR"]],
        "AIZ": [idx["AIZL"], idx["AIZR"]],
        "RIA": [idx["RIAL"], idx["RIAR"]],
        "RIM": [idx["RIML"], idx["RIMR"]],
        "RMD": [i for i, n in enumerate(neuron_ids) if n.startswith("RMD")],
        "ASE": [idx["ASEL"], idx["ASER"]],
        "AWC": [idx["AWCL"], idx["AWCR"]],
    }


def run_bridge_audit(fit_path: str, index: int = 0) -> dict:
    d = json.load(open(fit_path))
    if d["cls"] != "CORE":
        raise ValueError(f"Bridge audit requires a CORE fit JSON, got {d['cls']}")
    sample = sample_from_fit(d, index)
    cfg = H31NetworkConfig()
    net, meta = build_h31_network_from_core_sample(sample, cfg)
    neuron_ids = tuple(load_builtin_model().neuron_ids)
    groups = _group_indices(neuron_ids)

    from functools import partial

    @partial(jax.jit, static_argnums=(2, 3))
    def _rollout(st0, i_ext, n_steps, substeps):
        def _body(st, _):
            st1 = advance_h31_network(st, net, 0.002, substeps, cfg, injected_current_pA=i_ext)
            return st1, st1.voltage_mV

        return jax.lax.scan(_body, st0, None, length=n_steps)

    # 1. Settle 10 s at 0 pA (5000 steps of 2 ms, substeps=20 -> h=0.1 ms midpoint; check late 2 s swing)
    st0 = initial_h31_network_state(net, cfg)
    zeros = jnp.zeros((len(neuron_ids),), dtype=jnp.float64)
    st_rest, vs_rest = _rollout(st0, zeros, 5000, 20)
    vs_np = np.asarray(vs_rest)
    v_end = vs_np[-1]
    late_swing = vs_np[-1000:].max(axis=0) - vs_np[-1000:].min(axis=0)
    finite_ok = bool(np.isfinite(vs_np).all())

    # 2. Timestep refinement check over 0.5 s (250 steps of 2 ms: substeps 20 vs 40) from st_rest
    _, v_c = _rollout(st_rest, zeros, 250, 20)
    _, v_f = _rollout(st_rest, zeros, 250, 40)
    dt_max_diff_mV = float(np.max(np.abs(np.asarray(v_c) - np.asarray(v_f))))

    # 3 & 4. Sensory and command propagation assays (2 s step = 1000 steps of 2 ms from st_rest)
    probes = [
        ("ASE_5pA", groups["ASE"], 5.0),
        ("ASE_15pA", groups["ASE"], 15.0),
        ("AWC_5pA", groups["AWC"], 5.0),
        ("AWC_15pA", groups["AWC"], 15.0),
        ("AVB_5pA", groups["AVB"], 5.0),
        ("AVB_15pA", groups["AVB"], 15.0),
        ("AVA_5pA", groups["AVA"], 5.0),
        ("AVA_15pA", groups["AVA"], 15.0),
    ]
    probe_results = {}
    for pname, targets_idx, amp in probes:
        i_vec = np.zeros((len(neuron_ids),), dtype=np.float64)
        for ti in targets_idx:
            i_vec[ti] = amp
        _, v_tr = _rollout(st_rest, jnp.asarray(i_vec), 1000, 20)
        dv = np.asarray(v_tr) - v_end[None, :]
        # Report max absolute ΔV and mean end ΔV per group
        g_out = {}
        for gname, gidx in groups.items():
            sub = dv[:, gidx]
            g_out[gname] = {
                "max_abs_dV_mV": round(float(np.max(np.abs(sub))), 3),
                "end_mean_dV_mV": round(float(np.mean(sub[-100:])), 3),
            }
        probe_results[pname] = g_out

    v_med = float(np.median(v_end))
    gate_checks = {
        "all_finite": finite_ok,
        "dt_converged_lt0p05mV": dt_max_diff_mV < 0.05,
        "coupled_v_median_lt_m42mV": v_med < -42.0,
        "AVB_15pA_unshunted_ge5mV": probe_results["AVB_15pA"]["AVB"]["max_abs_dV_mV"] >= 5.0,
        "ASE_15pA_AIY_inhib_le_m1mV": probe_results["ASE_15pA"]["AIY"]["end_mean_dV_mV"] <= -1.0,
        "AVB_15pA_cord_ge1mV": max(
            probe_results["AVB_15pA"]["VB"]["max_abs_dV_mV"],
            probe_results["AVB_15pA"]["DB"]["max_abs_dV_mV"],
        ) >= 1.0,
    }
    gate_ok = all(gate_checks.values())

    return {
        "file": fit_path,
        "index": index,
        "meta": meta,
        "bridge_gate": {"passed": gate_ok, "checks": gate_checks},
        "rest_audit": {
            "all_finite": finite_ok,
            "v_min_mV": round(float(v_end.min()), 2),
            "v_median_mV": round(v_med, 2),
            "v_max_mV": round(float(v_end.max()), 2),
            "late_2s_max_swing_mV": round(float(late_swing.max()), 3),
            "late_2s_oscillating_gt2mV_count": int(np.sum(late_swing > 2.0)),
            "group_mean_v_mV": {g: round(float(np.mean(v_end[ix])), 2) for g, ix in groups.items()},
        },
        "timestep_check": {
            "horizon_s": 0.5,
            "h_coarse_ms": 0.1,
            "h_fine_ms": 0.05,
            "max_abs_diff_mV": round(dt_max_diff_mV, 6),
        },
        "probes": probe_results,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("files", nargs="+")
    ap.add_argument("--index", type=int, default=0)
    ap.add_argument("--assert-gate", action="store_true", help="Exit nonzero if any checkpoint fails bridge_gate.")
    a = ap.parse_args()
    out = [run_bridge_audit(p, a.index) for p in a.files]
    print(json.dumps(out, indent=2))
    if a.assert_gate and not all(item["bridge_gate"]["passed"] for item in out):
        sys.exit(2)


if __name__ == "__main__":
    main()
