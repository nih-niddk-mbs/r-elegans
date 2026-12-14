"""Build compact, SHA256-provenanced runtime/target assets for the H3.1 CORE 8-hour run and 302-neuron bridge.

Outputs (small derived JSON files committed to Git; raw traces and CeNGEN CSVs stay external):
1. ``r_elegans/assets/cengen_channels_v1.json``: CeNGEN L4 channel-family expression (threshold level 0..4 and
   threshold-1 TPM) mapped onto all 302 canonical neurons.
2. ``experiments/h31_core_targets_v1.json``: verified multi-voltage VD05 and multi-current AVAL I-V curve targets
   (with held-out sweeps) alongside the Liu 2014, Mellem 2008 and Goodman 1998 targets.
"""

from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path

import numpy as np

from r_elegans.assets import load_asset_document
from r_elegans.data.physiology import load_electrophysiology_trace

import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from build_peptide_candidates import class_assignment
from cengen_channels import FAMILIES, FILES as CENGEN_FILES

REPO = Path(__file__).resolve().parents[1]
VD05_SHA = "919954fef9dd18e0ee96b586dd52be11a21906da35c8a4f0086e88cca2760656"
AVAL_SHA = "d5bbef1456255ea35539fda6678e5e45d76cf5f25e04dba80f646fa8be7129d6"


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def build_cengen_asset(root: Path) -> dict:
    cdir = root / "raw/expression/cengen_L4"
    tables = {}
    hashes = {}
    classes = None
    for lvl, fn in CENGEN_FILES.items():
        p = cdir / fn
        hashes[fn] = _sha256(p)
        with p.open(newline="") as fh:
            rd = csv.DictReader(fh)
            if classes is None:
                classes = [c for c in rd.fieldnames if c not in ("", "gene_name", "Wormbase_ID")]
            tables[lvl] = {row["gene_name"]: row for row in rd}

    neuron_ids = list(load_asset_document("runtime_model_v1.json")["neuron_ids"])
    assignment, unmapped, unused, ambiguous = class_assignment(neuron_ids, classes)
    if unmapped:
        raise ValueError(f"Unmapped neurons in CeNGEN assignment: {unmapped}")

    families = list(FAMILIES.keys())
    levels = {fam: [] for fam in families}
    tpms = {fam: [] for fam in families}
    for nid in neuron_ids:
        c_list = assignment[nid]
        for fam, genes in FAMILIES.items():
            best_lvl = 0
            sum_tpm = 0.0
            for g in genes:
                row1 = tables[1].get(g)
                if row1 is None:
                    continue
                # Average across ambiguous classes (only AWCL/AWCR: AWC_ON & AWC_OFF), sum paralogs within family
                sum_tpm += float(np.mean([float(row1[c]) for c in c_list]))
                for lvl in (1, 2, 3, 4):
                    row = tables[lvl].get(g)
                    if row is not None and any(float(row[c]) > 0.0 for c in c_list):
                        best_lvl = max(best_lvl, lvl)
            levels[fam].append(int(best_lvl))
            tpms[fam].append(round(sum_tpm, 2))

    doc = {
        "schema_version": 1,
        "created": "2026-12-13",
        "source": "CeNGEN L4 scRNA-seq thresholded expression tables (Taylor et al. 2021 Cell, cengen.org)",
        "source_sha256": hashes,
        "neuron_count": len(neuron_ids),
        "neurons_unmapped": unmapped,
        "ambiguous_neurons": ambiguous,
        "unused_cengen_classes": unused,
        "family_genes": FAMILIES,
        "neuron_ids": neuron_ids,
        "cengen_class": {n: assignment[n] for n in neuron_ids},
        "level": levels,
        "tpm_threshold1": tpms,
    }
    out = REPO / "r_elegans/assets/cengen_channels_v1.json"
    out.write_text(json.dumps(doc, indent=2) + "\n")
    return doc


def build_core_targets(root: Path) -> dict:
    existing = json.loads((REPO / "experiments/h31_class_targets_v1.json").read_text())

    # 1. VD05 BAAIWorm voltage-clamp trace (-10..+40 mV, holding -60 mV, 1210 ms step, baseline-subtracted pA)
    vd_rel = "raw/physiology/baaiworm2024/VD05_Voltage_Clamp_Trace.txt"
    vd_tr = load_electrophysiology_trace(vd_rel, root=root)
    vd_sha = _sha256(vd_tr.source_path)
    if vd_sha != VD05_SHA:
        raise ValueError(f"VD05 SHA mismatch: {vd_sha}")
    if vd_tr.labels != ("-10mV", "0mV", "10mV", "20mV", "30mV", "40mV"):
        raise ValueError(f"Unexpected VD05 labels: {vd_tr.labels}")
    t = vd_tr.time_s
    y_pA = vd_tr.responses * 1e12
    m_early = (t >= 0.005) & (t <= 0.050)
    m_late = (t >= 1.100) & (t <= 1.200)
    vd_voltages = [-10.0, 0.0, 10.0, 20.0, 30.0, 40.0]
    vd_sweeps = []
    for i, v in enumerate(vd_voltages):
        early_peak = float(np.max(y_pA[m_early, i]))
        late_mean = float(np.mean(y_pA[m_late, i]))
        vd_sweeps.append(
            {
                "v_step_mV": v,
                "split": "heldout" if v in (0.0, 30.0) else "train",
                "early_peak_pA": round(early_peak, 3),
                "early_sd_pA": round(max(15.0, 0.15 * abs(early_peak)), 3),
                "late_mean_pA": round(late_mean, 3),
                "late_sd_pA": round(max(15.0, 0.15 * abs(late_mean)), 3),
            }
        )

    # 2. AVAL BAAIWorm current-clamp trace (-20..+20 pA, 5 s step from -30 mV rest)
    ava_rel = "raw/physiology/baaiworm2024/AVAL_Current_Clamp_Trace.txt"
    ava_tr = load_electrophysiology_trace(ava_rel, root=root)
    ava_sha = _sha256(ava_tr.source_path)
    if ava_sha != AVAL_SHA:
        raise ValueError(f"AVAL SHA mismatch: {ava_sha}")
    expected_ava = ("-20pa", "-15pa", "-10pa", "-5pa", "0pa", "5pa", "10pa", "15pa", "20pa")
    if ava_tr.labels != expected_ava:
        raise ValueError(f"Unexpected AVAL labels: {ava_tr.labels}")
    ta = ava_tr.time_s
    ya_mV = ava_tr.responses * 1e3
    ma_early = (ta >= 0.200) & (ta <= 0.500)
    ma_late = (ta >= 4.000) & (ta <= 4.900)
    ava_currents = [-20.0, -15.0, -10.0, -5.0, 0.0, 5.0, 10.0, 15.0, 20.0]
    ava_sweeps = []
    for i, cur in enumerate(ava_currents):
        ava_sweeps.append(
            {
                "current_pA": cur,
                "split": "heldout" if cur in (-15.0, 10.0) else "train",
                "early_mean_mV": round(float(np.mean(ya_mV[ma_early, i])), 3),
                "late_mean_mV": round(float(np.mean(ya_mV[ma_late, i])), 3),
                "sd_mV": 5.0,
            }
        )

    doc = {
        "schema_version": 1,
        "created": "2026-12-13",
        "purpose": "H3.1 CORE shared-kinetics targets: Liu 2014 VA5/VB6/VD5 (with VD5 slo2;shk1 +70 mV soft ceiling), audited BAAIWorm VD05 voltage-clamp and AVAL current-clamp I-V curves (with held-out sweeps), Mellem 2008 RMD bistability, and Goodman 1998 ASER Rin.",
        "motor": existing["motor"],
        "vd5_slo2_shk1_i70_ceiling": {
            "upper_pApF": 25.0,
            "sd_pApF": 15.0,
            "note": "Liu 2014 reports delayed outward current in VD5 slo-2;shk-1 double mutants is essentially absent (no exact numeric table entry); one-sided quadratic penalty only when I70_slo2_shk1 > 25 pA/pF.",
        },
        "vd05_baaiworm_vc": {
            "source": "BAAIWorm commit b99ca5ab9c00aef739fceb1cf007bc50b06f2ccc (raw/physiology/baaiworm2024/VD05_Voltage_Clamp_Trace.txt, audited in E025)",
            "sha256": vd_sha,
            "v_hold_mV": -60.0,
            "hold_ms": 300.0,
            "step_ms": 1200.0,
            "ca_out_mM": 5.0,
            "baseline_subtracted": True,
            "early_window_ms": [5.0, 50.0],
            "late_window_ms": [1100.0, 1200.0],
            "sweeps": vd_sweeps,
            "assumptions": "Holding -60 mV and baseline subtraction follow E025; sd = max(15 pA, 15% of magnitude) reflects single-recording uncertainty and cell-to-cell scale variability.",
        },
        "aval_baaiworm_cc": {
            "source": "BAAIWorm commit b99ca5ab9c00aef739fceb1cf007bc50b06f2ccc (raw/physiology/baaiworm2024/AVAL_Current_Clamp_Trace.txt)",
            "sha256": ava_sha,
            "rest_init_mV": -30.0,
            "step_ms": 5000.0,
            "ca_out_mM": 2.0,
            "early_window_ms": [200.0, 500.0],
            "late_window_ms": [4000.0, 4900.0],
            "capacitance_center_pF": 1.6,
            "sweeps": ava_sweeps,
            "assumptions": "Step onset at t=0 s, duration 5 s, 0 pA rest near -30 mV (matches Mellem 2008 -30..-20 mV); assumed cell-level sd = 5.0 mV.",
        },
        "RMD": {
            "source": "Mellem 2008 Nat Neurosci (bistable switching, rest ~-73 mV, up-state ~-10 mV)",
            "ca_out_mM": 2.0,
            "rest_mV": [-73.0, 3.0],
            "up_mV": [-10.0, 10.0],
            "down_mV": [-73.0, 5.0],
            "pulse_pA": 10.0,
            "pulse_ms": 200.0,
            "settle_ms": 1000.0,
        },
        "ASER": {
            "source": "Goodman 1998 Neuron (Rin ~5 GOhm, Cm ~0.6 pF)",
            "ca_out_mM": 2.0,
            "input_resistance_GOhm": 5.0,
            "input_resistance_ln_sd": 0.3,
            "capacitance_center_pF": 0.6,
        },
    }
    out = REPO / "experiments/h31_core_targets_v1.json"
    out.write_text(json.dumps(doc, indent=2) + "\n")
    return doc


def main():
    root = Path.home() / "OneDrive/r-elegans"
    cg = build_cengen_asset(root)
    tg = build_core_targets(root)
    print(f"cengen_channels_v1.json: {cg['neuron_count']} neurons, {len(cg['level'])} families, unmapped={cg['neurons_unmapped']}")
    print(f"h31_core_targets_v1.json: VD05 sweeps={len(tg['vd05_baaiworm_vc']['sweeps'])}, AVAL sweeps={len(tg['aval_baaiworm_cc']['sweeps'])}")


if __name__ == "__main__":
    main()
