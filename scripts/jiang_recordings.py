"""Summaries of the Jiang 2022 AVL/DVB whole-cell recordings (Mendeley 10.17632/33mnszcbh8.1)."""

import json
import os
import sys

import numpy as np

ROOT = os.path.expanduser("~/OneDrive/r-elegans/raw/physiology/ephys_papers_v1/jiang2022_mendeley/data")
FEATURES = ["rest_mV", "peak_mV", "width_ms", "threshold_mV", "ahp_mV"]


def _num(s):
    try:
        return float(s)
    except ValueError:
        return None


def feature_table(path):
    """Return {group: {feature: [values]}} from a Jiang feature table (groups side by side)."""
    lines = open(path, errors="replace").read().splitlines()
    header = lines[0].split("\t")
    starts = [i for i, h in enumerate(header) if h.strip().startswith(("AVL", "DVB"))]
    out = {}
    for s in starts:
        g = header[s].strip()
        cols = {f: [] for f in FEATURES}
        for ln in lines[1:]:
            cells = ln.split("\t")
            for k, f in enumerate(FEATURES):
                if s + 1 + k < len(cells):
                    v = _num(cells[s + 1 + k])
                    if v is not None:
                        cols[f].append(v)
        out[g] = cols
    return out


def summarize(tab):
    res = {}
    for g, cols in tab.items():
        res[g] = {
            f: {"n": len(v), "mean": round(float(np.mean(v)), 2), "sem": round(float(np.std(v, ddof=1) / np.sqrt(len(v))), 2)}
            for f, v in cols.items()
            if len(v) > 1
        }
    return res


def raw_trace_features(path, col=1):
    """Baseline, peak and half-width of one exported current-clamp trace (time in s, voltage in V)."""
    lines = open(path, errors="replace").read().splitlines()[3:]
    arr = np.array([[float(x) for x in ln.split("\t")[:2]] for ln in lines if ln.strip()])
    t, v = arr[:, 0] * 1000.0, arr[:, 1] * 1000.0
    base = float(np.median(v[: max(10, len(v) // 20)]))
    pk = int(np.argmax(v))
    half = base + 0.5 * (v[pk] - base)
    up = np.where(v[:pk] < half)[0]
    dn = np.where(v[pk:] < half)[0]
    width = float(t[pk + dn[0]] - t[up[-1] + 1]) if len(up) and len(dn) else float("nan")
    return {"n_samples": len(v), "duration_ms": float(t[-1] - t[0]), "baseline_mV": round(base, 2), "peak_mV": round(float(v[pk]), 2), "half_width_ms": round(width, 1)}


if __name__ == "__main__":
    out = {
        "avl_by_genotype": summarize(feature_table(f"{ROOT}/Fig_1/Fig 1c, 2g, and 3f AVL.txt")),
        "dvb_wt": summarize(feature_table(f"{ROOT}/Fig_1/Fig 1c DVB.txt")),
        "raw_trace_fig1a_right": raw_trace_features(f"{ROOT}/Fig_1/Fig 1a right.txt"),
    }
    print(json.dumps(out, indent=1))
    if len(sys.argv) > 1:
        json.dump(out, open(sys.argv[1], "w"), indent=1)
