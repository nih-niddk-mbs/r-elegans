"""Write experiments/jiang_targets_v1.json: AVL wild-type and DVB population feature means and sds from the Mendeley tables.

Source: Jiang et al. 2022 Nat Commun, Mendeley Data 10.17632/33mnszcbh8.1, Fig_1 feature tables (hand-measured by the authors).
The tables live outside Git; this script is the only reader, so servers need the small JSON, not the raw data.
"""

import hashlib
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import jiang_recordings as jr

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "experiments", "jiang_targets_v1.json")
FILES = {"AVL": ("Fig 1c, 2g, and 3f AVL.txt", "AVL WT"), "DVB": ("Fig 1c DVB.txt", None)}
KEYS = (("rest_mV", "rest"), ("peak_mV", "peak"), ("width_ms", "width"), ("ahp_mV", "ahp"), ("threshold_mV", "threshold"))


def main():
    out = {"source": "Jiang 2022 Nat Commun, Mendeley Data 10.17632/33mnszcbh8.1 (Fig_1 feature tables), hand-measured features; sd is the sample sd (ddof=1) across cells", "classes": {}}
    for cls, (fn, grp) in FILES.items():
        path = f"{jr.ROOT}/Fig_1/{fn}"
        tab = jr.feature_table(path)
        g = grp if grp in tab else list(tab)[0]
        rec = {"file": fn, "group": g, "sha256": hashlib.sha256(open(path, "rb").read()).hexdigest()}
        for src, dst in KEYS:
            v = np.array(tab[g][src], float)
            rec[dst] = {"n": int(len(v)), "mean": float(v.mean()), "sd": float(v.std(ddof=1))}
        out["classes"][cls] = rec
    json.dump(out, open(OUT, "w"), indent=1)
    print(json.dumps(out, indent=1)[:1500])


if __name__ == "__main__":
    main()
