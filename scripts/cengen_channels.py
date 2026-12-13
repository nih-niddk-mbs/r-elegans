"""Read-only: CeNGEN L4 thresholded expression of the model's channel genes in selected neuron classes.

Input: the four binary-expression tables (021821_*_threshold{1..4}.csv) in OneDrive/r-elegans/raw/expression/cengen_L4. A value of 0 means the gene is
not expressed in that class at that threshold; a value above 0 is the average TPM per class. For each gene and class the script reports the most
stringent threshold (1 liberal, 2 medium, 3 conservative, 4 stringent) at which the gene is still called expressed (0 if even threshold 1 calls it
absent), and the TPM at threshold 1.
"""

import argparse
import csv
import os
import sys

DIR = os.path.expanduser("~/OneDrive/r-elegans/raw/expression/cengen_L4")
FILES = {1: "021821_liberal_threshold1.csv", 2: "021821_medium_threshold2.csv", 3: "021821_conservative_threshold3.csv", 4: "021821_stringent_threshold4.csv"}

FAMILIES = {
    "SHL1": ["shl-1"], "SHK1": ["shk-1"], "KVS1": ["kvs-1"], "EGL2": ["egl-2"], "EGL36": ["egl-36"],
    "KQT3": ["kqt-3", "kqt-1", "kqt-2"], "EGL19": ["egl-19"], "UNC2": ["unc-2"], "CCA1": ["cca-1"],
    "SLO1": ["slo-1"], "SLO2": ["slo-2"], "KCNL": ["kcnl-1", "kcnl-2", "kcnl-3", "kcnl-4"],
    "NCA": ["nca-1", "nca-2", "nlf-1", "unc-79", "unc-80"], "IRK": ["irk-1", "irk-2", "irk-3"], "EXP2": ["exp-2"],
}


def load():
    tables = {}
    for t, name in FILES.items():
        with open(os.path.join(DIR, name), newline="") as fh:
            rd = csv.DictReader(fh)
            classes = [c for c in rd.fieldnames if c not in ("", "gene_name", "Wormbase_ID")]
            tables[t] = {row["gene_name"]: row for row in rd}
    return tables, classes


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--list-classes", action="store_true")
    a.add_argument("--classes", nargs="*", default=["AVL", "DVB", "RMD", "AVA", "ASER", "AWA", "AWC_ON", "VA", "VB", "VD"])
    args = a.parse_args()
    tables, classes = load()
    if args.list_classes:
        print(len(classes), "classes:", " ".join(classes))
        return
    missing = [c for c in args.classes if c not in classes]
    if missing:
        print("classes not in the table:", missing, "(use --list-classes)")
    cls = [c for c in args.classes if c in classes]
    print("level = most stringent threshold (1 liberal .. 4 stringent) at which the gene is called expressed; 0 = not expressed even at threshold 1; (TPM at threshold 1)")
    print(f"{'family':<6} {'gene':<8} " + " ".join(f"{c:>13}" for c in cls))
    for fam, genes in FAMILIES.items():
        for g in genes:
            cells = []
            for c in cls:
                level, tpm = 0, 0.0
                for t in (1, 2, 3, 4):
                    row = tables[t].get(g)
                    if row is None:
                        level = -1
                        break
                    v = float(row[c])
                    if t == 1:
                        tpm = v
                    if v > 0:
                        level = t
                cells.append("not in table" if level == -1 else f"{level} ({tpm:.1f})")
            print(f"{fam:<6} {g:<8} " + " ".join(f"{x:>13}" for x in cells))


if __name__ == "__main__":
    main()
