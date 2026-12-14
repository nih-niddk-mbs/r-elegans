"""Read-only report for H3.0 fit files (RMD, AVL, DVB): acceptance counts and parameter movement among passing candidates."""

import argparse
import json

import numpy as np


def passing(cls, c, pen):
    r = c["response"]
    if not r:
        return False
    if "chi2_limit" in r:
        pen_lim = r.get("penalty_limit", 20)
        cls_ok = bool(r.get("all_classes_ok", 1))
        return r["chi2"] <= r["chi2_limit"] and pen < pen_lim and cls_ok
    if cls == "RMD":
        return abs(r["rest"] + 73) < 5 and -25 < r["up"] < 0 and abs(r["down"] + 73) < 8 and pen < 20
    return bool(r.get("spike")) and r["chi2"] <= 9.49 and pen < 20


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("files", nargs="+")
    a = ap.parse_args()
    for path in a.files:
        d = json.load(open(path))
        cls = d["cls"]
        c = d["candidates"]
        z = np.array([x["z"] for x in c])
        pen = 0.5 * (z**2).sum(1)
        ok = np.array([passing(cls, x, p) for x, p in zip(c, pen)])
        print(f"== {path}\n   class {cls}, generations done {d['generations_done']}, stored candidates {len(c)}, best loss {c[0]['loss']:.2f}")
        print(f"   best response {c[0]['response']}")
        pen_lim = c[0]["response"].get("penalty_limit", 20) if c[0]["response"] else 20
        rule_txt = (
            "rest within 5 mV of -73, up-state in [-25, 0] mV, down within 8 mV, penalty < 20"
            if cls == "RMD"
            else (
                f"chi-square within its 95% limit (stored per fit){', each class within its limit' if 'all_classes_ok' in c[0]['response'] else ''}, penalty < {pen_lim:g}"
                if c[0]["response"] and "chi2_limit" in c[0]["response"]
                else "spike, chi-square <= 9.49, penalty < 20"
            )
        )
        print(f"   meeting the acceptance rule: {int(ok.sum())}/{len(c)} (rule: {rule_txt})")
        if ok.sum():
            zeff = np.where(np.array([k == "halfnormal" for k in d.get("kinds", ["normal"] * z.shape[1])])[None, :], abs(z), z)
            zm = np.median(zeff[ok], 0)
            names = d["names"]
            order = np.argsort(-abs(zm))[:8]
            print("   largest median |z| among passing: " + ", ".join(f"{names[i]} {zm[i]:+.2f}" for i in order) + f"; count |z|>1: {int((abs(zm) > 1).sum())}/{len(zm)}")
            hn = [i for i, k in enumerate(d.get("kinds", [])) if k == "halfnormal"]
            if hn:
                sds = d["sds"]
                print("   formerly-zero channels (median value nS / prior scale; share of passing candidates above 0.5 scale; best candidate value):")
                for i in hn:
                    val = abs(z[ok][:, i]) * sds[i]
                    print(f"     {names[i]:12s} {np.median(val):.3f} / {sds[i]:.3f}  share>0.5 scale {np.mean(val > 0.5 * sds[i]):.2f}  best {abs(z[0][i]) * sds[i]:.3f}")
            if cls in ("AVL", "DVB"):
                for k in ("rest", "peak", "width", "ahp", "rin_GOhm", "rheobase_pA"):
                    v = np.array([x["response"][k] for x, o in zip(c, ok) if o and x["response"].get(k) is not None], float)
                    print(f"   {k:12s} min/median/max {v.min():.2f} / {np.median(v):.2f} / {v.max():.2f}")
        print("   note: only the best 200 evaluated candidates are stored; these are not population pass rates")


if __name__ == "__main__":
    main()
