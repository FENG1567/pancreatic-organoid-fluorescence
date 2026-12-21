"""Bias map: relative bias of dynamic / fixed / P95 readouts under known truth.

Object: disk of radius R at t0 with uniform signal density. At t1: area ratio r,
total signal factor f, mask error e (pixels eroded/dilated), translation s.
"""
import csv
import itertools
from pathlib import Path

import numpy as np

H = W = 256
YY, XX = np.mgrid[0:H, 0:W]
CY0, CX0 = 128.0, 128.0


def disk(cy, cx, r):
    return ((YY - cy) ** 2 + (XX - cx) ** 2) <= r * r


def main():
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    OUT = args.out
    OUT.mkdir(parents=True, exist_ok=True)
    R0 = 30.0
    A0 = np.pi * R0 ** 2
    S0 = 1000.0 * A0          # density 1000/px
    rows = []
    for r, f, e, s in itertools.product([0.4, 0.6, 0.8, 1.0, 1.5, 2.0], [2.0, 4.0], [0, 3, 6], [0, 5, 15]):
        R1 = R0 * np.sqrt(r)
        m0 = disk(CY0, CX0, R0)
        m1 = disk(CY0 + s, CX0, R1)
        A1 = m1.sum()
        # mask error: erode/dilate by e pixels (approximate by changing radius)
        Rm = max(R1 - e, 1.0)
        mm = disk(CY0 + s, CX0, Rm)
        dens1 = S0 * f / (np.pi * R1 ** 2)
        img = np.zeros((H, W))
        img[m1] = dens1
        true1 = S0 * f
        s_dyn = float(img[mm].sum())
        s_fix = float(img[m0].sum())
        p95 = float(np.percentile(img[mm], 95)) if mm.any() else 0.0
        rows.append(dict(r=r, f=f, e=e, s=s, true_delta=true1 - S0,
                         dyn_bias=(s_dyn - true1) / true1,
                         fix_bias=(s_fix - true1) / true1,
                         p95_ratio=p95 / (dens1 + 1e-9)))
    with (OUT / "bias_map.tsv").open("w", newline="") as h:
        w = csv.DictWriter(h, fieldnames=list(rows[0].keys()), delimiter="\t"); w.writeheader(); w.writerows(rows)
    print("r    e  s   dyn_bias  fix_bias  p95_ratio")
    for r in (0.4, 0.8, 1.0, 1.5, 2.0):
        for e in (0, 6):
            sub = [x for x in rows if x["r"] == r and x["e"] == e and x["s"] == 0 and x["f"] == 2.0]
            if sub:
                x = sub[0]
                print(f"{r:<4} {e:<2} {0:<2}  {x['dyn_bias']:+.3f}   {x['fix_bias']:+.3f}   {x['p95_ratio']:.3f}")
    print("WROTE", OUT / "bias_map.tsv", len(rows), "rows")


if __name__ == "__main__":
    main()

