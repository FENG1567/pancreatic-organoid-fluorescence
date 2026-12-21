"""DeathPro pixel-level external test: Hoechst mask + PI readout, fixed vs dynamic."""
import csv, glob, re
from pathlib import Path

import numpy as np
import tifffile
from scipy import ndimage


SUBST = ["Belinostat", "BKM120", "Doxorubicin", "AZD5363", "DAPT", "NSC23766", "MK5108",
         "Temsirolimus", "Cyclopamine", "Decitabine", "AZD2014", "ctrl"]
DOSES = [100000, 33333.33333, 11111.11111, 3703.703704, 1234.567901, 411.5226337, 137.1742112, 45.72473708]


def otsu(a):
    hist, _ = np.histogram(a, bins=256, range=(0, 256))
    hist = hist.astype(float)
    p = hist / hist.sum()
    omega = np.cumsum(p)
    mu = np.cumsum(p * np.arange(256))
    mu_t = mu[-1]
    denom = omega * (1 - omega)
    denom[denom == 0] = 1e-9
    sigma = (mu_t * omega - mu) ** 2 / denom
    return int(np.argmax(sigma))


def mask_from_hoechst(a):
    t = max(otsu(a), 10)
    m = a > t
    m = ndimage.binary_opening(m, iterations=1)
    lab, n = ndimage.label(m)
    if n:
        sizes = ndimage.sum(m, lab, range(1, n + 1))
        m = np.isin(lab, [i + 1 for i, s in enumerate(sizes) if s >= 20])
    return m


def main():
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--image-root", type=Path, required=True)
    args = parser.parse_args()
    D, OUT = args.image_root, args.out
    OUT.mkdir(parents=True, exist_ok=True)
    files = glob.glob(str(D / "*" / "*.tif"))
    print("files", len(files))
    # index by (hour, well, pos, ch)
    idx = {}
    for f in files:
        name = Path(f).name
        m = re.search(r"OC12_(\d+)h__W(\d+)__P(\d+)_channel(\d)", name)
        if not m:
            continue
        h, w, p, c = int(m.group(1)), int(m.group(2)), int(m.group(3)), int(m.group(4))
        idx[(h, w, p, c)] = f
    hours = sorted({k[0] for k in idx})
    wells = sorted({k[1] for k in idx})
    print("hours", hours, "wells", len(wells))
    rows = []
    for w in wells:
        col = (w - 1) % 12
        row = (w - 1) // 12
        subst = SUBST[col]
        dose = 0.0 if col == 11 else DOSES[row]
        for p in (1, 2):
            k0 = (hours[0], w, p, 0); k1 = (hours[-1], w, p, 0)
            if k0 not in idx or k1 not in idx:
                continue
            h0 = tifffile.imread(idx[k0]).astype(np.float64)
            h1 = tifffile.imread(idx[k1]).astype(np.float64)
            pi0 = tifffile.imread(idx[(hours[0], w, p, 1)]).astype(np.float64)
            pi1 = tifffile.imread(idx[(hours[-1], w, p, 1)]).astype(np.float64)
            m0 = mask_from_hoechst(h0); m1 = mask_from_hoechst(h1)
            if m0.sum() < 50 or m1.sum() < 50:
                continue
            dist = ndimage.distance_transform_edt(~m1)
            bg = float(np.median(pi1[dist > 10])) if (dist > 10).any() else 0.0
            bg0 = float(np.median(pi0[dist > 10])) if (dist > 10).any() else 0.0
            I1 = pi1 - bg; I0 = pi0 - bg0
            s_dyn = float(I1[m1].sum()) - float(I0[m0].sum())
            s_fix = float(I1[m0].sum()) - float(I0[m0].sum())
            cens = float(I1[m0 & ~m1].sum())
            ent = float(I1[m1 & ~m0].sum())
            rows.append(dict(well=w, pos=p, substance=subst, dose_nM=dose,
                             area0=int(m0.sum()), area1=int(m1.sum()),
                             s_dyn=s_dyn, s_fix=s_fix, cens=cens, ent=ent,
                             delta_fix_minus_dyn=s_fix - s_dyn))
    with (OUT / "deathpro_readouts.tsv").open("w", newline="") as h:
        w = csv.DictWriter(h, fieldnames=list(rows[0].keys()), delimiter="\t"); w.writeheader(); w.writerows(rows)
    print("rows", len(rows))
    # aggregate by substance and dose
    from collections import defaultdict
    agg = defaultdict(list)
    for r in rows:
        agg[(r["substance"], r["dose_nM"])].append(r)
    print("substance dose n area_ratio delta_fix_minus_dyn")
    for (s, d), v in sorted(agg.items(), key=lambda x: (x[0][0], -x[0][1])):
        ar = np.median([x["area1"] / x["area0"] for x in v])
        dd = np.median([x["delta_fix_minus_dyn"] for x in v])
        print(f"{s:<12} {d:>10.1f} {len(v):>2} {ar:>6.2f} {dd:>12.0f}")
    print("WROTE", OUT / "deathpro_readouts.tsv")


if __name__ == "__main__":
    main()

