"""Known-truth synthetic tests for the fixed-vs-dynamic region decomposition.

Pure numpy. A 256x256 field with an exact linear background and Gaussian
objects. One background plane is fitted per image from pixels outside the
dynamic mask (same rule as the server pipeline), then all regions are summed on
that single background-corrected image. Truth is the total object signal.
"""
import csv
import numpy as np
from pathlib import Path

H = W = 256
YY, XX = np.mgrid[0:H, 0:W]


def gauss(cy, cx, sy, sx, amp):
    return amp * np.exp(-(((YY - cy) ** 2) / (2 * sy ** 2) + ((XX - cx) ** 2) / (2 * sx ** 2)))


def bg(level=800.0, gy=0.05, gx=0.08):
    return level + gy * YY + gx * XX


def dilate(mask, r):
    out = mask.copy()
    for dy in range(-r, r + 1):
        for dx in range(-r, r + 1):
            if dy * dy + dx * dx <= r * r:
                out |= np.roll(np.roll(mask, dy, 0), dx, 1)
    return out


def erode(mask, r):
    return ~dilate(~mask, r)


def plane_bg(img, mask=None, margin=8, clip=3.0):
    """Robust global plane fit, independent of the region mask (handles empty masks)."""
    A = np.c_[np.ones(H * W), YY.ravel(), XX.ravel()]
    y = img.ravel().astype(np.float64)
    keep = np.ones(H * W, dtype=bool)
    coef = np.zeros(3)
    for _ in range(4):
        coef, *_ = np.linalg.lstsq(A[keep], y[keep], rcond=None)
        resid = y - A @ coef
        mad = np.median(np.abs(resid[keep] - np.median(resid[keep]))) + 1e-9
        keep = np.abs(resid - np.median(resid[keep])) < clip * 1.4826 * mad
    return (A @ coef).reshape(H, W)


def scenario(name, obj0, obj1, mask0, mask1):
    b0, b1 = bg(), bg(level=960.0)   # 20% offset drift, identical gradient
    img0, img1 = b0 + obj0, b1 + obj1
    I0 = img0 - plane_bg(img0, mask0)
    I1 = img1 - plane_bg(img1, mask1)
    dyn = I1[mask1].sum() - I0[mask0].sum()
    fix = I1[mask0].sum() - I0[mask0].sum()
    whole = I1.sum() - I0.sum()
    cens = I1[mask0 & ~mask1].sum()
    ent = I1[mask1 & ~mask0].sum()
    truth = float(obj1.sum() - obj0.sum())
    rows = [dict(scenario=name, method=m, delta_est=v, delta_true=truth, bias=v - truth,
                 rel_bias=(v - truth) / truth if truth else None)
            for m, v in (("A1_dyn", dyn), ("A3_fix", fix), ("A2_whole", whole))]
    resid = dyn - ((fix) + ent - cens)
    return rows, resid, dict(cens=cens, ent=ent, dyn=dyn, fix=fix)


def main():
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    OUT = args.out / "validation_synthetic.tsv"
    rows = []
    o = gauss(128, 128, 18, 18, 120.0)
    m = o > 5
    o2 = gauss(128, 128, 12, 12, 120.0 * (18 / 12) ** 2)   # conserved integral
    m2 = o2 > 5
    on = o2 + gauss(60, 200, 14, 14, 90.0)
    cases = [
        ("stable", o, o, m, m),
        ("shrink_mask_follows", o, o2, m, m2),
        ("shrink_mask_eroded2px", o, o2, m, erode(m2, 2)),
        ("complete_dropout", o, o2, m, np.zeros_like(m2)),
        ("new_object_outside", o, on, m, on > 5),
        ("bg_drift_only", o, o, m, m),
    ]
    for name, a, b, ma, mb in cases:
        r, resid, parts = scenario(name, a, b, ma, mb)
        rows += r
        print(f"identity {name:<24} residual={resid:+.6f}  cens={parts['cens']:.0f} ent={parts['ent']:.0f}")
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with OUT.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()), delimiter="\t")
        w.writeheader(); w.writerows(rows)
    for r in rows:
        pct = f"{100*r['rel_bias']:+.1f}%" if r["rel_bias"] not in (None, 0) else "n/a"
        print(f"{r['scenario']:<24} {r['method']:<9} est={r['delta_est']:>9.0f} true={r['delta_true']:>8.0f} bias={r['bias']:>8.0f} ({pct})")
    print("WROTE", OUT)


if __name__ == "__main__":
    main()

