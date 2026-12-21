"""19-frame field and object readouts for all locally available fields."""
import csv
from pathlib import Path

import numpy as np
import tifffile
from scipy import ndimage

DOSES = [np.inf, 0, None, 1000, 300, 100, 30, 10, 3]


def dose_rep(xy):
    return DOSES[(int(xy) - 1) // 6], int(xy) % 6


def bg_surface(frame, dist, block=32, margin=20):
    H, W = frame.shape
    ny, nx = H // block + 1, W // block + 1
    grid = np.full((ny, nx), np.nan)
    sel = dist > margin
    for iy in range(ny):
        ys, ye = iy * block, min((iy + 1) * block, H)
        for ix in range(nx):
            xs, xe = ix * block, min((ix + 1) * block, W)
            m = sel[ys:ye, xs:xe]
            if m.sum() >= 32:
                grid[iy, ix] = np.median(frame[ys:ye, xs:xe][m])
    g = np.nanmedian(grid)
    grid = ndimage.median_filter(np.where(np.isnan(grid), g, grid), size=3, mode="nearest")
    surf = ndimage.zoom(grid, (H / ny, W / nx), order=1, mode="nearest")[:H, :W]
    if surf.shape != frame.shape:
        pad = np.full(frame.shape, g); pad[:surf.shape[0], :surf.shape[1]] = surf; surf = pad
    return surf


def disk_region(L0, factor=1.5):
    H, W = L0.shape
    yy, xx = np.mgrid[0:H, 0:W]
    R = np.zeros_like(L0, dtype=bool)
    for i in range(1, int(L0.max()) + 1):
        m = L0 == i
        area = int(m.sum())
        if area == 0:
            continue
        cy, cx = ndimage.center_of_mass(m)
        r = factor * np.sqrt(area / np.pi)
        y0, y1 = max(0, int(cy - r)), min(H, int(cy + r) + 1)
        x0, x1 = max(0, int(cx - r)), min(W, int(cx + r) + 1)
        sub = (yy[y0:y1, x0:x1] - cy) ** 2 + (xx[y0:y1, x0:x1] - cx) ** 2 <= r * r
        R[y0:y1, x0:x1] |= sub
    return R


def main():
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--raw", type=Path, required=True)
    args = parser.parse_args()
    GEM, OUT = args.raw, args.out
    OUT.mkdir(parents=True, exist_ok=True)
    fields = []
    for p in sorted(GEM.glob("*_C3.tif")):
        xy = int(p.name.split("_XY")[1][:3])
        if (GEM / p.name.replace("_C3.tif", "_C1_labeled.tif")).exists():
            if 7 <= xy <= 12 or 19 <= xy <= 54:
                fields.append(xy)
    if len(fields) != 42 or len(set(fields)) != 42:
        raise ValueError(f"Expected 42 distinct archived XY positions, got {len(fields)}")
    print("FIELDS", len(fields), flush=True)
    fcols = ["xy", "dose", "replicate", "t", "hour", "s_dyn", "s_fixR", "s_disk", "s_dil",
             "s_anchor", "s_cens", "s_ent", "s_out", "s_total", "area_dyn", "area_R0", "n_obj", "bg"]
    ocols = ["xy", "dose", "replicate", "t", "hour", "obj_id", "area", "sum", "mean", "p95"]
    with (OUT / "image_19frame_readouts.tsv").open("w", newline="") as fh, \
         (OUT / "object_readouts_19.tsv").open("w", newline="") as oh:
        fw = csv.DictWriter(fh, fieldnames=fcols, delimiter="\t"); fw.writeheader()
        ow = csv.DictWriter(oh, fieldnames=ocols, delimiter="\t"); ow.writeheader()
        for xy in fields:
            tag = f"20210518_U049MIS002_XY{xy:03d}_Z3"
            pi = tifffile.imread(GEM / f"{tag}_C3.tif")
            lab = tifffile.imread(GEM / f"{tag}_C1_labeled.tif")
            dose, rep = dose_rep(xy)
            L0 = lab[0]; R0 = L0 > 0
            Rd = disk_region(L0)
            Rdil = ndimage.binary_dilation(R0, iterations=10)
            near = ndimage.distance_transform_edt(~R0) <= 15
            for t in range(19):
                frame = pi[t].astype(np.float64)
                L = lab[t]; Mt = L > 0
                dist = ndimage.distance_transform_edt(~Mt)
                b = bg_surface(frame, dist)
                I = frame - b
                A5 = R0 | (Mt & near)
                fw.writerow(dict(xy=xy, dose=dose, replicate=rep, t=t, hour=t * 4,
                                 s_dyn=float(I[Mt].sum()) / 1000.0, s_fixR=float(I[R0].sum()) / 1000.0,
                                 s_disk=float(I[Rd].sum()) / 1000.0, s_dil=float(I[Rdil].sum()) / 1000.0,
                                 s_anchor=float(I[A5].sum()) / 1000.0,
                                 s_cens=float(I[R0 & ~Mt].sum()) / 1000.0,
                                 s_ent=float(I[Mt & ~R0].sum()) / 1000.0,
                                 s_out=float(I[~Mt].sum()) / 1000.0, s_total=float(I.sum()) / 1000.0,
                                 area_dyn=int(Mt.sum()), area_R0=int(R0.sum()), n_obj=int(L.max()),
                                 bg=float(b.mean())))
                for oid in np.unique(L):
                    if oid == 0:
                        continue
                    m = L == oid
                    v = I[m]
                    if v.size == 0:
                        continue
                    ow.writerow(dict(xy=xy, dose=dose, replicate=rep, t=t, hour=t * 4,
                                     obj_id=int(oid), area=int(v.size), sum=float(v.sum()),
                                     mean=float(v.mean()), p95=float(np.percentile(v, 95))))
            fh.flush(); oh.flush()
            print("DONE", xy, flush=True)
    print("ALL_DONE", flush=True)


if __name__ == "__main__":
    main()

