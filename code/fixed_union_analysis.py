"""Reanalyse OrganoID PI with one fixed, union-over-time background exclusion."""
import argparse
import csv
import zlib
from collections import defaultdict
from pathlib import Path

import numpy as np
import tifffile
from scipy import ndimage

from github_release_raw_image_support import read_source_manifest


SHAPE = (19, 1022, 1024)
HOURS = np.arange(0, 73, 4, dtype=float)
BLOCK = 32


def read_tsv(path):
    with Path(path).open(newline="", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f, delimiter="\t"))


def write_tsv(path, rows):
    rows = list(rows)
    if not rows:
        raise ValueError(f"Refusing to write an empty table: {path}")
    with Path(path).open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), delimiter="\t")
        w.writeheader()
        w.writerows(rows)


def resolve_sources(raw, manifest, fields):
    by_name = read_source_manifest(manifest)
    sources, checks = {}, []
    for field in fields:
        xy = field["xy"]
        stem = f"20210518_U049MIS002_XY{xy:03d}_Z3"
        paths = {ch: raw / f"{stem}_{suffix}.tif" for ch, suffix in
                 (("pi", "C3"), ("label", "C1_labeled"), ("bf", "C1"))}
        for ch, p in paths.items():
            expected = by_name.get(p.name)
            if expected is None:
                raise ValueError(f"No source ZIP manifest entry: {p.name}")
            crc = 0
            with p.open("rb") as f:
                for block in iter(lambda: f.read(8 << 20), b""):
                    crc = zlib.crc32(block, crc)
            size = p.stat().st_size
            ok = crc == int(expected["crc"]) and size == int(expected["usize"])
            checks.append({"xy": xy, "channel": ch, "file": p.name,
                           "size_bytes": size, "zip_crc32": crc,
                           "expected_size_bytes": int(expected["usize"]),
                           "expected_crc32": int(expected["crc"]), "verified": int(ok)})
            if not ok:
                raise ValueError(f"ZIP CRC/size mismatch: {p.name}")
        sources[xy] = paths
    return sources, checks


def fields_from_table(path):
    rows = read_tsv(path)
    output = []
    seen = set()
    for r in rows:
        xy, dose = int(r["xy"]), int(float(r["dose"]))
        if xy in seen:
            raise ValueError(f"Duplicate field in endpoint table: {xy}")
        seen.add(xy)
        output.append({"xy": xy, "dose": dose})
    if len(output) != 42:
        raise ValueError(f"Expected 42 fields; found {len(output)}")
    return output


def background_surface(frame, eligible):
    """Use the v2 32-pixel block-median surface on one fixed eligible region."""
    height, width = frame.shape
    ny, nx = height // BLOCK + 1, width // BLOCK + 1
    grid = np.full((ny, nx), np.nan)
    valid_blocks = 0
    for iy in range(ny):
        ys = slice(iy * BLOCK, (iy + 1) * BLOCK)
        for ix in range(nx):
            xs = slice(ix * BLOCK, (ix + 1) * BLOCK)
            sel = eligible[ys, xs]
            if np.count_nonzero(sel) >= 32:
                grid[iy, ix] = np.median(frame[ys, xs][sel])
                valid_blocks += 1
    median = float(np.nanmedian(grid))
    if not np.isfinite(median):
        raise ValueError("Fixed common region yields no eligible background blocks")
    filled = ndimage.median_filter(np.where(np.isnan(grid), median, grid), size=3, mode="nearest")
    surface = ndimage.zoom(filled, (height / ny, width / nx), order=1, mode="nearest")[:height, :width]
    if surface.shape != frame.shape:
        padded = np.full(frame.shape, median)
        padded[:surface.shape[0], :surface.shape[1]] = surface
        surface = padded
    return surface, valid_blocks, int(np.isnan(grid).sum())


def edge_summary(mask, margin=20):
    h, w = mask.shape
    edge = np.zeros(mask.shape, dtype=bool)
    edge[:margin, :] = True
    edge[-margin:, :] = True
    edge[:, :margin] = True
    edge[:, -margin:] = True
    return bool(np.any(mask[0, :]) or np.any(mask[-1, :]) or np.any(mask[:, 0]) or np.any(mask[:, -1])), int(np.count_nonzero(mask & edge))


def plot_outputs(out, fields, effects):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    doses = sorted({f["dose"] for f in fields})
    # Field-level same-scale censored-minus-entering values, with dose-specific points.
    pdf = out / "fixed_union_field_effects.pdf"
    fig, axes = plt.subplots(1, 2, figsize=(12, 5), constrained_layout=True)
    for ax, metric, label in ((axes[0], "auc_censored_minus_entering", "0–72 h AUC (thousand PI units·h)"),
                              (axes[1], "endpoint_censored_minus_entering", "72 h signal (thousand PI units)")):
        rng = np.random.default_rng(20261210)
        for i, dose in enumerate(doses):
            vals = [float(r[metric]) for r in effects if int(r["dose_nm"]) == dose]
            jitter = rng.uniform(-0.12, 0.12, len(vals))
            ax.scatter(np.full(len(vals), i) + jitter, vals, s=22, alpha=.72, color="#2878B5", edgecolor="white", linewidth=.35)
            ax.plot([i - .22, i + .22], [np.median(vals)] * 2, color="#B33A3A", lw=2)
        ax.axhline(0, color="#444444", lw=.8)
        ax.set_xticks(range(len(doses)), [str(d) for d in doses])
        ax.set_xlabel("Dose (nM); six fields per dose")
        ax.set_ylabel(label)
        ax.set_title("Censored − entering signal; field-level")
        ax.grid(axis="y", alpha=.2)
    fig.suptitle("Fixed union-over-time background exclusion; no inferential intervals")
    fig.savefig(pdf)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--raw", type=Path, required=True)
    p.add_argument("--manifest", type=Path, required=True)
    p.add_argument("--fields", type=Path, required=True)
    p.add_argument("--legacy-effects", type=Path, required=True)
    p.add_argument("--registration", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--margin", type=int, default=20)
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    fields = fields_from_table(args.fields)
    sources, checks = resolve_sources(args.raw, args.manifest, fields)
    write_tsv(args.out / "source_crc.tsv", checks)
    if not all(int(r["verified"]) == 1 for r in checks) or len(checks) != 126:
        raise ValueError("Expected 126 verified source TIFFs")
    old = {(int(r["xy"]), r["method"]): r for r in read_tsv(args.legacy_effects)}
    reg_rows = read_tsv(args.registration)
    reg = {(int(r["xy"]), int(r["frame"])): r for r in reg_rows}
    if len(reg) != 798:
        raise ValueError(f"Expected 798 registered frames, found {len(reg)}")

    field_qc, frame_qc, effects = [], [], []
    for field in fields:
        xy, dose = field["xy"], field["dose"]
        pi, labels, bf = [tifffile.imread(sources[xy][ch]) for ch in ("pi", "label", "bf")]
        if any(a.shape != SHAPE for a in (pi, labels, bf)):
            raise ValueError(f"Unexpected stack shape for XY{xy:03d}: {pi.shape}, {labels.shape}, {bf.shape}")
        masks = labels > 0
        union = np.any(masks, axis=0)
        eligible = ndimage.distance_transform_edt(~union) > args.margin
        eligible_pixels = int(eligible.sum())
        # Count image-overlapping cells only (the v2 interpolation grid has one
        # intentionally empty padding column when width is an exact block multiple).
        ny, nx = (SHAPE[1] + BLOCK - 1) // BLOCK, (SHAPE[2] + BLOCK - 1) // BLOCK
        valid_blocks = 0
        for iy in range(ny):
            for ix in range(nx):
                ss = eligible[iy * BLOCK:(iy + 1) * BLOCK, ix * BLOCK:(ix + 1) * BLOCK]
                valid_blocks += int(np.count_nonzero(ss) >= 32)
        base = masks[0]
        union_edge, union_edge_n = edge_summary(union, args.margin)
        field_qc.append({
            "xy": xy, "dose_nm": dose, "frames": len(masks), "image_height": SHAPE[1], "image_width": SHAPE[2],
            "baseline_mask_pixels": int(base.sum()), "union_over_time_pixels": int(union.sum()),
            "union_to_baseline_area_ratio": float(union.sum() / max(base.sum(), 1)),
            "common_background_margin_px": args.margin, "common_background_pixels": eligible_pixels,
            "common_background_fraction_of_fov": float(eligible_pixels / (SHAPE[1] * SHAPE[2])),
            "valid_32px_background_blocks": valid_blocks, "total_32px_grid_cells": ny * nx,
            "union_touches_image_edge": int(union_edge), "union_pixels_within_edge_margin": union_edge_n,
            "edge_truncated_frames": sum(edge_summary(m, args.margin)[0] for m in masks),
        })

        curves = {k: [] for k in ("dynamic", "fixed", "censored", "entering")}
        for t, frame16 in enumerate(pi):
            frame = frame16.astype(np.float64)
            m = masks[t]
            bg, n_valid, n_filled = background_surface(frame, eligible)
            signal = frame - bg
            dyn = float(signal[m].sum() / 1000)
            fix = float(signal[base].sum() / 1000)
            cens = float(signal[base & ~m].sum() / 1000)
            ent = float(signal[m & ~base].sum() / 1000)
            if not np.isclose(fix - dyn, cens - ent, rtol=1e-10, atol=1e-6):
                raise ValueError(f"Censored-entering identity failed XY{xy} frame {t}")
            for k, v in zip(curves, (dyn, fix, cens, ent)):
                curves[k].append(v)

            intersection = int(np.count_nonzero(base & m))
            union_current = int(np.count_nonzero(base | m))
            raw_iou = intersection / max(union_current, 1)
            edge_hit, edge_n = edge_summary(m, args.margin)
            centroid = ndimage.center_of_mass(m) if m.any() else (np.nan, np.nan)
            y0, x0 = ndimage.center_of_mass(base)
            q = reg.get((xy, t))
            if q is None:
                raise ValueError(f"Missing BF registration row XY{xy} t={t}")
            dy, dx = int(q["dy_applied_px"]), int(q["dx_applied_px"])
            moved = ndimage.shift(base, (dy, dx), order=0, mode="constant", cval=0, prefilter=False) if int(q["accepted_translation"]) else base
            reg_inter = int(np.count_nonzero(moved & m))
            reg_union = int(np.count_nonzero(moved | m))
            registered_iou = reg_inter / max(reg_union, 1)
            frame_qc.append({
                "xy": xy, "dose_nm": dose, "frame": t, "hour": int(HOURS[t]),
                "current_mask_pixels": int(m.sum()), "baseline_intersection_pixels": intersection,
                "baseline_mask_retained_in_current": float(intersection / max(base.sum(), 1)),
                "current_mask_within_baseline": float(intersection / max(m.sum(), 1)), "raw_mask_iou": raw_iou,
                "mask_centroid_dy_from_baseline_px": float(centroid[0] - y0),
                "mask_centroid_dx_from_baseline_px": float(centroid[1] - x0),
                "current_mask_touches_image_edge": int(edge_hit), "current_mask_pixels_within_edge_margin": edge_n,
                "bf_shift_applied_dy_px": dy, "bf_shift_applied_dx_px": dx,
                "bf_tiles_passing": int(q["tiles_passing_peak_and_shift"]),
                "bf_tiles_in_consensus": int(q["tiles_in_consensus"]),
                "bf_shift_accepted": int(q["accepted_translation"]),
                "registered_baseline_current_iou": registered_iou,
                "registered_baseline_retained_fraction": float(moved.sum() / max(base.sum(), 1)),
                "background_blocks_used": n_valid, "background_grid_cells_filled": n_filled,
            })

        def auc(v):
            v = np.asarray(v, dtype=float)
            return float(np.sum((v[1:] + v[:-1]) * np.diff(HOURS) / 2))
        aucs = {k: auc(v) for k, v in curves.items()}
        endpoints = {k: float(curves[k][-1] - curves[k][0]) for k in curves}
        if not np.isclose(aucs["fixed"] - aucs["dynamic"], aucs["censored"] - aucs["entering"], rtol=1e-10, atol=1e-5):
            raise ValueError(f"AUC censored-entering identity failed XY{xy}")
        if not np.isclose(endpoints["fixed"] - endpoints["dynamic"], endpoints["censored"] - endpoints["entering"], rtol=1e-10, atol=1e-6):
            raise ValueError(f"Endpoint censored-entering identity failed XY{xy}")
        archived = old[(xy, "surface20")]
        effects.append({
            "xy": xy, "dose_nm": dose,
            "auc_dynamic": aucs["dynamic"], "auc_fixed_baseline_mask": aucs["fixed"],
            "auc_censored": aucs["censored"], "auc_entering": aucs["entering"],
            "auc_censored_minus_entering": aucs["censored"] - aucs["entering"],
            "endpoint_dynamic_change": endpoints["dynamic"], "endpoint_fixed_baseline_change": endpoints["fixed"],
            "endpoint_censored": endpoints["censored"], "endpoint_entering": endpoints["entering"],
            "endpoint_censored_minus_entering": endpoints["censored"] - endpoints["entering"],
            "archived_v2_surface20_auc_fixed_minus_dynamic": float(archived["auc_fixed_minus_dynamic"]),
            "union_background_minus_archived_auc_effect": (aucs["fixed"] - aucs["dynamic"]) - float(archived["auc_fixed_minus_dynamic"]),
            "auc_conservation_error": aucs["fixed"] - aucs["dynamic"] - aucs["censored"] + aucs["entering"],
            "endpoint_conservation_error": endpoints["fixed"] - endpoints["dynamic"] - endpoints["censored"] + endpoints["entering"],
        })
        del pi, labels, bf, masks, union, eligible

    write_tsv(args.out / "field_spatial_support.tsv", field_qc)
    write_tsv(args.out / "frame_registration_crop_qc.tsv", frame_qc)
    write_tsv(args.out / "field_fixed_union_effects.tsv", effects)
    group = []
    for dose in sorted({f["dose"] for f in fields}):
        drows = [r for r in effects if int(r["dose_nm"]) == dose]
        row = {"dose_nm": dose, "n_fields": len(drows)}
        for metric in ("auc_censored", "auc_entering", "auc_censored_minus_entering",
                       "endpoint_censored", "endpoint_entering", "endpoint_censored_minus_entering"):
            row[f"median_{metric}"] = float(np.median([r[metric] for r in drows]))
        group.append(row)
    vehicle = next(r for r in group if int(r["dose_nm"]) == 0)
    for row in group:
        for metric in ("auc_censored", "auc_entering", "auc_censored_minus_entering",
                       "endpoint_censored", "endpoint_entering", "endpoint_censored_minus_entering"):
            row[f"median_difference_vs_vehicle_{metric}"] = row[f"median_{metric}"] - vehicle[f"median_{metric}"]
    write_tsv(args.out / "group_fixed_union_effects.tsv", group)
    plot_outputs(args.out, fields, effects)


if __name__ == "__main__":
    main()
