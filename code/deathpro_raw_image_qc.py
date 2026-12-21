"""Recompute DeathPro position QC and background-sensitive readouts from MIPs."""

import argparse
import csv
import math
import re
from collections import defaultdict
from pathlib import Path

import numpy as np
import tifffile
from scipy import ndimage as ndi


REFERENCES = {
    "untreated": {"untreated"},
    "all_controls": {"untreated", "EtOH", "DMSO"},
    "EtOH_only_sensitivity": {"EtOH"},
    "DMSO_only_sensitivity": {"DMSO"},
}
CONTROL = {"ctrl": "untreated", "EtOH": "EtOH", "DMSO": "DMSO"}
TIME_DIR = {"0h": "150612_OC12_0h_2.1_MIPs", "72h": "150615_OC12_72h_2.1_MIPs"}
SATURATION_LIMIT = 1e-3
CONTRAST_LIMIT = 10.0
SHIFT_LIMIT = 30.0
REVERSAL_THRESHOLD = 0.10


def load_layout(path):
    rows = defaultdict(list)
    with path.open(newline="", encoding="utf-8-sig") as handle:
        reader = csv.reader(handle)
        if next(reader) != [str(i) for i in range(13)]:
            raise ValueError("Unexpected DeathPro plate-layout header")
        for row in reader:
            rows[row[0]].append([x.strip() for x in row[1:]])
    fields = ("substance", "dose", "unit of dose", "CellLine")
    if any(len(rows[k]) != 8 or any(len(r) != 12 for r in rows[k]) for k in fields):
        raise ValueError("Expected an 8-by-12 source layout")
    out = {}
    for well in range(1, 97):
        i, j = divmod(well - 1, 12)
        name, dose = rows["substance"][i][j], float(rows["dose"][i][j])
        if rows["unit of dose"][i][j] != "nM" or rows["CellLine"][i][j] != "OC12":
            raise ValueError(f"Unexpected source metadata at well {well}")
        ctrl = CONTROL.get(name, "")
        if bool(ctrl) != (j == 11 and dose == 0):
            raise ValueError(f"Control placement or dose inconsistent at well {well}")
        out[well] = {"substance": name, "dose_nm": dose, "control": ctrl}
    return out


def load_source_readouts(path):
    out = {}
    with path.open(newline="", encoding="utf-8-sig") as handle:
        for row in csv.DictReader(handle, delimiter="\t"):
            key = (int(row["well"]), int(row["pos"]))
            out[key] = row
    if len(out) != 192:
        raise ValueError(f"Expected 192 archived position readouts, got {len(out)}")
    return out


def segment_hoechst(image):
    """Rebuild the 2-D Hoechst mask from the published workflow settings."""
    x = np.asarray(image, dtype=np.float32)
    local_mean = ndi.uniform_filter(x, size=51, mode="reflect")
    mask = (x > local_mean) & (x > 0)
    mask = ndi.binary_opening(mask, structure=np.ones((3, 3), dtype=bool))
    labels, n = ndi.label(mask, structure=np.array([[0, 1, 0], [1, 1, 1], [0, 1, 0]], dtype=bool))
    sizes = np.bincount(labels.ravel())
    # CodeEV1's 2-D filter annotation specifies connected components of 7–2000 px.
    keep = np.flatnonzero((sizes >= 7) & (sizes <= 2000))
    keep = keep[keep != 0]
    return np.isin(labels, keep)


def mean_contrast(image, mask):
    inside = image[mask]
    outside = image[~mask]
    if not inside.size or not outside.size:
        return float("nan")
    return float(np.mean(inside) / max(float(np.mean(outside)), 1.0))


def background(image, mask):
    values = image[~mask]
    return float(np.median(values)) if values.size else float("nan")


def read_image(path):
    arr = tifffile.imread(path)
    if arr.ndim != 2 or arr.shape != (512, 512):
        raise ValueError(f"Expected 512-by-512 MIP: {path} shape={arr.shape}")
    return np.asarray(arr, dtype=np.float64)


def position_qc(image_root, layout, source):
    rows, effects, missing = [], [], []
    for well in range(1, 97):
        for pos in (1, 2):
            entry = {"well": well, "pos": pos, **layout[well]}
            imgs, masks = {}, {}
            for time, folder in TIME_DIR.items():
                stem = f"OC12_{time}__W{well:04d}__P{pos:04d}_channel"
                hp = image_root / folder / f"{stem}0.tif"
                pp = image_root / folder / f"{stem}1.tif"
                if not hp.exists() or not pp.exists():
                    missing.append(f"{well}:{pos}:{time}:" + ("Hoechst" if not hp.exists() else "PI"))
                    continue
                h, pi = read_image(hp), read_image(pp)
                imgs[time] = {"H": h, "PI": pi}
                masks[time] = segment_hoechst(h)
            if len(imgs) != 2:
                rows.append({**entry, "qc_status": "missing_image", "excluded": 1,
                             "exclusion_reason": "missing_image", "imagewise_bg_0h": "",
                             "imagewise_bg_72h": "", "common_union_bg": ""})
                continue

            m0, m72 = masks["0h"], masks["72h"]
            h0, h72 = imgs["0h"]["H"], imgs["72h"]["H"]
            p0, p72 = imgs["0h"]["PI"], imgs["72h"]["PI"]
            bg0, bg72 = background(p0, m0), background(p72, m72)
            union = m0 | m72
            bg0_union = background(p0, union)
            bg72_union = background(p72, union)
            bg_union = float(np.median(np.concatenate([p0[~union], p72[~union]]))) if np.any(~union) else float("nan")
            sat0 = float(np.mean(p0 >= 255.0))
            sat72 = float(np.mean(p72 >= 255.0))
            contrast0, contrast72 = mean_contrast(h0, m0), mean_contrast(h72, m72)
            y0, x0 = np.nonzero(m0); y1, x1 = np.nonzero(m72)
            shift = float(math.hypot(float(x1.mean() - x0.mean()), float(y1.mean() - y0.mean()))) if x0.size and x1.size else float("inf")
            pass_sat = max(sat0, sat72) < SATURATION_LIMIT
            pass_contrast = min(contrast0, contrast72) > CONTRAST_LIMIT
            pass_shift = shift < SHIFT_LIMIT
            reasons = [name for name, ok in (("pi_saturation", pass_sat), ("mask_contrast", pass_contrast), ("centroid_displacement", pass_shift)) if not ok]
            excluded = int(bool(reasons))

            area0, area72 = int(m0.sum()), int(m72.sum())
            area_valid = int(area0 > 0 and area72 > 0 and math.isfinite(bg0) and math.isfinite(bg72) and math.isfinite(bg_union))
            raw_dyn = float(np.sum(p72[m72]) - np.sum(p0[m0]))
            raw_fix = float(np.sum(p72[m0]) - np.sum(p0[m0]))
            dyn_imagewise = raw_dyn - bg72 * area72 + bg0 * area0
            fix_imagewise = raw_fix - bg72 * area0 + bg0 * area0
            dyn_union_frame = raw_dyn - bg72_union * area72 + bg0_union * area0
            fix_union_frame = raw_fix - bg72_union * area0 + bg0_union * area0
            dyn_union = raw_dyn - bg_union * (area72 - area0)
            fix_union = raw_fix
            src = source[(well, pos)]
            row = {
                **entry, "qc_status": "excluded" if excluded else "pass",
                "excluded": excluded, "exclusion_reason": ";".join(reasons),
                "channel0_mapping": "Hoechst", "channel1_mapping": "PI",
                "mask_area_0h_px": area0, "mask_area_72h_px": area72,
                "source_area0_px": int(float(src["area0"])), "source_area1_px": int(float(src["area1"])),
                "mask_area0_over_source": area0 / max(float(src["area0"]), 1.0),
                "mask_area72_over_source": area72 / max(float(src["area1"]), 1.0),
                "pi_saturation_0h": sat0, "pi_saturation_72h": sat72,
                "mask_contrast_0h": contrast0, "mask_contrast_72h": contrast72,
                "centroid_displacement_px": shift,
                "imagewise_bg_0h": bg0, "imagewise_bg_72h": bg72,
                "union_support_bg_0h": bg0_union, "union_support_bg_72h": bg72_union,
                "common_union_bg": bg_union,
                "source_effect_dynamic": float(src["s_dyn"]), "source_effect_fixed": float(src["s_fix"]),
                "effect_dynamic_imagewise_bg": dyn_imagewise, "effect_fixed_imagewise_bg": fix_imagewise,
                "effect_dynamic_common_union_bg": dyn_union, "effect_fixed_common_union_bg": fix_union,
                "area_valid": area_valid,
                "pass_saturation": int(pass_sat), "pass_mask_contrast": int(pass_contrast),
                "pass_centroid_displacement": int(pass_shift),
            }
            rows.append(row)
            for method, dyn, fix in (("imagewise_background", dyn_imagewise, fix_imagewise),
                                     ("per_frame_union_support", dyn_union_frame, fix_union_frame),
                                     ("common_union_background", dyn_union, fix_union)):
                effects.append({"background_method": method, "well": well, "pos": pos,
                                "substance": layout[well]["substance"],
                                "control": layout[well]["control"], "dose_nm": layout[well]["dose_nm"],
                                "area_valid": area_valid, "qc_pass": int(not excluded), "effect_dynamic": dyn, "effect_fixed": fix,
                                "source_effect_dynamic": float(src["s_dyn"]),
                                "source_effect_fixed": float(src["s_fix"])})
    return rows, effects, missing


def summaries(layout, qc_rows, effects, old_summary):
    qc = {(r["well"], r["pos"]): r for r in qc_rows}
    by_method = defaultdict(dict)
    for row in effects:
        if row["area_valid"]:
            by_method[row["background_method"]][(row["well"], row["pos"])] = row
    old = {(r["reference"], r["aggregation"]): int(r["substantive_reversals"])
           for r in old_summary if float(r["threshold_fraction"]) == 0.10}
    output, well_rows = [], []
    for method, good in by_method.items():
        valid_wells = sorted({w for w, _ in good})
        treated = [w for w in valid_wells if not layout[w]["control"]]
        valid_positions = len(good)
        for ref_name, allowed in REFERENCES.items():
            controls = [w for w in valid_wells if layout[w]["control"] in allowed]
            for aggregation in ("pooled_positions", "well_medians"):
                def vals(w, col):
                    return [good[(w, p)][col] for p in (1, 2) if (w, p) in good]
                if aggregation == "pooled_positions":
                    base_dyn = float(np.median([good[(w, p)]["effect_dynamic"] for w in controls for p in (1, 2) if (w, p) in good]))
                    base_fix = float(np.median([good[(w, p)]["effect_fixed"] for w in controls for p in (1, 2) if (w, p) in good]))
                else:
                    base_dyn = float(np.median([np.median(vals(w, "effect_dynamic")) for w in controls]))
                    base_fix = float(np.median([np.median(vals(w, "effect_fixed")) for w in controls]))
                ew = {}
                maxima = defaultdict(float)
                for w in treated:
                    d = float(np.median(vals(w, "effect_dynamic"))) - base_dyn
                    f = float(np.median(vals(w, "effect_fixed"))) - base_fix
                    ew[w] = (d, f)
                    maxima[layout[w]["substance"]] = max(maxima[layout[w]["substance"]], abs(d), abs(f))
                flips = 0
                for w, (d, f) in ew.items():
                    denom = maxima[layout[w]["substance"]]
                    flip = int(d * f < 0 and max(abs(d), abs(f)) >= REVERSAL_THRESHOLD * denom) if denom else 0
                    flips += flip
                    npos = len(vals(w, "effect_dynamic"))
                    well_rows.append({"background_method": method, "reference": ref_name,
                                      "aggregation": aggregation, "well": w,
                                      "substance": layout[w]["substance"], "dose_nm": layout[w]["dose_nm"],
                                      "n_qc_positions": npos, "effect_dynamic": d, "effect_fixed": f,
                                      "compound_max_abs_effect": denom, "substantive_reversal_10pct": flip})
                valid_keys = [(w, p) for w, p in good]
                ratios0 = [float(qc[(w, p)]["mask_area0_over_source"]) for w, p in valid_keys
                           if qc[(w, p)].get("mask_area0_over_source") not in (None, "")]
                ratios72 = [float(qc[(w, p)]["mask_area72_over_source"]) for w, p in valid_keys
                            if qc[(w, p)].get("mask_area72_over_source") not in (None, "")]
                qc_pass_positions = sum(int(qc[(w, p)].get("excluded", 1) == 0) for w, p in valid_keys)
                output.append({"background_method": method, "reference": ref_name,
                               "aggregation": aggregation, "threshold_fraction": REVERSAL_THRESHOLD,
                               "n_control_wells_evaluable": len(controls), "n_treated_wells_evaluable": len(treated),
                               "n_treated_wells_without_area_valid_positions": 88 - len(treated),
                               "n_area_valid_positions": valid_positions,
                               "n_qc_passing_area_valid_positions": qc_pass_positions,
                               "n_qc_failing_area_valid_positions": valid_positions - qc_pass_positions,
                               "median_rebuilt_to_archived_area_ratio_0h": float(np.median(ratios0)) if ratios0 else "",
                               "median_rebuilt_to_archived_area_ratio_72h": float(np.median(ratios72)) if ratios72 else "",
                               "substantive_reversals": flips,
                               "reversals_before_raw_qc": old.get((ref_name, aggregation), "")})
    return output, well_rows


def write_tsv(path, rows):
    if not rows:
        raise ValueError(f"No output rows for {path}")
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]), delimiter="\t")
        writer.writeheader(); writer.writerows(rows)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--image-root", type=Path, required=True)
    ap.add_argument("--layout", type=Path, required=True)
    ap.add_argument("--source-readouts", type=Path, required=True)
    ap.add_argument("--old-summary", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    layout, source = load_layout(args.layout), load_source_readouts(args.source_readouts)
    old_summary = list(csv.DictReader(args.old_summary.open(newline="", encoding="utf-8-sig"), delimiter="\t"))
    qc_rows, effects, missing = position_qc(args.image_root, layout, source)
    summary, well_rows = summaries(layout, qc_rows, effects, old_summary)
    write_tsv(args.out / "deathpro_raw_position_qc.tsv", qc_rows)
    write_tsv(args.out / "deathpro_raw_position_effects.tsv", effects)
    write_tsv(args.out / "deathpro_raw_well_effects.tsv", well_rows)
    write_tsv(args.out / "deathpro_raw_reversal_summary.tsv", summary)
    passed = sum(int(r.get("excluded", 1) == 0) for r in qc_rows)
    print(f"Positions: {len(qc_rows)}; QC passing: {passed}; excluded: {len(qc_rows)-passed}; missing image keys: {len(missing)}")
    print(f"Output summary rows: {len(summary)}; detailed well rows: {len(well_rows)}")
    for row in summary:
        print(row)
    if missing:
        print("MISSING", ";".join(missing))


if __name__ == "__main__":
    main()
