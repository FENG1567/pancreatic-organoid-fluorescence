#!/usr/bin/env python3
"""Code-mapped descriptive NV488 region audit for OrganoSeg2 case 149 wells."""
import argparse
import csv
from pathlib import Path

import numpy as np
import scipy.io as sio


WELLS = {
    "C02": {"dose_gy": 0, "condition": "0 Gy", "reporter": "NucView"},
    "C03": {"dose_gy": 1, "condition": "1 Gy", "reporter": "NucView"},
}
SELECTED_BF_FRAMES_1B = range(3, 9)
CASE149_DAYS = (2, None, 5, 6, 7, 8, 9, 12, 14)


def matlab_string(v):
    if isinstance(v, bytes):
        return v.decode("utf-8", errors="replace")
    if isinstance(v, np.ndarray):
        if v.dtype.kind in "US":
            return "".join(str(x) for x in v.ravel())
        if v.size == 1:
            return matlab_string(v.item())
    return str(v)


def image_array(v):
    return np.asarray(v)


def mask_from_cc(cc, shape):
    """Restore MATLAB 1-based column-major PixelIdxList to a 2D mask."""
    pixels_by_object = np.atleast_1d(cc.PixelIdxList)
    flat = np.zeros(int(shape[0]) * int(shape[1]), dtype=bool)
    for pixels in pixels_by_object:
        idx = np.asarray(pixels, dtype=np.int64).ravel() - 1
        if idx.size:
            if idx.min() < 0 or idx.max() >= flat.size:
                raise ValueError("PixelIdxList index outside image grid")
            flat[idx] = True
    return flat.reshape(tuple(shape), order="F")


def write_tsv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), delimiter="\t")
        w.writeheader()
        w.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    qa_rows = []
    for well, info in WELLS.items():
        p = args.data_dir / f"BCO149_{well}_Fluorescence_4.mat"
        h = sio.loadmat(p, squeeze_me=True, struct_as_record=False)["hiddenProps"]
        fluor = np.atleast_1d(h.f_displayBulkI)
        cc = np.atleast_1d(h.bf_cc)
        matches = np.atleast_1d(h.f_matchingBF).astype(int)
        f_names = np.atleast_1d(h.f_filename)
        bf_names = np.atleast_1d(h.bf_filename)
        resize = np.atleast_1d(h.bf_resize).astype(float)
        if len(cc) != 10 or len(fluor) != 30 or len(matches) != 30:
            raise ValueError(f"Unexpected image counts for {well}: BF={len(cc)}, fluor={len(fluor)}")
        if not np.all(resize == 1):
            raise ValueError(f"Unexpected BF resize in {well}: {resize}")
        shape = image_array(fluor[0]).shape
        if shape != (1536, 2048):
            raise ValueError(f"Unexpected source image dimensions for {well}: {shape}")

        baseline_masks = [
            (1, "first_acquired_frame_1_not_pretreatment", mask_from_cc(cc[0], shape)),
            (3, "earliest_code_selected_day_6_frame_3", mask_from_cc(cc[2], shape)),
        ]
        for bf_frame_1b in SELECTED_BF_FRAMES_1B:
            # The public MATLAB code selects the second fluorescence image in
            # each three-image group: 1-based index 2 + (BF index - 1) * 3.
            fluor_frame_1b = 2 + (bf_frame_1b - 1) * 3
            fluor_i = fluor_frame_1b - 1
            if matches[fluor_i] != bf_frame_1b:
                raise ValueError(f"f_matchingBF mismatch for {well}, BF {bf_frame_1b}")
            img = image_array(fluor[fluor_i])
            current_mask = mask_from_cc(cc[bf_frame_1b - 1], shape)
            if img.shape != current_mask.shape or any(mask.shape != img.shape for _, _, mask in baseline_masks):
                raise ValueError(f"Image/mask shape mismatch for {well}, BF {bf_frame_1b}")
            # The 9-value day sequence is indexed by BF index + 1 in the
            # MATLAB figure code; BF frames 3..8 map to days 6,7,8,9,12,14.
            day = CASE149_DAYS[bf_frame_1b]
            in_dynamic = img[current_mask]
            outside_current = img[~current_mask]
            selected_name = matlab_string(f_names[fluor_i])
            for baseline_frame_1b, baseline_method, baseline_mask in baseline_masks:
                in_fixed = img[baseline_mask]
                fixed_sum = float(np.sum(in_fixed, dtype=np.float64))
                dynamic_sum = float(np.sum(in_dynamic, dtype=np.float64))
                rows.append({
                    "well": well,
                    "case": "149",
                    "condition_from_figure_code": info["condition"],
                    "dose_gy_from_figure_code": info["dose_gy"],
                    "reporter_from_figure_code": info["reporter"],
                    "culture_day_from_figure_code": day,
                    "baseline_mask_method": baseline_method,
                    "baseline_bf_frame_1based": baseline_frame_1b,
                    "bf_frame_1based": bf_frame_1b,
                    "fluorescence_frame_1based": fluor_frame_1b,
                    "fluorescence_match_bf_frame": int(matches[fluor_i]),
                    "selected_f_filename": selected_name,
                    "image_height": int(img.shape[0]),
                    "image_width": int(img.shape[1]),
                    "image_dtype": str(img.dtype),
                    "baseline_mask_area_px": int(baseline_mask.sum()),
                    "current_mask_area_px": int(current_mask.sum()),
                    "baseline_mask_NV488_sum_display_units": fixed_sum,
                    "current_mask_NV488_sum_display_units": dynamic_sum,
                    "baseline_mask_NV488_mean": float(np.mean(in_fixed)),
                    "current_mask_NV488_mean": float(np.mean(in_dynamic)),
                    "baseline_mask_NV488_p95": float(np.percentile(in_fixed, 95)),
                    "current_mask_NV488_p95": float(np.percentile(in_dynamic, 95)),
                    "outside_current_mask_mean": float(np.mean(outside_current)),
                    "dynamic_minus_fixed_sum": dynamic_sum - fixed_sum,
                    "dynamic_over_fixed_sum": dynamic_sum / fixed_sum if fixed_sum else "",
                })
            qa_rows.append({
                "well": well,
                "bf_frame_1based": bf_frame_1b,
                "fluorescence_frame_1based": fluor_frame_1b,
                "match_bf_frame": int(matches[fluor_i]),
                "filename_suffix_d1": int(selected_name.endswith("d1.TIF")),
                "image_shape_matches_masks": int(all(img.shape == mask.shape for _, _, mask in baseline_masks)
                                                   and img.shape == current_mask.shape),
                "bf_resize_is_1": int(np.all(resize == 1)),
                "first_acquired_frame1_area_px": int(baseline_masks[0][2].sum()),
                "earliest_code_day6_frame3_area_px": int(baseline_masks[1][2].sum()),
                "current_area_px": int(current_mask.sum()),
            })

    write_tsv(args.out_dir / "oseg2_pixel_region_check.tsv", rows)
    write_tsv(args.out_dir / "oseg2_pixel_mapping_qc.tsv", qa_rows)
    for r in rows:
        print(f"{r['well']} {r['condition_from_figure_code']} day {r['culture_day_from_figure_code']} "
              f"baseline={r['baseline_mask_method']}: "
              f"fixed={r['baseline_mask_NV488_sum_display_units']:.0f}; "
              f"dynamic={r['current_mask_NV488_sum_display_units']:.0f}; "
              f"ratio={r['dynamic_over_fixed_sum']:.4f}")


if __name__ == "__main__":
    main()
