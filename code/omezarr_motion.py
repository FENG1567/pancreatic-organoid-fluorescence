#!/usr/bin/env python3
"""Reproduce the projected geometry of all nonzero labels in the lumen array (Figure 6B)."""

import argparse
import csv
from pathlib import Path

import numpy as np
import zarr


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lumen-array", type=Path, required=True,
                        help="Path to deconv.ome.zarr/labels/lumen/0 in 001-small")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    volume = zarr.open_array(str(args.lumen_array), mode="r")
    if volume.shape != (50, 76, 389, 610):
        raise ValueError(f"Unexpected label-array shape for 001-small level 0: {volume.shape}")
    baseline = np.any(volume[0] > 0, axis=0)
    baseline_area = int(baseline.sum())
    args.out.mkdir(parents=True, exist_ok=True)
    with (args.out / "omezarr_motion.tsv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream, delimiter="\t")
        writer.writerow(["t", "area", "r0_area", "overlap", "iou", "frac_R0_kept", "frac_M_outside"])
        for frame in range(volume.shape[0]):
            current = np.any(volume[frame] > 0, axis=0)
            area = int(current.sum())
            overlap = int(np.count_nonzero(current & baseline))
            union = area + baseline_area - overlap
            writer.writerow([frame, area, baseline_area, overlap, overlap / union if union else 0.0,
                             overlap / baseline_area if baseline_area else 0.0,
                             1.0 - overlap / area if area else 0.0])


if __name__ == "__main__":
    main()
