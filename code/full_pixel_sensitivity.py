"""Recalculate background and brightfield-translation sensitivity on all fields."""

import argparse
import zlib
from collections import defaultdict
from pathlib import Path

import numpy as np
import tifffile
from scipy import fft, ndimage

from github_release_raw_image_support import (
    DOSES,
    DRAWS,
    N_FIELDS,
    SEED,
    joint_contrasts,
    prepare_fields,
    read_source_manifest,
    summarize_family,
    write_tsv,
)


METHODS = ("surface20", "surface10", "surface30", "scalar_farfield30")
IMAGE_SHAPE = (19, 1022, 1024)
TRANSLATION = "surface20_bf_shift"


def source_files(raw_dir, manifest, fields):
    by_name = read_source_manifest(manifest)
    result = {}
    checks = []
    for field in fields:
        xy = field["xy"]
        stem = f"20210518_U049MIS002_XY{xy:03d}_Z3"
        files = [raw_dir / f"{stem}_{suffix}.tif" for suffix in ("C3", "C1_labeled", "C1")]
        for file in files:
            expected = by_name.get(file.name)
            if expected is None:
                raise ValueError(f"No source ZIP manifest entry: {file.name}")
            crc = 0
            with file.open("rb") as handle:
                for block in iter(lambda: handle.read(8 << 20), b""):
                    crc = zlib.crc32(block, crc)
            if crc != int(expected["crc"]) or file.stat().st_size != int(expected["usize"]):
                raise ValueError(f"Mismatch with source ZIP for {file.name}")
            checks.append({"file": file.name, "size_bytes": file.stat().st_size, "zip_crc32": crc})
        result[xy] = files
    return result, checks


def background_surface(frame, dist, margin):
    height, width = frame.shape
    block = 32
    ny, nx = height // block + 1, width // block + 1
    grid = np.full((ny, nx), np.nan)
    eligible = dist > margin
    for iy in range(ny):
        y = slice(iy * block, (iy + 1) * block)
        for ix in range(nx):
            x = slice(ix * block, (ix + 1) * block)
            sel = eligible[y, x]
            if sel.sum() >= 32:
                grid[iy, ix] = np.median(frame[y, x][sel])
    median = float(np.nanmedian(grid))
    if not np.isfinite(median):
        raise ValueError(f"No eligible background blocks at margin {margin}")
    filled = ndimage.median_filter(np.where(np.isnan(grid), median, grid), size=3, mode="nearest")
    surface = ndimage.zoom(filled, (height / ny, width / nx), order=1, mode="nearest")[:height, :width]
    if surface.shape == frame.shape:
        return surface
    padded = np.full(frame.shape, median)
    padded[:surface.shape[0], :surface.shape[1]] = surface
    return padded


def tile_spectra(frame):
    """Use only brightfield texture. Tiles are fixed across all times and groups."""
    tiles = []
    for y in (24, 526):
        for x in (24, 526):
            tile = frame[y:y + 448:2, x:x + 448:2].astype(np.float32)
            tile -= ndimage.gaussian_filter(tile, 4)
            window = np.outer(np.hanning(tile.shape[0]), np.hanning(tile.shape[1]))
            tiles.append(fft.rfft2(tile * window))
    return tiles


def tile_displacement(base, curr):
    product = curr * np.conj(base)
    cross = product / np.maximum(abs(product), 1e-12)
    corr = fft.fftshift(fft.irfft2(cross))
    peak_idx = np.array(np.unravel_index(np.argmax(corr), corr.shape))
    peak = corr[tuple(peak_idx)]
    # Ignore immediate neighbours when judging peak uniqueness.
    y, x = peak_idx
    corr[max(y-2, 0):y+3, max(x-2, 0):x+3] = -np.inf
    runner_up = max(np.max(corr), 1e-12)
    displacement = 2 * (peak_idx - np.array(corr.shape) // 2)
    return displacement, float(peak / runner_up)


def field_displacement(base, frame):
    pairs = [tile_displacement(b, c) for b, c in zip(base, tile_spectra(frame))]
    candidates = np.array([shift for shift, ratio in pairs
                           if ratio >= 1.25 and np.linalg.norm(shift, ord=np.inf) <= 64])
    if len(candidates) < 3:
        return (0, 0), int(len(candidates)), 0
    center = np.median(candidates, axis=0)
    within = candidates[np.max(abs(candidates - center), axis=1) <= 4]
    if len(within) < 3:
        return (0, 0), int(len(candidates)), int(len(within))
    return tuple(np.rint(np.median(within, axis=0)).astype(int)), int(len(candidates)), int(len(within))


def measure(files, field):
    pi, labels, bf = [tifffile.imread(file) for file in files]
    if any(data.shape != IMAGE_SHAPE for data in (pi, labels, bf)):
        raise ValueError(f"Unexpected stack dimensions for XY {field['xy']}")
    base_mask = labels[0] > 0
    base_fft = tile_spectra(bf[0])
    curves = defaultdict(list)
    alignment = []
    for t, frame in enumerate(pi.astype(np.float64)):
        mask = labels[t] > 0
        dist = ndimage.distance_transform_edt(~mask)
        corrected = {
            "surface20": frame - background_surface(frame, dist, 20),
            "surface10": frame - background_surface(frame, dist, 10),
            "surface30": frame - background_surface(frame, dist, 30),
            "scalar_farfield30": frame - float(np.median(frame[dist > 30])),
        }
        for name, signal in corrected.items():
            curves[name].append((signal[mask].sum() / 1000, signal[base_mask].sum() / 1000))
        shift, candidate_count, consensus_count = field_displacement(base_fft, bf[t]) if t else ((0, 0), 4, 4)
        shifted = ndimage.shift(base_mask, shift, order=0, mode="constant", cval=0, prefilter=False)
        signal = corrected["surface20"]
        curves[TRANSLATION].append((curves["surface20"][-1][0], signal[shifted].sum() / 1000))
        alignment.append({
            "xy": field["xy"], "dose_nm": field["dose"], "frame": t,
            "dy_applied_px": shift[0], "dx_applied_px": shift[1],
            "tiles_passing_peak_and_shift": candidate_count, "tiles_in_consensus": consensus_count,
            "accepted_translation": int(consensus_count >= 3),
            "retained_fraction_of_baseline_pixels": shifted.sum() / base_mask.sum(),
        })
    results = []
    for name, observations in curves.items():
        observations = np.asarray(observations)
        changes = observations - observations[0]
        auc = np.sum(2 * (changes[1:] + changes[:-1]), axis=0)
        results.append({
            "xy": field["xy"], "dose_nm": field["dose"], "method": name,
            "auc_dynamic": auc[0], "auc_fixed": auc[1], "auc_fixed_minus_dynamic": auc[1] - auc[0],
        })
    check = results[0]
    np.testing.assert_allclose([check["auc_dynamic"], check["auc_fixed"]],
                               [field["auc_dynamic"], field["auc_fixed"]], rtol=1e-10, atol=1e-6)
    return results, alignment


def summarize(rows):
    by_field = {(r["xy"], r["method"]): r["auc_fixed_minus_dynamic"] for r in rows}
    groups = [sorted({r["xy"] for r in rows if r["dose_nm"] == dose}) for dose in DOSES]
    methods = (*METHODS, TRANSLATION)
    values = np.array([[[by_field[xy, name] for name in methods] for xy in group] for group in groups])
    indices = np.random.default_rng(SEED).integers(N_FIELDS, size=(len(DOSES), DRAWS, N_FIELDS))
    point, boot = joint_contrasts(values, indices)
    lower, upper, joint_low, joint_high = summarize_family(point[:, :4], boot[:, :, :4])
    shifted_lo, shifted_hi = np.quantile(boot[:, :, 4], [0.025, 0.975], axis=1)
    return [
        {"dose_nm": dose, "method": name, "did_fixed_minus_dynamic": point[i, j],
         "pointwise_low": lower[i, j] if j < 4 else shifted_lo[i],
         "pointwise_high": upper[i, j] if j < 4 else shifted_hi[i],
         "simultaneous_background_low": joint_low[i, j] if j < 4 else "",
         "simultaneous_background_high": joint_high[i, j] if j < 4 else ""}
        for i, dose in enumerate(DOSES[1:])
        for j, name in enumerate(methods)
    ]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("raw", "manifest", "trajectory", "output"):
        parser.add_argument(f"--{arg}", type=Path, required=True)
    args = parser.parse_args()
    fields = prepare_fields(args.trajectory)
    files, checks = source_files(args.raw, args.manifest, fields)
    args.output.mkdir(parents=True, exist_ok=True)
    write_tsv(args.output / "source_crc.tsv", checks)
    print(f"SOURCE CRC and size matched: {len(checks)} TIFFs", flush=True)
    results, alignment = [], []
    for field in fields:
        field_result, field_alignment = measure(files[field["xy"]], field)
        results.extend(field_result)
        alignment.extend(field_alignment)
    write_tsv(args.output / "field_sensitivity.tsv", results)
    write_tsv(args.output / "brightfield_translation_qc.tsv", alignment)
    write_tsv(args.output / "group_sensitivity.tsv", summarize(results))


if __name__ == "__main__":
    main()
