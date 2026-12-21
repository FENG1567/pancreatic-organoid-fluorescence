"""Small shared helpers for the optional raw-image sensitivity analysis."""

import csv
from collections import defaultdict

import numpy as np


DOSES = (0, 3, 10, 30, 100, 300, 1000)
N_FIELDS = 6
DRAWS = 10_000
SEED = 20261202


def read_tsv(path):
    with path.open(newline="", encoding="utf-8-sig") as handle:
        return list(csv.DictReader(handle, delimiter="\t"))


def read_source_manifest(path):
    """Normalize ZIP-member manifests and the public source CRC TSV schema."""
    rows = read_tsv(path)
    if not rows:
        raise ValueError(f"Source manifest is empty: {path}")
    columns = set(rows[0])
    if {"name", "crc", "usize"}.issubset(columns):
        name_key, crc_key, size_key = "name", "crc", "usize"
    elif {"file", "zip_crc32", "size_bytes"}.issubset(columns):
        name_key, crc_key, size_key = "file", "zip_crc32", "size_bytes"
    else:
        raise ValueError(
            "Source manifest must contain name/crc/usize or "
            "file/zip_crc32/size_bytes columns"
        )

    by_name = {}
    for row in rows:
        name = row[name_key]
        if not name.lower().endswith(".tif"):
            continue
        basename = name.rsplit("/", 1)[-1].rsplit("\\", 1)[-1]
        if basename in by_name:
            raise ValueError(f"Duplicate source manifest entry: {basename}")
        by_name[basename] = {"crc": row[crc_key], "usize": row[size_key]}
    if not by_name:
        raise ValueError("Source manifest has no TIFF entries")
    return by_name


def write_tsv(path, rows):
    rows = list(rows)
    if not rows:
        raise ValueError(f"Refusing to write an empty table: {path}")
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]), delimiter="\t")
        writer.writeheader()
        writer.writerows(rows)


def prepare_fields(path):
    """Validate 42 fields x 19 frames and compute AUC reference values."""
    by_field = defaultdict(dict)
    for row in read_tsv(path):
        field, frame = int(row["xy"]), int(row["t"])
        if frame in by_field[field]:
            raise ValueError(f"Duplicate field/frame: {field}, {frame}")
        by_field[field][frame] = row

    output = []
    for field, frames in sorted(by_field.items()):
        if sorted(frames) != list(range(19)):
            raise ValueError(f"Incomplete trajectory for XY {field}")
        rows = [frames[i] for i in range(19)]
        dose = int(rows[0]["dose"])
        if {int(row["dose"]) for row in rows} != {dose}:
            raise ValueError(f"Inconsistent dose for XY {field}")
        hours = np.array([float(row["hour"]) for row in rows])
        np.testing.assert_array_equal(hours, np.arange(0, 73, 4))
        signals = np.array([[float(row[key]) for key in ("s_dyn", "s_fixR")] for row in rows])
        if not np.isfinite(signals).all():
            raise ValueError(f"Missing signal in XY {field}")
        changes = signals - signals[0]
        auc = np.sum((changes[1:] + changes[:-1]) * np.diff(hours)[:, None] / 2, axis=0)
        output.append({
            "xy": field,
            "dose": dose,
            "auc_dynamic": auc[0],
            "auc_fixed": auc[1],
            "auc_delta": auc[1] - auc[0],
            "endpoint_dynamic": changes[-1, 0],
            "endpoint_fixed": changes[-1, 1],
            "endpoint_delta": changes[-1, 1] - changes[-1, 0],
        })
    if len(output) != len(DOSES) * N_FIELDS:
        raise ValueError(f"Unexpected field count: {len(output)}")
    return output


def joint_contrasts(values, draw_indices):
    """Rows are doses, columns are fields, and the final axis is outcomes."""
    observed = np.median(values, axis=1)
    point = observed[1:] - observed[0]
    drawn = np.array([values[i, draw_indices[i]] for i in range(len(DOSES))])
    boot_medians = np.median(drawn, axis=2)
    return point, boot_medians[1:] - boot_medians[0]


def summarize_family(point, boot):
    """Return pointwise percentile and simultaneous max-|t| intervals."""
    pct = np.quantile(boot, [0.025, 0.975], axis=1)
    scale = np.std(boot, axis=1, ddof=1)
    if np.any(scale == 0):
        raise ValueError("Zero bootstrap variability in a tested contrast")
    recentered = (boot - point[:, None, :]) / scale[:, None, :]
    quantile = np.quantile(np.max(np.abs(recentered), axis=(0, 2)), 0.95)
    return pct[0], pct[1], point - quantile * scale, point + quantile * scale
