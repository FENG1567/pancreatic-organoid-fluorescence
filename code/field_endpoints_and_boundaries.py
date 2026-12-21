"""Rebuild paired field endpoints and the dose-by-contour interval family."""

import argparse
import csv
from collections import defaultdict
from pathlib import Path

import numpy as np


DOSES = (0, 3, 10, 30, 100, 300, 1000)
BOUNDARIES = (-2, 0, 2, 4)
N_FIELDS = 6
DRAWS = 10_000
SEED = 20261202


def read_tsv(path):
    with path.open(newline="", encoding="utf-8-sig") as handle:
        return list(csv.DictReader(handle, delimiter="\t"))


def write_tsv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]), delimiter="\t")
        writer.writeheader()
        writer.writerows(rows)


def prepare_fields(path):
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
        signals = np.array([[float(r[k]) for k in ("s_dyn", "s_fixR")] for r in rows])
        if not np.isfinite(signals).all():
            raise ValueError(f"Missing signal in XY {field}")
        change = signals - signals[0]
        auc = np.sum((change[1:] + change[:-1]) * np.diff(hours)[:, None] / 2, axis=0)
        output.append(
            {
                "xy": field, "dose": dose,
                "auc_dynamic": auc[0], "auc_fixed": auc[1],
                "auc_delta": auc[1] - auc[0],
                "endpoint_dynamic": change[-1, 0], "endpoint_fixed": change[-1, 1],
                "endpoint_delta": change[-1, 1] - change[-1, 0],
            }
        )
    if len(output) != len(DOSES) * N_FIELDS:
        raise ValueError(f"Unexpected field count: {len(output)}")
    return output


def joint_contrasts(values, draw_indices):
    """Rows are doses, columns are fields, last axis contains paired outcomes."""
    observed = np.median(values, axis=1)
    point = observed[1:] - observed[0]
    drawn = np.array([values[i, draw_indices[i]] for i in range(len(DOSES))])
    boot_medians = np.median(drawn, axis=2)
    boot = boot_medians[1:] - boot_medians[0]
    return point, boot


def summarize_family(point, boot):
    pct = np.quantile(boot, [0.025, 0.975], axis=1)
    scale = np.std(boot, axis=1, ddof=1)
    if np.any(scale == 0):
        raise ValueError("Zero bootstrap variability in a tested contrast")
    recentered = (boot - point[:, None, :]) / scale[:, None, :]
    q = np.quantile(np.max(np.abs(recentered), axis=(0, 2)), 0.95)
    return pct[0], pct[1], point - q * scale, point + q * scale


def boundary_values(path, fields_by_dose):
    values = {}
    for row in read_tsv(path):
        key = (int(row["dose"]), int(row["xy"]), int(row["boundary_px"]))
        if key in values:
            raise ValueError(f"Duplicate boundary record: {key}")
        values[key] = float(row["delta_auc"]) / 1000
    expected = {
        (dose, row["xy"], radius)
        for dose, group in zip(DOSES, fields_by_dose)
        for row in group
        for radius in BOUNDARIES
    }
    if set(values) != expected:
        raise ValueError("Boundary records and trajectory-field coverage differ")
    out = np.array([
        [[values[dose, row["xy"], radius] for radius in BOUNDARIES] for row in group]
        for dose, group in zip(DOSES, fields_by_dose)
    ])
    if not np.isfinite(out).all():
        raise ValueError("Nonfinite boundary result")
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trajectories", type=Path, required=True)
    parser.add_argument("--boundary-fields", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    fields = prepare_fields(args.trajectories)
    groups = [[row for row in fields if row["dose"] == dose] for dose in DOSES]
    if any(len(group) != N_FIELDS for group in groups):
        raise ValueError("Expected six complete fields at each dose")
    base = [[row["auc_delta"] for row in group] for group in groups]
    by_boundary = boundary_values(args.boundary_fields, groups)
    np.testing.assert_allclose(by_boundary[:, :, BOUNDARIES.index(0)], base,
                               rtol=1e-10, atol=1e-5)
    rng = np.random.default_rng(SEED)
    indices = rng.integers(N_FIELDS, size=(len(DOSES), DRAWS, N_FIELDS))
    point, draws = joint_contrasts(by_boundary, indices)
    intervals = summarize_family(point, draws)
    columns = ("pointwise_low", "pointwise_high", "simultaneous_low", "simultaneous_high")
    rows = [
        {"dose_nm": dose, "boundary_px": radius, "did_fixed_minus_dynamic": point[i, j],
         **dict(zip(columns, (array[i, j] for array in intervals), strict=True))}
        for i, dose in enumerate(DOSES[1:])
        for j, radius in enumerate(BOUNDARIES)
    ]
    args.out.mkdir(parents=True, exist_ok=True)
    write_tsv(args.out / "field_endpoints.tsv", fields)
    write_tsv(args.out / "boundary_joint_intervals.tsv", rows)


if __name__ == "__main__":
    main()
