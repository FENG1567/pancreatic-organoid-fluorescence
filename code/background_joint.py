#!/usr/bin/env python3
"""Use matched field draws to compare archived and fixed-support backgrounds."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np


def keyed(support: Path, filename: str) -> dict[int, dict[str, str]]:
    with (support / filename).open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream, delimiter="\t"))
    assert len(rows) == 42 and len({row["xy"] for row in rows}) == 42, filename
    return {int(row["xy"]): row for row in rows}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--source",
        type=Path,
        required=True,
        help="directory containing field_endpoints.tsv and field_fixed_union_effects.tsv",
    )
    parser.add_argument("--out", type=Path, required=True, help="directory for background_joint_intervals.tsv")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    old = keyed(args.source, "field_endpoints.tsv")
    new = keyed(args.source, "field_fixed_union_effects.tsv")
    assert old.keys() == new.keys()
    doses = sorted({int(float(row["dose"])) for row in old.values()})
    keys = [
        ("current_mask", "auc", old, "auc_delta"),
        ("current_mask", "endpoint", old, "endpoint_delta"),
        ("fixed_union", "auc", new, "auc_censored_minus_entering"),
        ("fixed_union", "endpoint", new, "endpoint_censored_minus_entering"),
    ]
    assert all(int(float(old[i]["dose"])) == int(new[i]["dose_nm"]) for i in old)
    ids = [[i for i in sorted(old) if int(float(old[i]["dose"])) == dose] for dose in doses]
    assert all(len(group) == 6 for group in ids)
    array = np.array(
        [[[float(source[i][column]) for i in group] for group in ids]
         for _, _, source, column in keys]
    )
    draw = np.random.default_rng(20261210).integers(0, 6, size=(10000, 7, 6))
    med = np.median(array, axis=2)
    boot_med = np.median(array[:, np.arange(7)[None, :, None], draw], axis=-1)
    effect = med[:, 1:] - med[:, :1]
    boot = boot_med[:, :, 1:] - boot_med[:, :, :1]
    sd = boot.std(axis=1, ddof=1)
    sim = np.quantile(np.abs((boot - effect[:, None, :]) / sd[:, None, :]).max(axis=(0, 2)), 0.95)
    low, high = np.quantile(boot, (0.025, 0.975), axis=1)
    rows = []
    for i, (method, family, _, _) in enumerate(keys):
        for j, dose in enumerate(doses[1:]):
            half = sim * sd[i, j]
            rows.append(
                dict(
                    background=method,
                    family=family,
                    dose_nm=dose,
                    did=effect[i, j],
                    pointwise_low=low[i, j],
                    pointwise_high=high[i, j],
                    simultaneous_24_low=effect[i, j] - half,
                    simultaneous_24_high=effect[i, j] + half,
                )
            )
    with (args.out / "background_joint_intervals.tsv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, list(rows[0]), delimiter="\t", lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
