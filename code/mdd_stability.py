#!/usr/bin/env python3
"""Field-level descriptive bootstrap for paired dynamic/fixed MDD calls.

Resamples six fields with replacement within each dose group. Within each draw,
the vehicle field indices are shared across doses, backgrounds, and readouts;
treated indices are shared across backgrounds and paired readouts for each dose.
The resulting frequencies describe this conditional field bootstrap only. They
are not power, probabilities of an effect, or well-level inference.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import math
import random
import statistics
from collections import Counter, defaultdict
from pathlib import Path


METHODS = ("surface20", "surface10", "surface30", "scalar_farfield30")
ALL_METHODS = METHODS + ("surface20_bf_shift",)
READOUTS = (("dynamic", "auc_dynamic"), ("fixed", "auc_fixed"))
MDD_CONSTANT = 1.959964 + 0.841621
DOSES_EXPECTED = (0, 3, 10, 30, 100, 300, 1000)
EXPECTED_FIELDS = 42


def read_tsv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle, delimiter="\t"))


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def dose_label(value: float) -> str:
    return str(int(value)) if value.is_integer() else format(value, ".12g")


def mdd(values: list[float]) -> float:
    return MDD_CONSTANT * statistics.stdev(values) * math.sqrt(2.0 / len(values))


def call(effect: float, threshold: float) -> bool:
    return abs(effect) > threshold


def margin(effect: float, threshold: float) -> float | str:
    if threshold == 0:
        return "inf" if effect != 0 else "NA"
    return abs(effect) / threshold


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--legacy", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--draws", type=int, default=10_000)
    parser.add_argument("--seed", type=int, default=20_261_202)
    args = parser.parse_args()
    if args.draws <= 0:
        raise SystemExit("draws must be positive")

    rows = read_tsv(args.input)
    required = {"xy", "dose_nm", "method", "auc_dynamic", "auc_fixed"}
    if not rows or not required.issubset(rows[0]):
        raise SystemExit(f"input missing required columns: {sorted(required)}")

    raw_keys: set[tuple[str, int, str]] = set()
    all_fields: set[str] = set()
    dose_fields: dict[int, set[str]] = defaultdict(set)
    grouped: dict[tuple[int, str], dict[str, dict[str, float]]] = defaultdict(dict)
    for row in rows:
        xy = str(int(float(row["xy"])))
        dose = int(float(row["dose_nm"]))
        method = row["method"]
        if method not in ALL_METHODS:
            raise SystemExit(f"unexpected method {method!r}")
        key = (xy, dose, method)
        if key in raw_keys:
            raise SystemExit(f"duplicate source record for xy/dose/method={key}")
        raw_keys.add(key)
        all_fields.add(xy)
        dose_fields[dose].add(xy)
        if method in METHODS:
            grouped[(dose, method)][xy] = {
                "dynamic": float(row["auc_dynamic"]),
                "fixed": float(row["auc_fixed"]),
            }

    doses = tuple(sorted(dose_fields))
    if doses != DOSES_EXPECTED:
        raise SystemExit(f"dose groups {doses} != expected {DOSES_EXPECTED}")
    if len(all_fields) != EXPECTED_FIELDS:
        raise SystemExit(f"expected exactly {EXPECTED_FIELDS} included fields; found {len(all_fields)}")
    if any(len(dose_fields[dose]) != 6 for dose in doses):
        raise SystemExit(f"each dose must contain six fields: {dict(dose_fields)}")

    canonical_xy = {
        dose: sorted(grouped[(dose, "surface20")], key=int) for dose in doses
    }
    for dose in doses:
        for method in METHODS:
            xy = sorted(grouped[(dose, method)], key=int)
            if xy != canonical_xy[dose] or len(xy) != 6:
                raise SystemExit(f"incomplete/misaligned fields for dose={dose}, method={method}")
    for dose in doses:
        for method in ALL_METHODS:
            if len([key for key in raw_keys if key[1] == dose and key[2] == method]) != 6:
                raise SystemExit(f"source row count is not six for dose={dose}, method={method}")

    legacy_rows = read_tsv(args.legacy)
    legacy: dict[tuple[str, float], dict[str, str]] = {}
    for row in legacy_rows:
        if {"readout", "dose", "n", "effect", "mdd", "hit_effect_gt_mdd"}.issubset(row):
            legacy[(row["readout"], float(row["dose"]))] = row
    for dose in doses[1:]:
        for readout in ("A1_dyn", "A3_fixR"):
            if (readout, float(dose)) not in legacy:
                raise SystemExit(f"archived screening metric missing {readout} dose {dose}")

    n = 6
    rng = random.Random(args.seed)
    vehicle_draws = [[rng.randrange(n) for _ in range(n)] for _ in range(args.draws)]
    treated_draws = {
        dose: [[rng.randrange(n) for _ in range(n)] for _ in range(args.draws)]
        for dose in doses[1:]
    }

    output_rows: list[dict[str, object]] = []
    for dose in doses[1:]:
        treated_xy = canonical_xy[dose]
        vehicle_xy = canonical_xy[0]
        category_counts: Counter[str] = Counter()
        zero_sd = Counter()
        for draw_index in range(args.draws):
            vehicle_indices = vehicle_draws[draw_index]
            treated_indices = treated_draws[dose][draw_index]
            hits: dict[tuple[str, str], bool] = {}
            for method in METHODS:
                for readout, _ in READOUTS:
                    vehicle_values = [
                        grouped[(0, method)][vehicle_xy[index]][readout]
                        for index in vehicle_indices
                    ]
                    treated_values = [
                        grouped[(dose, method)][treated_xy[index]][readout]
                        for index in treated_indices
                    ]
                    spread = statistics.stdev(treated_values)
                    if spread == 0:
                        zero_sd[(method, readout)] += 1
                    effect = statistics.median(treated_values) - statistics.median(vehicle_values)
                    threshold = MDD_CONSTANT * spread * math.sqrt(2.0 / n)
                    hits[(method, readout)] = call(effect, threshold)
                dynamic_hit = hits[(method, "dynamic")]
                fixed_hit = hits[(method, "fixed")]
                category = (
                    "both" if dynamic_hit and fixed_hit else
                    "dynamic_only" if dynamic_hit else
                    "fixed_only" if fixed_hit else
                    "none"
                )
                category_counts[(method, category)] += 1

        for method in METHODS:
            record: dict[str, object] = {
                "dose_nm": dose,
                "background_method": method,
                "included_fields_total": EXPECTED_FIELDS,
                "vehicle_fields": n,
                "treated_fields": n,
                "bootstrap_draws": args.draws,
                "bootstrap_seed": args.seed,
                "mdd_multiplier": format(MDD_CONSTANT, ".6f"),
                "strict_call_rule": "abs(median_treated-median_vehicle)>MDD",
                "frequency_interpretation": "descriptive conditional on field bootstrap; not power/probability or well inference",
            }
            observed_hits: dict[str, bool] = {}
            observed_effects: dict[str, float] = {}
            observed_mdds: dict[str, float] = {}
            for readout, source_column in READOUTS:
                vehicle_values = [grouped[(0, method)][xy][readout] for xy in vehicle_xy]
                treated_values = [grouped[(dose, method)][xy][readout] for xy in treated_xy]
                effect = statistics.median(treated_values) - statistics.median(vehicle_values)
                threshold = mdd(treated_values)
                treated_sd = statistics.stdev(treated_values)
                hit = call(effect, threshold)
                observed_hits[readout] = hit
                observed_effects[readout] = effect
                observed_mdds[readout] = threshold
                record[f"{readout}_observed_effect"] = effect
                record[f"{readout}_treated_sd"] = treated_sd
                record[f"{readout}_MDD"] = threshold
                record[f"{readout}_margin_ratio_abs_effect_over_MDD"] = margin(effect, threshold)
                record[f"{readout}_deterministic_call"] = int(hit)
                record[f"{readout}_bootstrap_zero_SD_count"] = zero_sd[(method, readout)]
                record[f"{readout}_bootstrap_zero_SD_frequency"] = zero_sd[(method, readout)] / args.draws
            for category in ("none", "fixed_only", "dynamic_only", "both"):
                count = category_counts[(method, category)]
                record[f"{category}_count"] = count
                record[f"{category}_frequency"] = count / args.draws

            record["legacy_A1_dyn_effect"] = ""
            record["legacy_A1_dyn_MDD"] = ""
            record["legacy_A1_dyn_call"] = ""
            record["legacy_A3_fixR_effect"] = ""
            record["legacy_A3_fixR_MDD"] = ""
            record["legacy_A3_fixR_call"] = ""
            for legacy_name in ("A1_dyn", "A3_fixR"):
                record[f"surface20_median_effect_delta_vs_legacy_{legacy_name}"] = ""
                record[f"surface20_MDD_delta_vs_legacy_{legacy_name}"] = ""
                record[f"surface20_median_effect_match_vs_legacy_{legacy_name}"] = ""
                record[f"surface20_MDD_match_vs_legacy_{legacy_name}"] = ""
                record[f"surface20_call_match_vs_legacy_{legacy_name}"] = ""
            if method == "surface20":
                for readout, source_column, legacy_name in (
                    ("dynamic", "auc_dynamic", "A1_dyn"),
                    ("fixed", "auc_fixed", "A3_fixR"),
                ):
                    median_effect = observed_effects[readout]
                    recomputed_mdd = observed_mdds[readout]
                    archive = legacy[(legacy_name, float(dose))]
                    archive_effect = float(archive["effect"])
                    archive_mdd = float(archive["mdd"])
                    archive_call = int(float(archive["hit_effect_gt_mdd"]))
                    if int(archive["n"]) != n:
                        raise SystemExit(f"legacy n mismatch for {legacy_name}, dose {dose}")
                    record[f"legacy_{legacy_name}_effect"] = archive_effect
                    record[f"legacy_{legacy_name}_MDD"] = archive_mdd
                    record[f"legacy_{legacy_name}_call"] = archive_call
                    record[f"surface20_median_effect_delta_vs_legacy_{legacy_name}"] = median_effect - archive_effect
                    record[f"surface20_MDD_delta_vs_legacy_{legacy_name}"] = recomputed_mdd - archive_mdd
                    record[f"surface20_median_effect_match_vs_legacy_{legacy_name}"] = int(
                        math.isclose(median_effect, archive_effect, rel_tol=1e-12, abs_tol=1e-8)
                    )
                    record[f"surface20_MDD_match_vs_legacy_{legacy_name}"] = int(
                        math.isclose(recomputed_mdd, archive_mdd, rel_tol=1e-12, abs_tol=1e-8)
                    )
                    record[f"surface20_call_match_vs_legacy_{legacy_name}"] = int(
                        int(observed_hits[readout]) == archive_call
                    )
            output_rows.append(record)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(output_rows[0])
    with args.output.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, delimiter="\t", lineterminator="\n")
        writer.writeheader()
        writer.writerows(output_rows)

    print(f"output={args.output.resolve()}")
    print(f"rows={len(rows)} included_fields={len(all_fields)} output_rows={len(output_rows)}")
    print(f"draws={args.draws} seed={args.seed} methods={','.join(METHODS)}")
    print(f"input_sha256={sha256(args.input)}")
    print(f"legacy_sha256={sha256(args.legacy)}")
    print("bootstrap frequencies are descriptive conditional on field bootstrap; not power/probability or well inference")


if __name__ == "__main__":
    main()
