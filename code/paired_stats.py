#!/usr/bin/env python3
"""Paired fixed/dynamic contrasts and control-scaled descriptive thresholds.

Fields are the resampling units. The bootstrap does not treat fields as
independent biological experiments or estimate between-experiment variance.
"""

import csv
from pathlib import Path

import numpy as np


DOSES = (0, 3, 10, 30, 100, 300, 1000)
METRICS = ("auc", "endpoint")
REGIONS = ("dynamic", "fixed")
MULTIPLIERS = (0.0, 0.5, 1.0, 1.5, 2.0)
N_DRAWS = 10000
SEED = 20261210


def read_tsv(path):
    with Path(path).open(newline="", encoding="utf-8-sig") as handle:
        return list(csv.DictReader(handle, delimiter="\t"))


def write_tsv(path, rows):
    if not rows:
        raise ValueError(f"No rows to write: {path}")
    with Path(path).open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]), delimiter="\t")
        writer.writeheader()
        writer.writerows(rows)


def call(effect, threshold):
    if effect > threshold:
        return "positive"
    if effect < -threshold:
        return "negative"
    return "within"


def evidence_call(low, high):
    if low > 0:
        return "positive_interval"
    if high < 0:
        return "negative_interval"
    return "interval_includes_zero"


def main():
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    source = args.source
    fields = read_tsv(source / "field_endpoints.tsv")
    required = {
        "xy", "dose", "auc_dynamic", "auc_fixed", "auc_delta",
        "endpoint_dynamic", "endpoint_fixed", "endpoint_delta",
    }
    if not fields or not required.issubset(fields[0]):
        raise ValueError(f"field_endpoints.tsv lacks columns: {sorted(required - set(fields[0]))}")

    field_ids = [int(row["xy"]) for row in fields]
    if len(set(field_ids)) != len(fields):
        raise ValueError("Expected one endpoint row per field (xy)")
    groups = {dose: [row for row in fields if int(float(row["dose"])) == dose] for dose in DOSES}
    if any(len(groups[dose]) != 6 for dose in DOSES):
        raise ValueError("Expected six fields at each of the seven doses")

    # values[metric][dose index, field within dose, dynamic/fixed]
    values = {}
    deltas = {}
    source_columns = {
        "auc": ("auc_dynamic", "auc_fixed", "auc_delta"),
        "endpoint": ("endpoint_dynamic", "endpoint_fixed", "endpoint_delta"),
    }
    for metric, columns in source_columns.items():
        values[metric] = np.asarray([
            [[float(row[columns[0]]), float(row[columns[1]])] for row in groups[dose]]
            for dose in DOSES
        ], dtype=float)
        deltas[metric] = np.asarray([
            [float(row[columns[2]]) for row in groups[dose]] for dose in DOSES
        ], dtype=float)
        if not np.isfinite(values[metric]).all() or not np.isfinite(deltas[metric]).all():
            raise ValueError(f"Nonfinite values in {metric} field table")
        np.testing.assert_allclose(
            values[metric][:, :, 1] - values[metric][:, :, 0], deltas[metric],
            rtol=1e-10, atol=1e-5,
            err_msg=f"Stored {metric}_delta is not fixed minus dynamic",
        )

    rng = np.random.default_rng(SEED)
    n = len(groups[0])
    # One field-index draw per dose and replicate, reused for both paired
    # readouts and both summaries. Dose-0's draw is reused for all six dose
    # contrasts in that replicate (shared control).
    indices = rng.integers(0, n, size=(N_DRAWS, len(DOSES), n))

    boot_group = {}
    observed_group = {}
    boot_did = {}
    observed_did = {}
    for metric in METRICS:
        observed_group[metric] = np.median(values[metric], axis=1)
        drawn_medians = np.empty((N_DRAWS, len(DOSES), len(REGIONS)), dtype=float)
        for dose_i in range(len(DOSES)):
            draw = values[metric][dose_i][indices[:, dose_i, :]]
            drawn_medians[:, dose_i, :] = np.median(draw, axis=1)
        boot_group[metric] = drawn_medians[:, 1:, :] - drawn_medians[:, [0], :]

        observed_delta_medians = np.median(deltas[metric], axis=1)
        observed_did[metric] = observed_delta_medians[1:] - observed_delta_medians[0]
        drawn_delta_medians = np.empty((N_DRAWS, len(DOSES)), dtype=float)
        for dose_i in range(len(DOSES)):
            draw = deltas[metric][dose_i][indices[:, dose_i, :]]
            drawn_delta_medians[:, dose_i] = np.median(draw, axis=1)
        boot_did[metric] = drawn_delta_medians[:, 1:] - drawn_delta_medians[:, [0]]

    # Recentered max-|t| bootstrap limits, separately by metric and jointly
    # over all 12 dose-by-metric contrasts.
    def max_t_critical(matrix, center):
        scale = np.std(matrix, axis=0, ddof=1)
        if np.any(scale <= 0):
            raise ValueError("Zero bootstrap scale in max-t family")
        centered = (matrix - center) / scale
        return float(np.quantile(np.max(np.abs(centered), axis=1), 0.95))

    # Percentile intervals are the primary pointwise summaries. Max-t
    # intervals are centered at the observed estimates and use bootstrap SD.
    sim_crit = {metric: max_t_critical(boot_did[metric], observed_did[metric]) for metric in METRICS}
    all_boot = np.concatenate([boot_did[m] for m in METRICS], axis=1)
    all_point = np.concatenate([observed_did[m] for m in METRICS])
    all_crit = max_t_critical(all_boot, all_point)

    # Import the existing source categories so the descriptive threshold calls
    # can be compared transparently with the previously issued MDD calls.
    legacy_screen = read_tsv(source / "screening_metrics.tsv")
    legacy = {}
    for row in legacy_screen:
        readout = row["readout"]
        if readout in ("A1_dyn", "A3_fixR"):
            legacy[(int(float(row["dose"])), readout)] = row

    paired_rows = []
    threshold_rows = []
    for metric_i, metric in enumerate(METRICS):
        point = observed_did[metric]
        boot = boot_did[metric]
        sd = np.std(boot, axis=0, ddof=1)
        pt_low, pt_high = np.quantile(boot, [0.025, 0.975], axis=0)
        family_q = sim_crit[metric]
        combined_q = all_crit
        for dose_i, dose in enumerate(DOSES[1:]):
            estimate = float(point[dose_i])
            family_low = float(estimate - family_q * sd[dose_i])
            family_high = float(estimate + family_q * sd[dose_i])
            combined_low = float(estimate - combined_q * sd[dose_i])
            combined_high = float(estimate + combined_q * sd[dose_i])
            paired_rows.append({
                "family": metric,
                "dose_nm": dose,
                "n_vehicle_fields": n,
                "n_treated_fields": len(groups[dose]),
                "vehicle_median_fixed_minus_dynamic": float(np.median(deltas[metric][0])),
                "treated_median_fixed_minus_dynamic": float(np.median(deltas[metric][dose_i + 1])),
                "did_fixed_minus_dynamic": estimate,
                "bootstrap_se": float(sd[dose_i]),
                "pointwise_95_low": float(pt_low[dose_i]),
                "pointwise_95_high": float(pt_high[dose_i]),
                "pointwise_direction": evidence_call(float(pt_low[dose_i]), float(pt_high[dose_i])),
                "within_family_95_low": family_low,
                "within_family_95_high": family_high,
                "within_family_direction": evidence_call(family_low, family_high),
                "combined_12_contrasts_95_low": combined_low,
                "combined_12_contrasts_95_high": combined_high,
                "combined_direction": evidence_call(combined_low, combined_high),
                "bootstrap_draws": N_DRAWS,
                "seed": SEED,
            })

            # The common scale is pooled within-control sample SD across the
            # dynamic and fixed values, so the same threshold applies to both.
            ctrl = values[metric][0]
            residuals = np.concatenate([
                ctrl[:, 0] - np.mean(ctrl[:, 0]),
                ctrl[:, 1] - np.mean(ctrl[:, 1]),
            ])
            control_scale = float(np.sqrt(np.sum(residuals ** 2) / (2 * (n - 1))))
            if control_scale <= 0:
                raise ValueError(f"Nonpositive control scale for {metric}")

            boot_effects = boot_group[metric][:, dose_i, :]
            observed_effects = observed_group[metric][dose_i + 1, :] - observed_group[metric][0, :]
            low_effects, high_effects = np.quantile(boot_effects, [0.025, 0.975], axis=0)
            for multiplier in MULTIPLIERS:
                threshold = multiplier * control_scale
                for region_i, region in enumerate(REGIONS):
                    effect = float(observed_effects[region_i])
                    region_call = call(effect, threshold)
                    prob_positive = float(np.mean(boot_effects[:, region_i] > threshold))
                    prob_negative = float(np.mean(boot_effects[:, region_i] < -threshold))
                    prob_within = float(1.0 - prob_positive - prob_negative)
                    row = {
                        "dose_nm": dose,
                        "family": metric,
                        "threshold_multiplier": multiplier,
                        "control_scale_method": "pooled_within_vehicle_SD_dynamic_and_fixed",
                        "control_scale": control_scale,
                        "threshold_abs": threshold,
                        "n_vehicle_fields": n,
                        "n_treated_fields": len(groups[dose]),
                        "region": region,
                        "effect_vs_vehicle": effect,
                        "effect_over_control_scale": effect / control_scale,
                        "pointwise_95_low": float(low_effects[region_i]),
                        "pointwise_95_high": float(high_effects[region_i]),
                        "signed_call": region_call,
                        "above_positive_threshold": int(effect > threshold),
                        "below_negative_threshold": int(effect < -threshold),
                        "bootstrap_p_positive_call": prob_positive,
                        "bootstrap_p_negative_call": prob_negative,
                        "bootstrap_p_within_threshold": prob_within,
                        "bootstrap_draws": N_DRAWS,
                        "seed": SEED,
                        "threshold_interpretation": "descriptive_only_not_validated_performance_or_biological_cutoff",
                    }
                    # Legacy MDD fields are an evidence crosswalk for AUC only;
                    # they are not used to set the new thresholds.
                    if metric == "auc":
                        readout = "A1_dyn" if region == "dynamic" else "A3_fixR"
                        old = legacy.get((dose, readout))
                        if old is None:
                            raise ValueError(f"Missing screening_metrics row for {readout}, {dose}")
                        row.update({
                            "legacy_mdd": float(old["mdd"]),
                            "legacy_mdd_call": int(old["hit_effect_gt_mdd"]),
                            "legacy_ci_excludes_zero": int(old["hit_ci_excludes_0"]),
                        })
                    else:
                        row.update({
                            "legacy_mdd": "",
                            "legacy_mdd_call": "",
                            "legacy_ci_excludes_zero": "",
                        })
                    threshold_rows.append(row)

    write_tsv(args.out / "paired_fixed_dynamic.tsv", paired_rows)
    write_tsv(args.out / "screening_threshold_sensitivity.tsv", threshold_rows)

    checks = []
    auc_old = {int(float(r["dose"])): r for r in read_tsv(source / "auc_analysis.tsv")}
    endpoint_old = {int(float(r["dose"])): r for r in read_tsv(source / "paired_region_test.tsv")}
    group_sensitivity = read_tsv(source / "group_sensitivity.tsv")
    old_sensitivity = {
        (int(float(r["dose_nm"])), r["method"]): r
        for r in group_sensitivity if r["method"] == "surface20"
    }
    for i, dose in enumerate(DOSES[1:]):
        checks.append({
            "source_check": "AUC paired DID point estimate vs auc_analysis.tsv",
            "dose_nm": dose,
            "new_value": float(observed_did["auc"][i]),
            "source_value": float(auc_old[dose]["did_fix"]),
            "difference": float(observed_did["auc"][i] - float(auc_old[dose]["did_fix"])),
            "match_within_1e-5": int(np.isclose(observed_did["auc"][i], float(auc_old[dose]["did_fix"]), atol=1e-5, rtol=1e-10)),
        })
        checks.append({
            "source_check": "AUC paired DID point estimate vs group_sensitivity surface20",
            "dose_nm": dose,
            "new_value": float(observed_did["auc"][i]),
            "source_value": float(old_sensitivity[(dose, "surface20")]["did_fixed_minus_dynamic"]),
            "difference": float(observed_did["auc"][i] - float(old_sensitivity[(dose, "surface20")]["did_fixed_minus_dynamic"])),
            "match_within_1e-5": int(np.isclose(observed_did["auc"][i], float(old_sensitivity[(dose, "surface20")]["did_fixed_minus_dynamic"]), atol=1e-5, rtol=1e-10)),
        })
        checks.append({
            "source_check": "72h paired DID point estimate vs paired_region_test.tsv",
            "dose_nm": dose,
            "new_value": float(observed_did["endpoint"][i]),
            "source_value": float(endpoint_old[dose]["did_vs_vehicle"]),
            "difference": float(observed_did["endpoint"][i] - float(endpoint_old[dose]["did_vs_vehicle"])),
            "match_within_1e-5": int(np.isclose(observed_did["endpoint"][i], float(endpoint_old[dose]["did_vs_vehicle"]), atol=1e-5, rtol=1e-10)),
        })
        for region_i, (region, readout) in enumerate(zip(REGIONS, ("A1_dyn", "A3_fixR"))):
            src = legacy[(dose, readout)]
            new_effect = float(observed_group["auc"][i + 1, region_i] - observed_group["auc"][0, region_i])
            checks.append({
                "source_check": f"AUC {region} median effect vs screening_metrics {readout}",
                "dose_nm": dose,
                "new_value": new_effect,
                "source_value": float(src["effect"]),
                "difference": new_effect - float(src["effect"]),
                "match_within_1e-5": int(np.isclose(new_effect, float(src["effect"]), atol=1e-5, rtol=1e-10)),
            })
    write_tsv(args.out / "source_crosschecks.tsv", checks)


    if not all(int(r["match_within_1e-5"]) for r in checks):
        raise ValueError("Point-estimate source check did not match")
    for metric in METRICS:
        for dose_i, dose in enumerate(DOSES[1:]):
            print(
                f"{metric} {dose} nM DID={observed_did[metric][dose_i]:.6f} "
                f"pointwise95=[{np.quantile(boot_did[metric][:, dose_i], .025):.6f},"
                f"{np.quantile(boot_did[metric][:, dose_i], .975):.6f}]"
            )


if __name__ == "__main__":
    main()
