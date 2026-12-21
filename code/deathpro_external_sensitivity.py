"""Recompute DeathPro reference, threshold, and two-position sensitivities.

The analysis preserves the reference sets and two aggregation rules.
Concentrations come from the source plate layout; per-position readouts are
treated as supplied derived data.
"""

import argparse
import csv
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np


REFERENCES = {
    "untreated": {"untreated"},
    "all_controls": {"untreated", "EtOH", "DMSO"},
    "EtOH_only_sensitivity": {"EtOH"},
    "DMSO_only_sensitivity": {"DMSO"},
}
CONTROL_NAMES = {"ctrl": "untreated", "EtOH": "EtOH", "DMSO": "DMSO"}
SIGNALS = ("s_dyn", "s_fix")
THRESHOLDS = (0.05, 0.10, 0.20)


def load_layout(path):
    grid = defaultdict(list)
    with path.open(newline="", encoding="utf-8-sig") as handle:
        reader = csv.reader(handle)
        if next(reader) != [str(i) for i in range(13)]:
            raise ValueError("Unexpected plate-layout header")
        for row in reader:
            grid[row[0]].append([cell.strip() for cell in row[1:]])
    required = ("substance", "dose", "unit of dose", "CellLine")
    if any(len(grid[name]) != 8 or any(len(row) != 12 for row in grid[name]) for name in required):
        raise ValueError("Expected 8-by-12 source layout fields")
    layout = {}
    for well in range(1, 97):
        row, col = divmod(well - 1, 12)
        substance = grid["substance"][row][col]
        dose = float(grid["dose"][row][col])
        control = CONTROL_NAMES.get(substance, "")
        if grid["unit of dose"][row][col] != "nM" or grid["CellLine"][row][col] != "OC12":
            raise ValueError(f"Unexpected unit or cell line at well {well}")
        if bool(control) != (dose == 0) or bool(control) != (col == 11):
            raise ValueError(f"Control metadata inconsistent at well {well}")
        layout[well] = {"substance": substance, "dose_nm": dose, "control": control}
    return layout


def load_positions(path, layout):
    positions = defaultdict(dict)
    with path.open(newline="", encoding="utf-8-sig") as handle:
        for row in csv.DictReader(handle, delimiter="\t"):
            well, pos = int(row["well"]), int(row["pos"])
            if well not in layout or pos not in (1, 2) or pos in positions[well]:
                raise ValueError(f"Unexpected or duplicate well/position: {well}/{pos}")
            spec = layout[well]
            if row["substance"].strip() != ("ctrl" if spec["control"] else spec["substance"]):
                raise ValueError(f"Readout compound mismatch in well {well}")
            positions[well][pos] = row
    if set(positions) != set(layout) or any(set(v) != {1, 2} for v in positions.values()):
        raise ValueError("Expected all 96 wells with two positions each")
    for well, fields in positions.items():
        deltas = [float(fields[p]["s_fix"]) - float(fields[p]["s_dyn"]) for p in (1, 2)]
        archived = [float(fields[p]["delta_fix_minus_dyn"]) for p in (1, 2)]
        np.testing.assert_allclose(deltas, archived, atol=1e-8)
        for p in (1, 2):
            if not np.isclose(deltas[p - 1], float(fields[p]["cens"]) - float(fields[p]["ent"]), atol=1e-8):
                raise ValueError(f"Source readout identity failed at well {well}, position {p}")
    return positions


def median(values):
    return float(np.median(np.asarray(list(values), dtype=float)))


def sign(value):
    return int(np.sign(value))


def analyse(layout, positions):
    counts = Counter(spec["control"] for spec in layout.values() if spec["control"])
    if counts != Counter({"untreated": 4, "EtOH": 2, "DMSO": 2}):
        raise ValueError(f"Unexpected control composition: {counts}")
    treated = [w for w in sorted(layout) if not layout[w]["control"]]
    if len(treated) != 88 or len({(layout[w]["substance"], layout[w]["dose_nm"]) for w in treated}) != 88:
        raise ValueError("Expected 88 unique treated compound-dose wells")

    summary, detailed = [], []
    dose_mismatches = []
    for well in sorted(layout):
        src_dose = float(positions[well][1]["dose_nM"])
        if not np.isclose(src_dose, layout[well]["dose_nm"], rtol=1e-8):
            dose_mismatches.append(well)

    for ref_name, allowed in REFERENCES.items():
        ref_wells = [w for w in sorted(layout) if layout[w]["control"] in allowed]
        for aggregation in ("pooled_positions", "well_medians"):
            ref_base = {}
            for signal in SIGNALS:
                if aggregation == "pooled_positions":
                    vals = [float(positions[w][p][signal]) for w in ref_wells for p in (1, 2)]
                else:
                    vals = [median(float(positions[w][p][signal]) for p in (1, 2)) for w in ref_wells]
                ref_base[signal] = median(vals)

            well_effects = {}
            compound_max = defaultdict(float)
            for w in treated:
                eff = {}
                for signal in SIGNALS:
                    raw_med = median(float(positions[w][p][signal]) for p in (1, 2))
                    eff[signal] = raw_med - ref_base[signal]
                well_effects[w] = eff
                compound_max[layout[w]["substance"]] = max(
                    compound_max[layout[w]["substance"]], abs(eff["s_dyn"]), abs(eff["s_fix"])
                )

            for threshold in THRESHOLDS:
                rev_count = 0
                pos_both_rev = pos_one_rev = pos_rev_concordant = 0
                dyn_sign_concordant = fix_sign_concordant = 0
                dynamic_cross = fixed_cross = both_cross = 0
                signs_d, signs_f = [], []
                for w in treated:
                    spec = layout[w]
                    denom = compound_max[spec["substance"]]
                    eff = well_effects[w]
                    d, f = eff["s_dyn"], eff["s_fix"]
                    frac = max(abs(d), abs(f)) / denom if denom > 0 else 0.0
                    opposite = d * f < 0
                    rev = bool(opposite and frac >= threshold)
                    d_cross = bool(denom > 0 and abs(d) / denom >= threshold)
                    f_cross = bool(denom > 0 and abs(f) / denom >= threshold)
                    rev_count += int(rev)
                    dynamic_cross += int(d_cross)
                    fixed_cross += int(f_cross)
                    both_cross += int(d_cross and f_cross)
                    signs_d.append(d)
                    signs_f.append(f)

                    pos_values = {}
                    pos_reversals = []
                    for p in (1, 2):
                        pd = float(positions[w][p]["s_dyn"]) - ref_base["s_dyn"]
                        pf = float(positions[w][p]["s_fix"]) - ref_base["s_fix"]
                        pfrac = max(abs(pd), abs(pf)) / denom if denom > 0 else 0.0
                        prev = bool(pd * pf < 0 and pfrac >= threshold)
                        pos_values[p] = (pd, pf, pfrac, prev)
                        pos_reversals.append(prev)
                    same_dyn = sign(pos_values[1][0]) == sign(pos_values[2][0])
                    same_fix = sign(pos_values[1][1]) == sign(pos_values[2][1])
                    same_rev = pos_reversals[0] == pos_reversals[1]
                    dyn_sign_concordant += int(same_dyn)
                    fix_sign_concordant += int(same_fix)
                    pos_rev_concordant += int(same_rev)
                    pos_both_rev += int(all(pos_reversals))
                    pos_one_rev += int(pos_reversals[0] != pos_reversals[1])

                    detailed.append({
                        "reference": ref_name, "aggregation": aggregation,
                        "threshold_fraction": threshold, "well": w,
                        "substance": spec["substance"], "dose_nm_layout": spec["dose_nm"],
                        "reference_wells": len(ref_wells), "dynamic_reference": ref_base["s_dyn"],
                        "fixed_reference": ref_base["s_fix"], "max_abs_effect_for_compound": denom,
                        "effect_dynamic_well_median": d, "effect_fixed_well_median": f,
                        "dynamic_crosses_threshold": int(d_cross), "fixed_crosses_threshold": int(f_cross),
                        "both_regions_cross_threshold": int(d_cross and f_cross),
                        "opposite_sign_well_medians": int(opposite),
                        "substantive_reversal_well_medians": int(rev),
                        "max_region_fraction_of_compound_max": frac,
                        "pos1_effect_dynamic": pos_values[1][0], "pos1_effect_fixed": pos_values[1][1],
                        "pos1_max_region_fraction": pos_values[1][2],
                        "pos1_substantive_reversal": int(pos_values[1][3]),
                        "pos2_effect_dynamic": pos_values[2][0], "pos2_effect_fixed": pos_values[2][1],
                        "pos2_max_region_fraction": pos_values[2][2],
                        "pos2_substantive_reversal": int(pos_values[2][3]),
                        "position_dynamic_sign_concordant": int(same_dyn),
                        "position_fixed_sign_concordant": int(same_fix),
                        "position_reversal_classification_concordant": int(same_rev),
                    })

                summary.append({
                    "reference": ref_name, "aggregation": aggregation,
                    "threshold_fraction": threshold, "control_wells": len(ref_wells),
                    "treated_wells": len(treated),
                    "opposite_sign_well_medians": sum(int(well_effects[w]["s_dyn"] * well_effects[w]["s_fix"] < 0) for w in treated),
                    "substantive_reversals": rev_count,
                    "substantive_reversal_percent": round(100 * rev_count / len(treated), 3),
                    "dynamic_threshold_crossings": dynamic_cross,
                    "fixed_threshold_crossings": fixed_cross,
                    "both_regions_threshold_crossings": both_cross,
                    "position_dynamic_sign_concordant_wells": dyn_sign_concordant,
                    "position_fixed_sign_concordant_wells": fix_sign_concordant,
                    "position_reversal_classification_concordant_wells": pos_rev_concordant,
                    "position_both_reversals": pos_both_rev,
                    "position_one_reversal_only": pos_one_rev,
                    "pearson_r_well_median_effects": float(np.corrcoef(
                        [well_effects[w]["s_dyn"] for w in treated],
                        [well_effects[w]["s_fix"] for w in treated])[0, 1]),
                })
    return summary, detailed, dose_mismatches


def write_tsv(path, rows):
    if not rows:
        raise ValueError(f"No rows to write: {path}")
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]), delimiter="\t")
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--layout", required=True, type=Path)
    parser.add_argument("--readouts", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    layout = load_layout(args.layout)
    positions = load_positions(args.readouts, layout)
    summary, detailed, dose_mismatches = analyse(layout, positions)
    write_tsv(args.out / "deathpro_external_sensitivity.tsv", summary)
    write_tsv(args.out / "deathpro_well_position_sensitivity.tsv", detailed)
    print(f"Wrote {len(summary)} summary rows and {len(detailed)} well/position rows.")
    print(f"Layout dose labels differ from archived readout labels for {len(dose_mismatches)} wells.")
    for row in summary:
        if row["threshold_fraction"] == 0.10:
            print(row)


if __name__ == "__main__":
    main()
