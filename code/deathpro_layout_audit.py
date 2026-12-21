"""Recover the supplied DeathPro layout and audit reference sensitivity."""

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


def read_layout(path):
    rows = defaultdict(list)
    with path.open(newline="", encoding="utf-8-sig") as handle:
        reader = csv.reader(handle)
        if next(reader) != [str(i) for i in range(13)]:
            raise ValueError("Unexpected plate-layout header")
        for row in reader:
            rows[row[0]].append([cell.strip() for cell in row[1:]])
    required = ("substance", "dose", "unit of dose", "CellLine")
    if any(len(rows[name]) != 8 or any(len(r) != 12 for r in rows[name]) for name in required):
        raise ValueError("Expected an 8-by-12 grid for all layout fields")
    result = {}
    for well in range(1, 97):
        i, j = divmod(well - 1, 12)
        name = rows["substance"][i][j]
        dose = float(rows["dose"][i][j])
        if rows["unit of dose"][i][j] != "nM" or rows["CellLine"][i][j] != "OC12":
            raise ValueError(f"Unexpected unit or cell line for well {well}")
        control = CONTROL_NAMES.get(name, "")
        if bool(control) != (dose == 0) or bool(control) != (j == 11):
            raise ValueError(f"Control metadata inconsistent in well {well}")
        result[well] = (name, dose, control)
    return result


def read_wells(path, layout):
    fields = defaultdict(dict)
    with path.open(newline="", encoding="utf-8-sig") as handle:
        for row in csv.DictReader(handle, delimiter="\t"):
            well, pos = int(row["well"]), int(row["pos"])
            if pos in fields[well]:
                raise ValueError(f"Duplicate field in well {well}")
            name, _, control = layout[well]
            if row["substance"].strip() != ("ctrl" if control else name):
                raise ValueError(f"Well and compound mismatch in well {well}")
            fields[well][pos] = row
    if set(fields) != set(layout) or any(set(g) != {1, 2} for g in fields.values()):
        raise ValueError("Missing well or position")
    result = []
    for well, group in sorted(fields.items()):
        name, dose, control = layout[well]
        positions = list(group.values())
        d, f = [np.array([float(r[k]) for r in positions]) for k in SIGNALS]
        delta = f - d
        np.testing.assert_allclose(delta, [float(r["delta_fix_minus_dyn"]) for r in positions])
        np.testing.assert_allclose(delta, [float(r["cens"]) - float(r["ent"]) for r in positions],
                                   atol=1e-8)
        result.append({
            "well": well, "substance": name, "control": control, "dose_nm_corrected": dose,
            "dose_nm_archived": float(positions[0]["dose_nM"]), "n_positions": len(positions),
            "dynamic_change": np.median(d), "fixed_change": np.median(f),
            "fixed_minus_dynamic": np.median(delta),
        })
    return result, fields


def summaries(wells, fields):
    treated = [r for r in wells if not r["control"]]
    if len({(r["substance"], r["dose_nm_corrected"]) for r in treated}) != 88:
        raise ValueError("Expected 88 unique drug-dose wells")
    effect_rows = []
    summary_rows = []
    for reference, allowed in REFERENCES.items():
        controls = [r for r in wells if r["control"] in allowed]
        for aggregation in ("pooled_positions", "well_medians"):
            if aggregation == "pooled_positions":
                base = [
                    np.median([float(p[k]) for r in controls for p in fields[r["well"]].values()])
                    for k in SIGNALS
                ]
            else:
                base = [np.median([r[k] for r in controls]) for k in ("dynamic_change", "fixed_change")]
            by_drug = defaultdict(list)
            for row in treated:
                dyn, fix = row["dynamic_change"] - base[0], row["fixed_change"] - base[1]
                by_drug[row["substance"]].append((row, dyn, fix))
            rows = []
            for drug_rows in by_drug.values():
                max_effect = max(max(abs(d), abs(f)) for _, d, f in drug_rows)
                for row, d, f in drug_rows:
                    diff_sign = np.sign(d) != np.sign(f)
                    fraction = max(abs(d), abs(f)) / max_effect if max_effect > 0 else 0.0
                    rows.append({
                        "reference": reference, "aggregation": aggregation, "well": row["well"],
                        "substance": row["substance"], "dose_nm": row["dose_nm_corrected"],
                        "effect_dynamic": d, "effect_fixed": f,
                        "different_sign": int(diff_sign), "max_effect_fraction": fraction,
                        "substantive_reversal": int(d * f < 0 and fraction >= 0.1),
                    })
            effect_rows.extend(rows)
            sd = [r["effect_dynamic"] for r in rows]
            sf = [r["effect_fixed"] for r in rows]
            summary_rows.append({
                "reference": reference, "aggregation": aggregation,
                "control_wells": len(controls), "treated_wells": len(rows),
                "different_sign": sum(r["different_sign"] for r in rows),
                "substantive_reversals": sum(r["substantive_reversal"] for r in rows),
                "pearson_r": np.corrcoef(sd, sf)[0, 1],
                "sign_agreement": np.mean([not r["different_sign"] for r in rows]),
            })
    return effect_rows, summary_rows


def write_tsv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]), delimiter="\t")
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--layout", required=True, type=Path)
    parser.add_argument("--field-table", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    layout = read_layout(args.layout)
    wells, fields = read_wells(args.field_table, layout)
    controls = Counter(r["control"] for r in wells if r["control"])
    if controls != {"untreated": 4, "EtOH": 2, "DMSO": 2}:
        raise ValueError(f"Unexpected control classes: {controls}")
    effects, summary = summaries(wells, fields)
    wrong = [
        r for r in wells if not np.isclose(r["dose_nm_corrected"], r["dose_nm_archived"], rtol=1e-8)
    ]
    for row in summary:
        print(row)
    write_tsv(args.out / "deathpro_corrected_wells.tsv", wells)
    write_tsv(args.out / "deathpro_reference_effects.tsv", effects)
    write_tsv(args.out / "deathpro_reference_sensitivity.tsv", summary)


if __name__ == "__main__":
    main()
