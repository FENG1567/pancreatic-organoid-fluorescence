#!/usr/bin/env python3
"""Reproduce the record-level statistics and quantitative figures."""

import argparse
import csv
import hashlib
import math
import os
from pathlib import Path
import subprocess
import sys


ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data" / "derived"


def verify_package():
    for row in (ROOT / "MANIFEST.sha256").read_text(encoding="utf-8").splitlines():
        expected, name = row.split("  ", maxsplit=1)
        actual = hashlib.sha256((ROOT / name).read_bytes()).hexdigest()
        if actual != expected:
            raise RuntimeError(f"Checksum mismatch: {name}")


def read_table(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.reader(stream, delimiter="," if path.suffix == ".csv" else "\t")
        return list(reader)


def equivalent(got, expected):
    if got == expected:
        return True
    try:
        return math.isclose(float(got), float(expected), rel_tol=1e-10, abs_tol=1e-7)
    except ValueError:
        return False


def compare(actual, reference, columns=None):
    a = read_table(actual)
    b = read_table(reference)
    if columns:
        positions = [a[0].index(column) for column in columns]
        a = [[row[i] for i in positions] for row in a]
        positions = [b[0].index(column) for column in columns]
        b = [[row[i] for i in positions] for row in b]
    if a[0] != b[0] or len(a) != len(b):
        raise RuntimeError(f"Table schema or row count differs: {reference.name}")
    for number, (a_row, b_row) in enumerate(zip(a[1:], b[1:], strict=True), start=2):
        for column, got, expected in zip(b[0], a_row, b_row, strict=True):
            if not equivalent(got, expected):
                raise RuntimeError(f"{reference.name}, row {number}, {column}: {got} != {expected}")
    print(f"Matched {reference.name} ({len(b) - 1} records)", flush=True)


def run(script, *args):
    env = dict(os.environ, MPLBACKEND="Agg")
    subprocess.run([sys.executable, str(ROOT / "code" / script), *map(str, args)], check=True, env=env)


def rendering_font(supplied):
    from matplotlib.font_manager import FontProperties, findfont

    if supplied is not None:
        return supplied.resolve()
    try:
        return Path(findfont(FontProperties(family="Arial", weight="bold"),
                             fallback_to_default=False))
    except ValueError:
        return Path(findfont(FontProperties(family="DejaVu Sans", weight="bold")))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / "outputs")
    parser.add_argument("--mts-source", type=Path, help="Original OrganoID Figure 3 MTSAssay.csv")
    parser.add_argument("--osf-tiffs", type=Path, help="Extracted OrganoID TIFF directory for Figure S9")
    parser.add_argument("--arial-bold", type=Path, help="Use a locally licensed Arial Bold font file")
    parser.add_argument("--verify-only", action="store_true", help="Verify distributed file checksums and exit")
    args = parser.parse_args()
    verify_package()
    if args.verify_only:
        print("Verified package checksums.")
        return
    if args.mts_source and not args.mts_source.is_file():
        parser.error("--mts-source must be the original MTSAssay.csv file")
    if args.osf_tiffs and not args.osf_tiffs.is_dir():
        parser.error("--osf-tiffs must be the directory containing the extracted TIFFs")
    if args.arial_bold and not args.arial_bold.is_file():
        parser.error("--arial-bold must point to an existing font file")
    out = args.out.resolve()
    if out == ROOT or ROOT / "data" in (out, *out.parents):
        parser.error("Choose an output directory outside the reference data.")
    derived = out / "derived"
    supplement = out / "supplementary" / "figures"
    derived.mkdir(parents=True, exist_ok=True)
    supplement.mkdir(parents=True, exist_ok=True)
    run("field_endpoints_and_boundaries.py", "--trajectories", DATA / "image_19frame_readouts.tsv",
        "--boundary-fields", DATA / "mask_sensitivity_fields.tsv", "--out", derived)
    run("paired_stats.py", "--source", DATA, "--out", derived)
    run("background_joint.py", "--source", DATA, "--out", derived)
    run("mdd_stability.py", "--input", DATA / "field_sensitivity.tsv",
        "--legacy", DATA / "screening_metrics.tsv", "--output", derived / "mdd_stability.tsv")
    run("bias_map.py", "--out", derived)
    run("synthetic_validation.py", "--out", derived)
    compare(derived / "validation_synthetic.tsv", DATA / "fig4_synthetic.csv", ("scenario", "method", "bias"))
    for name in ("field_endpoints.tsv", "boundary_joint_intervals.tsv",
                 "paired_fixed_dynamic.tsv", "screening_threshold_sensitivity.tsv",
                 "background_joint_intervals.tsv", "mdd_stability.tsv", "bias_map.tsv"):
        compare(derived / name, DATA / name)
    font = rendering_font(args.arial_bold)
    print(f"Figure font: {font}", flush=True)
    figures = ["F1", "F2", "F3", "F4", "F6"]
    series = ["S3", "S4", "S7", "S8", "S10", "S11"]
    sources = []
    if args.mts_source:
        figures += ["F5", "tables"]
        series.append("S5")
        sources = ["--mts-source", args.mts_source.resolve()]
    run("figures.py", "--data-dir", DATA, "--output-dir", out, "--font", font, *sources, *figures)
    if args.mts_source:
        for name in ("mts_observed_sensitivity.tsv", "deathpro_bilateral_summary.tsv"):
            compare(derived / name, DATA / name)
    run("supplementary_figures.py", "--data-dir", DATA, "--output-dir", supplement,
        "--font", font, *sources, "--figures", *series)
    run("plot_s1.py", "--data", DATA / "fig4_synthetic.csv", "--output", supplement / "S1.pdf",
        "--preview", supplement / "S1.png", "--font", font)
    run("plot_s2.py", "--data", DATA / "fig5_background.csv", "--output", supplement / "S2.pdf", "--font", font)
    run("plot_s6.py", "--data", DATA / "bias_map.tsv", "--output", supplement / "S6.pdf", "--font", font)
    if args.osf_tiffs:
        run("render_s9.py", "--raw", args.osf_tiffs.resolve(), "--fields", DATA / "field_endpoints.tsv",
            "--registration", DATA / "frame_registration_crop_qc.tsv", "--output", supplement / "S9.pdf", "--font", font)
    expected_main = {"F1", "F2", "F3", "F4", "F6"} | ({"F5"} if args.mts_source else set())
    expected_supplement = {"S1", "S2", "S3", "S4", "S6", "S7", "S8", "S10", "S11"}
    expected_supplement |= {"S5"} if args.mts_source else set()
    expected_supplement |= {"S9"} if args.osf_tiffs else set()
    for directory, expected in ((out / "figures", expected_main), (supplement, expected_supplement)):
        for figure in expected:
            path = directory / f"{figure}.pdf"
            if not path.is_file() or path.stat().st_size == 0:
                raise RuntimeError(f"Missing figure: {path}")
    print(f"Wrote {len(expected_main)} main and {len(expected_supplement)} supplementary PDFs.")


if __name__ == "__main__":
    main()
