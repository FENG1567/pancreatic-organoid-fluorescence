#!/usr/bin/env python3
"""Render the series and well-level supplementary figures."""

from __future__ import annotations

import argparse
import csv
from collections import defaultdict
from pathlib import Path

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.text import Text
import numpy as np
from matplotlib.ticker import EngFormatter
from matplotlib.axes import Axes
import supplementary_series as builder


DOSES = [0, 3, 10, 30, 100, 300, 1000]
BLUE = "#176487"
ORANGE = "#BC5A22"
GREEN = "#477567"
GRAY = "#5C6269"
PANEL_COUNTS = {"S3": 3, "S4": 12, "S5": 1, "S7": 2, "S8": 2, "S10": 2, "S11": 2}


def style_figure(fig: plt.Figure, family: str) -> None:
    for text in fig.findobj(match=Text):
        text.set_fontfamily(family)
        text.set_fontweight("bold")
        if text.get_gid() == "panel-letter":
            text.set_fontsize(18)
        elif text.get_text() and text.get_fontsize() < 7.8:
            text.set_fontsize(8.0)
    for ax in fig.axes:
        ax.xaxis.label.set_fontsize(9.2)
        ax.yaxis.label.set_fontsize(9.2)
        if ax.title.get_text():
            ax.title.set_fontsize(max(ax.title.get_fontsize(), 9.2))


def add_panel_header(ax, letter: str, title: str, family: str, title_size: float = 9.2) -> None:
    mark = ax.text(
        -0.015, 1.005, letter.upper(), transform=ax.transAxes,
        fontsize=18, fontfamily=family, fontweight="bold",
        ha="left", va="bottom", clip_on=False, zorder=20,
    )
    mark.set_gid("panel-letter")
    ax.text(
        0.145, 1.045, title, transform=ax.transAxes,
        fontsize=title_size, fontfamily=family, fontweight="bold",
        ha="left", va="bottom", clip_on=False, zorder=20,
    )


def read_tsv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle, delimiter="\t"))


def render_s4(data_dir: Path, output_dir: Path, family: str) -> None:
    data = read_tsv(data_dir / "deathpro_corrected_wells.tsv")
    by_drug: dict[str, list[dict[str, str]]] = defaultdict(list)
    controls: dict[str, list[dict[str, str]]] = defaultdict(list)
    for row in data:
        if row["control"]:
            controls[row["control"]].append(row)
        else:
            by_drug[row["substance"]].append(row)

    figure, axes = plt.subplots(4, 3, figsize=(7.2, 7.0), sharey=True)
    figure.subplots_adjust(left=0.13, right=0.985, top=0.90, bottom=0.11,
                           hspace=0.62, wspace=0.30)
    for index, (ax, (name, rows)) in enumerate(zip(axes.flat, by_drug.items())):
        rows.sort(key=lambda row: float(row["dose_nm_corrected"]))
        x = [float(row["dose_nm_corrected"]) for row in rows]
        if not all(value > 0 for value in x):
            raise ValueError(f"S4 log-axis concentrations must be positive for {name}")
        for key, color, marker, label in (
            ("dynamic_change", BLUE, "o", "Dynamic"),
            ("fixed_change", ORANGE, "s", "Fixed"),
        ):
            ax.plot(x, [float(row[key]) for row in rows], color=color, marker=marker,
                    linewidth=0.9, markersize=2.8, label=label)
        ax.set_xscale("log")
        ax.tick_params(labelsize=8)
        add_panel_header(ax, chr(65 + index), name, family, title_size=8.7)
        ax.axhline(0, color="#6c7175", lw=0.55, ls="--", zorder=0)

    control_ax = axes[-1, -1]
    for i, control in enumerate(("untreated", "EtOH", "DMSO")):
        for j, row in enumerate(controls[control]):
            x = i + 0.12 * (j - (len(controls[control]) - 1) / 2)
            values = [float(row[key]) for key in ("dynamic_change", "fixed_change")]
            control_ax.plot([x, x], values, color="#8c969c", lw=0.65)
            control_ax.plot(x, values[0], "o", color=BLUE, ms=2.8)
            control_ax.plot(x, values[1], "s", color=ORANGE, ms=2.8)
    control_ax.set_xticks([0, 1, 2], ["Untreated", "EtOH", "DMSO"])
    control_ax.set_xlim(-0.38, 2.35)
    add_panel_header(control_ax, "L", "Control wells", family, title_size=8.7)
    control_ax.axhline(0, color="#6c7175", lw=0.55, ls="--", zorder=0)
    for ax in axes[:, 0]:
        ax.yaxis.set_major_formatter(EngFormatter(sep=""))
    figure.supxlabel("Drug concentration (nM; A–K)", y=0.025, fontsize=9.2)
    figure.supylabel("0–72 h PI integral change (source units)", x=0.018, fontsize=9.2)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    figure.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.53, 0.99),
                  ncol=2, frameon=False, fontsize=8.0)
    style_figure(figure, family)
    figure.savefig(output_dir / "S4.pdf", bbox_inches="tight", pad_inches=0.06)
    figure.savefig(output_dir / "S4.svg", bbox_inches="tight", pad_inches=0.06)
    figure.savefig(output_dir / "S4.png", dpi=600, bbox_inches="tight", pad_inches=0.06)
    plt.close(figure)
    print(f"S4: source_rows={len(data)}; compounds={len(by_drug)}; controls={len(controls)}; panels=12")


def render_s5(builder, family: str, mts_source: Path) -> None:
    series = builder.read("screening_metrics.tsv")
    with mts_source.open(encoding="utf-8-sig", newline="") as stream:
        observations = list(csv.DictReader(stream))
    mts = {dose: np.median([float(row["Viability"]) for row in observations
                            if float(row["Dosage"]) == dose]) for dose in DOSES}
    labels = [
        ("MTS", "MTS / vehicle < 0.5"),
        ("A1_dyn", "Dynamic AUC"),
        ("A3_fixR", "Baseline-footprint AUC"),
        ("A4_disk", "Baseline-disk AUC"),
        ("density", "PI density at 72 h"),
        ("P95", "P95 at 72 h"),
    ]
    values = {row["readout"]: {} for row in series}
    for row in series:
        values[row["readout"]][builder.num(row, "dose")] = int(row["hit_effect_gt_mdd"])
    fig, ax = plt.subplots(figsize=(6.3, 2.8), layout="constrained")
    ax.set_title("Thresholds met at each dose", loc="left", pad=6.0)
    for y, (key, _) in enumerate(labels):
        for x, dose in enumerate(DOSES[1:]):
            passed = mts[dose] / mts[0] < 0.5 if y == 0 else values[key][dose]
            ax.scatter(x, y, marker="s", s=38, edgecolors=BLUE, linewidths=0.8,
                       facecolors=BLUE if passed else "white")
    ax.set_yticks(range(len(labels)), [label for _, label in labels])
    ax.set_xticks(range(6), ["3", "10", "30", "100", "300", "1,000"])
    ax.set_xlabel("Gemcitabine (nM)")
    ax.invert_yaxis()
    ax.grid(color="#E8EBEE", linewidth=0.55)
    builder.save(fig, "S5", True)


def render_s3(builder, family: str) -> None:
    rows = builder.read("fig6_censoring_curves.csv")
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 3.2), layout="constrained")
    colors = ("#4E575D", "#A2ACB2", "#718995", BLUE, "#655988", GREEN, ORANGE)
    specs = (
        ("A", "med_cens_frac", "Baseline-only signal", "Baseline-only / fixed PI"),
        ("B", "med_ent_frac", "Current-only signal", "Current-only / dynamic PI"),
        ("C", "med_fix_over_dyn", "Fixed / dynamic", "Signal ratio"),
    )
    for ax, (letter, key, title, ylabel) in zip(axes, specs):
        builder.axis(ax, letter, title, ylabel, False)
        ax.set_xlabel("Frame index")
        for dose, color in zip(DOSES, colors):
            batch = sorted((row for row in rows if builder.num(row, "dose") == dose),
                           key=lambda row: builder.num(row, "t"))
            ax.plot([builder.num(row, "t") for row in batch],
                    [builder.num(row, key) for row in batch],
                    lw=1.0, color=color, label=f"{dose:,}" if dose else "Vehicle")
    handles, labels = axes[-1].get_legend_handles_labels()
    fig.legend(handles, labels, title="Dose (nM)", title_fontsize=8.2, fontsize=8.0,
               ncols=7, loc="outside upper center", frameon=False,
               handlelength=1.1, columnspacing=0.75, borderaxespad=0.2)
    builder.save(fig, "S3", True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=builder.SRC)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--font", type=Path, required=True)
    parser.add_argument("--mts-source", type=Path)
    parser.add_argument("--figures", nargs="+", choices=tuple(PANEL_COUNTS),
                        default=list(PANEL_COUNTS),
                        help="Select figures to render; defaults to all candidates")
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    font_manager.fontManager.addfont(str(args.font))
    family = font_manager.FontProperties(fname=str(args.font)).get_name()
    mpl.rcParams.update({
        "font.family": family,
        "font.sans-serif": [family],
        "font.weight": "bold",
        "font.size": 9,
        "axes.labelsize": 9.2,
        "axes.labelweight": "bold",
        "axes.titleweight": "bold",
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
        "legend.fontsize": 8,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "legend.frameon": False,
        "pdf.fonttype": 42,
        "svg.fonttype": "none",
        "savefig.facecolor": "white",
    })
    builder.SRC = args.data_dir

    def save(fig, name, supplementary=False):
        pending = getattr(fig, "_supplementary_legend_entries", [])
        if pending:
            handles, labels = [], []
            seen = set()
            for group_handles, group_labels in pending:
                for handle, label in zip(group_handles, group_labels):
                    if label and label not in seen:
                        handles.append(handle)
                        labels.append(label)
                        seen.add(label)
            if handles:
                fig.legend(handles, labels, loc="outside upper center",
                           ncols=min(5, len(labels)), frameon=False, fontsize=8.0,
                           handlelength=1.15, columnspacing=0.85, borderaxespad=0.2)
        style_figure(fig, family)
        path = args.output_dir / f"{name}.pdf"
        fig.savefig(path, bbox_inches="tight", pad_inches=0.06)
        fig.savefig(path.with_suffix(".svg"), bbox_inches="tight", pad_inches=0.06)
        fig.savefig(path.with_suffix(".png"), dpi=600, bbox_inches="tight", pad_inches=0.06)
        plt.close(fig)
        count = len([text for text in fig.findobj(match=Text) if text.get_gid() == "panel-letter"])
        print(f"{name}: panels={PANEL_COUNTS[name]}; panel_letters={count}; output={path}")

    def capture_axis_legend(ax, *args, **kwargs):
        handles, labels = ax.get_legend_handles_labels()
        if handles:
            entries = getattr(ax.figure, "_supplementary_legend_entries", [])
            entries.append((handles, labels))
            ax.figure._supplementary_legend_entries = entries
        return None

    def axis(ax, letter, title, ylabel="", dosage=True):
        add_panel_header(ax, letter, title, family)
        ax.set_ylabel(ylabel)
        if dosage:
            ax.set_xticks(builder.X, ["Vehicle", "3", "10", "30", "100", "300", "1,000"],
                          rotation=25, ha="right")
            ax.set_xlabel("Gemcitabine (nM)")
        ax.grid(axis="y", color="#E8EBEE", linewidth=0.55)

    builder.axis = axis
    builder.save = save
    original_legend = Axes.legend
    Axes.legend = capture_axis_legend

    selected = args.figures
    if "S3" in selected:
        render_s3(builder, family)
    if "S4" in selected:
        render_s4(args.data_dir, args.output_dir, family)
    if "S5" in selected:
        if args.mts_source is None:
            parser.error("S5 requires --mts-source")
        render_s5(builder, family, args.mts_source)
    for name in ("S7", "S8", "S10", "S11"):
        if name in selected:
            getattr(builder, name.lower())()
    Axes.legend = original_legend
    counts = {name: PANEL_COUNTS[name] for name in selected}
    print(f"Font family={family}; PDF fonttype=42; page_count={len(selected)}; panel_counts={counts}")


if __name__ == "__main__":
    main()
