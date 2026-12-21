#!/usr/bin/env python3
"""Re-export S1 at 165 mm with reader-facing labels and unchanged values."""

import argparse
import csv
from pathlib import Path

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties, fontManager
from matplotlib.text import Text
import numpy as np


SCENARIOS = [
    ("stable", "Stable configuration"),
    ("shrink_mask_follows", "Shrinkage /\nmatching contour"),
    ("shrink_mask_eroded2px", "Shrinkage /\ncontour eroded by 2 px"),
    ("complete_dropout", "Complete mask\nexclusion"),
    ("new_object_outside", "New object outside\nbaseline region"),
    ("bg_drift_only", "Background drift only"),
]
METHODS = [
    ("A1_dyn", "Dynamic", "#D17A00"),
    ("A3_fix", "Baseline", "#2677A8"),
    ("A2_whole", "Whole field", "#7D858D"),
]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--preview", type=Path, required=True)
    parser.add_argument("--font", type=Path, required=True)
    args = parser.parse_args()

    fontManager.addfont(str(args.font))
    family = FontProperties(fname=str(args.font)).get_name()
    mpl.rcParams.update({
        "font.family": family,
        "font.weight": "bold",
        "axes.labelweight": "bold",
        "axes.titleweight": "bold",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "savefig.facecolor": "white",
        "axes.linewidth": 0.8,
        "axes.spines.top": False,
        "axes.spines.right": False,
    })

    with args.data.open(newline="", encoding="utf-8-sig") as handle:
        rows = list(csv.DictReader(handle))
    expected_scenarios = [key for key, _ in SCENARIOS]
    expected_methods = [key for key, _, _ in METHODS]
    observed_scenarios = list(dict.fromkeys(row["scenario"] for row in rows))
    observed_methods = list(dict.fromkeys(row["method"] for row in rows))
    if len(rows) != 18 or observed_scenarios != expected_scenarios or observed_methods != expected_methods:
        raise ValueError(
            f"Unexpected S1 table: rows={len(rows)}, scenarios={observed_scenarios}, "
            f"methods={observed_methods}"
        )

    width_mm = 165.0
    height_mm = width_mm * 7.3 / 10.4
    fig, axes = plt.subplots(
        2, 3, figsize=(width_mm / 25.4, height_mm / 25.4), sharey=True
    )
    fig.subplots_adjust(
        left=0.13, right=0.99, top=0.83, bottom=0.21,
        wspace=0.18, hspace=0.90,
    )

    for index, (axis, (scenario, title)) in enumerate(zip(axes.flat, SCENARIOS)):
        subset = [row for row in rows if row["scenario"] == scenario]
        values = {row["method"]: float(row["bias"]) for row in subset}
        if set(values) != set(expected_methods) or len(subset) != len(METHODS):
            raise ValueError(f"Incomplete S1 values for {scenario}")
        bar_values = [values[method] for method, _, _ in METHODS]
        axis.bar(
            np.arange(len(METHODS)), bar_values,
            color=[color for _, _, color in METHODS], width=0.65,
        )
        axis.axhline(0, color="#50575E", lw=0.75)
        axis.set_title(title, loc="left", fontsize=9.2, pad=5)
        axis.text(
            0.0, 1.30, chr(65 + index), transform=axis.transAxes,
            ha="left", va="bottom", fontsize=18, fontweight="bold",
            clip_on=False,
        )
        axis.set_xticks(np.arange(len(METHODS)))
        axis.set_xticklabels(
            ["Dynamic", "Baseline", "Whole\nfield"],
            rotation=0, ha="center",
        )
        axis.set_xlim(-0.5, len(METHODS) - 0.5)
        axis.tick_params(axis="both", labelsize=8.2, pad=3, length=3)
        axis.grid(axis="y", color="#E6E8EB", linewidth=0.6, zorder=0)
        axis.set_axisbelow(True)

    axes[0, 0].set_ylabel("Bias (source units)", fontsize=9.2, labelpad=5)
    axes[1, 0].set_ylabel("Bias (source units)", fontsize=9.2, labelpad=5)
    for text in fig.findobj(match=Text):
        text.set_fontfamily(family)
        text.set_fontweight("bold")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.preview.parent.mkdir(parents=True, exist_ok=True)
    metadata = {
        "Title": "Supplementary Figure S1 | Synthetic illustrations",
        "Subject": "Six existing geometric scenarios; original values, method order, and shared scale retained",
        "Creator": "Python and Matplotlib",
    }
    # Keep the page exactly 165 mm wide; the layout uses figure margins rather than cropping.
    fig.savefig(args.output, metadata=metadata)
    fig.savefig(args.preview, dpi=240, metadata=metadata)
    plt.close(fig)
    print(
        f"scenarios={len(SCENARIOS)} rows={len(rows)} methods={expected_methods} "
        f"width_mm={width_mm:.1f} pdf={args.output} preview={args.preview}",
        flush=True,
    )


if __name__ == "__main__":
    main()
