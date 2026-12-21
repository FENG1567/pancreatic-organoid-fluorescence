#!/usr/bin/env python3
"""Render S2 from the deposited distance-band PI table with larger vector type."""
import argparse
import csv
from pathlib import Path

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties, fontManager
from matplotlib.text import Text
import numpy as np

BANDS = ("m0_2", "m2_5", "m5_10", "m10_20")
LABELS = ("0–2 px", "2–5 px", "5–10 px", "10–20 px")
DOSES = (0, 30, 100, 300, 1000)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--font", type=Path, required=True)
    a = p.parse_args()
    fontManager.addfont(str(a.font))
    family = FontProperties(fname=str(a.font)).get_name()
    mpl.rcParams.update({
        "font.family": family, "font.weight": "bold", "axes.labelweight": "bold",
        "axes.titleweight": "bold", "pdf.fonttype": 42, "ps.fonttype": 42,
        "savefig.facecolor": "white", "axes.linewidth": .8,
        "axes.spines.top": False, "axes.spines.right": False,
    })
    with a.data.open(newline="", encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    fig, ax = plt.subplots(figsize=(9.4, 5.9))
    fig.subplots_adjust(left=.13, right=.985, top=.88, bottom=.18)
    for dose in DOSES:
        matches = [r for r in rows if float(r["dose"]) == dose]
        if len(matches) != 1:
            raise ValueError(f"Expected one S2 row for dose={dose}; found {len(matches)}")
        row = matches[0]
        vals = [float(row[k]) for k in BANDS]
        ax.plot(np.arange(len(BANDS)), vals, marker="o", ms=6, lw=1.8,
                label=f"{dose:,} nM" if dose else "vehicle")
    ax.set_xticks(np.arange(len(BANDS)), LABELS)
    ax.set_xlabel("Distance band from the mask boundary", fontsize=12)
    ax.set_ylabel("Mean background-corrected PI (source units)", fontsize=12)
    ax.legend(ncol=3, frameon=False, loc="upper right", fontsize=10)
    ax.text(-.075, 1.02, "A", transform=ax.transAxes, ha="left", va="bottom",
            fontsize=18, fontweight="bold", clip_on=False)
    ax.grid(axis="y", color="#E6E8EB", linewidth=.65)
    ax.set_axisbelow(True)
    ax.tick_params(axis="both", labelsize=10, pad=5, length=3)
    for t in fig.findobj(match=Text):
        t.set_fontfamily(family)
        t.set_fontweight("bold")
    a.output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(a.output, bbox_inches="tight", pad_inches=.08, metadata={
        "Title": "Supplementary Figure S2 | Distance-band PI among excluded pixels",
        "Subject": "Deposited distance-band values and the original plotted doses retained",
        "Creator": "Python and Matplotlib",
    })
    fig.savefig(a.output.with_suffix(".png"), dpi=240, bbox_inches="tight", pad_inches=.08)
    plt.close(fig)
    print(f"doses={DOSES} bands={BANDS} pdf={a.output}", flush=True)


if __name__ == "__main__":
    main()
