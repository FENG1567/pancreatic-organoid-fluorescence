#!/usr/bin/env python3
"""Render the 108-condition S6 bias map with larger vector type."""
import argparse
import csv
from pathlib import Path

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
from matplotlib.font_manager import FontProperties, fontManager
from matplotlib.patches import Rectangle
from matplotlib.text import Text
import numpy as np

R_LEVELS = [0.4, 0.6, 0.8, 1.0, 1.5, 2.0]
F_LEVELS = [2.0, 4.0]
E_LEVELS = [0, 3, 6]
S_LEVELS = [0, 5, 15]
CONDITION_COLUMNS = ("r", "f", "e", "s")
METRIC_COLUMNS = ("dyn_bias", "fix_bias", "p95_ratio")


def read_table(path):
    with path.open(newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f, delimiter="\t")
        required = set(CONDITION_COLUMNS + METRIC_COLUMNS)
        if not required.issubset(reader.fieldnames or []):
            raise ValueError(f"Missing columns: {sorted(required - set(reader.fieldnames or []))}")
        records = {}
        for row in reader:
            key = (float(row["r"]), float(row["f"]), int(row["e"]), int(row["s"]))
            if key in records:
                raise ValueError(f"Duplicate S6 condition: {key}")
            records[key] = {m: float(row[m]) for m in METRIC_COLUMNS}
    expected = {(r, f, e, s) for r in R_LEVELS for f in F_LEVELS for e in E_LEVELS for s in S_LEVELS}
    if records.keys() != expected:
        raise ValueError(f"S6 grid mismatch; missing={sorted(expected-records.keys())}; unexpected={sorted(records.keys()-expected)}")
    return records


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
    records = read_table(a.data)
    columns = [(r, f) for r in R_LEVELS for f in F_LEVELS]
    rows = [(e, s) for e in E_LEVELS for s in S_LEVELS]
    x_edges = np.arange(len(columns) + 1)
    y_edges = np.arange(len(rows) + 1)
    x_centres = np.arange(len(columns)) + .5
    y_centres = np.arange(len(rows)) + .5
    row_labels = [f"e={e}, s={s}" for e, s in rows]
    col_labels = [f"r={r:g}\nf={f:g}" for r, f in columns]
    p95 = np.asarray([r["p95_ratio"] for r in records.values()])
    if not np.all(np.round(p95, 2) == 1.0):
        raise ValueError("S6 P95/true-density ratio no longer rounds to 1.00 for every condition")
    fig = plt.figure(figsize=(10.8, 8.2))
    grid = fig.add_gridspec(3, 2, width_ratios=(1., .032), height_ratios=(1., 1., .28),
                            left=.16, right=.975, top=.965, bottom=.065, hspace=.50, wspace=.12)
    panel_specs = [("dyn_bias", "Dynamic-mask integral relative bias"),
                   ("fix_bias", "Fixed-mask integral relative bias")]
    highlighted = {"dyn_bias": (0.4, 2.0, 6, 0), "fix_bias": (2.0, 2.0, 0, 0)}
    norm = TwoSlopeNorm(vmin=-60., vcenter=0., vmax=10.)
    mesh = None
    for i, (metric, title) in enumerate(panel_specs):
        ax = fig.add_subplot(grid[i, 0])
        vals = np.asarray([[records[(r, f, e, s)][metric] for r, f in columns] for e, s in rows]) * 100.
        mesh = ax.pcolormesh(x_edges, y_edges, vals, cmap="RdBu_r", norm=norm, shading="flat",
                             edgecolors="white", linewidth=.45, rasterized=False)
        ax.set_ylim(len(rows), 0)
        ax.set_xlim(0, len(columns))
        ax.set_xticks(x_centres, labels=col_labels, fontsize=10.5)
        ax.set_yticks(y_centres, labels=row_labels, fontsize=10.5)
        ax.tick_params(axis="x", length=0, pad=4)
        ax.tick_params(axis="y", length=0, pad=5)
        ax.set_title(title, loc="left", fontsize=12.5, pad=6)
        ax.text(-.095, 1.035, chr(65+i), transform=ax.transAxes, ha="left", va="bottom",
                fontsize=18, fontweight="bold", clip_on=False)
        ax.set_ylabel("Mask error e (px), shift s (px)", fontsize=10.5, labelpad=8)
        key = highlighted[metric]
        ri, ci = rows.index((key[2], key[3])), columns.index((key[0], key[1]))
        value = records[key][metric] * 100.
        red, green, blue, _ = mesh.cmap(norm(value))
        luminance = .2126*red + .7152*green + .0722*blue
        color = "#ffffff" if luminance < .48 else "#202020"
        ax.text(ci+.5, ri+.5, f"{value:+.1f}%".replace("-", "−"), ha="center", va="center",
                fontsize=9.5, fontweight="bold", color=color, clip_on=True)
        ax.add_patch(Rectangle((ci, ri), 1, 1, fill=False, edgecolor="#111111", linewidth=1.5, zorder=5))
    cax = fig.add_subplot(grid[0:2, 1])
    cb = fig.colorbar(mesh, cax=cax)
    cb.solids.set_rasterized(False)
    cb.ax.tick_params(labelsize=10, length=3, pad=3)
    cb.set_label("Relative integral bias (%)", fontsize=10, labelpad=5)
    cb.set_ticks([-60, -40, -20, 0, 10])
    cb.set_ticklabels(["−60", "−40", "−20", "0", "+10"])
    axc = fig.add_subplot(grid[2, 0])
    axc.axis("off")
    axc.text(0.0, .72, "P95 intensity / true-density ratio", fontsize=12.5, fontweight="bold", ha="left", va="center")
    axc.text(-.095, .72, "C", fontsize=18, fontweight="bold", ha="left", va="center", clip_on=False)
    axc.text(0.0, .15, "Ratio rounds to 1.00 in all 108 model conditions",
             fontsize=10.5, fontweight="bold", ha="left", va="center")
    for t in fig.findobj(match=Text):
        t.set_fontfamily(family)
        t.set_fontweight("bold")
    a.output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(a.output, bbox_inches="tight", pad_inches=.10, metadata={
        "Title": "Supplementary Figure S6 | Synthetic mask-bias map",
        "Subject": "All 108 conditions, both shared-scale bias heatmaps, highlighted examples, and P95 ratio statement retained",
        "Creator": "Python and Matplotlib",
    })
    fig.savefig(a.output.with_suffix(".png"), dpi=240, bbox_inches="tight", pad_inches=.10)
    plt.close(fig)
    print("conditions=108; panels=A dynamic bias, B fixed bias, C P95/true-density ratio", flush=True)
    print(f"dynamic_highlight_pct={records[(.4,2.,6,0)]['dyn_bias']*100:.3f}; fixed_highlight_pct={records[(2.,2.,0,0)]['fix_bias']*100:.3f}; pdf={a.output}", flush=True)


if __name__ == "__main__":
    main()
