"""Plot the interval, background and external time-series supplements."""
import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

SRC = Path(__file__).resolve().parents[1] / "data" / "derived"
X = np.arange(7)
DOSES = [0, 3, 10, 30, 100, 300, 1000]
BLUE, ORANGE, GREEN, GRAY = "#176487", "#BC5A22", "#477567", "#5C6269"


def read(filename):
    with (SRC / filename).open(encoding="utf-8-sig", newline="") as stream:
        separator = "," if filename.endswith(".csv") else "\t"
        return list(csv.DictReader(stream, delimiter=separator))


def num(row, key):
    return float(row[key])


def zero(ax, vertical=False):
    (ax.axvline if vertical else ax.axhline)(0, color="#788189", lw=0.65)


def interval(ax, x, point, lo, hi, color, label=None, cap=2):
    ax.errorbar(x, point, yerr=[np.asarray(point) - lo, hi - np.asarray(point)],
                fmt="o", ms=3.1, elinewidth=0.85, capsize=cap, color=color,
                label=label, zorder=3)


def s7():
    rows = read("paired_fixed_dynamic.tsv")
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.0), layout="constrained")
    for ax, letter, family, title, scale, unit in [
        (axes[0], "a", "auc", "AUC", 1e6, "DiD (scaled PI·h, ×10⁶)"),
        (axes[1], "b", "endpoint", "72 h", 1e3, "DiD (scaled PI, ×10³)"),
    ]:
        axis(ax, letter, title, unit)
        zero(ax)
        batch = [r for r in rows if r["family"] == family]
        for i, r in enumerate(batch, 1):
            for offset, prefix, color, label in [
                (-.1, "within_family", BLUE, "Within outcome"),
                (.1, "combined_12_contrasts", ORANGE, "Both outcomes"),
            ]:
                ax.vlines(i + offset, num(r, f"{prefix}_95_low") / scale,
                          num(r, f"{prefix}_95_high") / scale, color=color, lw=1.5,
                          label=label if i == 1 else None)
                ax.plot(i + offset, num(r, "did_fixed_minus_dynamic") / scale, "o", ms=3, color=color)
        ax.set_xlim(.6, 6.4)
        ax.legend(fontsize=6.5)
    save(fig, "S7", True)


def s8():
    rows = read("group_sensitivity.tsv")
    accepted = read("brightfield_translation_qc.tsv")
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.2, 3.1), layout="constrained")
    axis(a, "a", "Background and mask translation", "AUC DiD (scaled PI·h, ×10⁶)")
    zero(a)
    for offset, key, color, label in [
        (-.28, "surface10", "#A2ACB2", "10 px block"),
        (-.14, "surface20", BLUE, "20 px block"),
        (0, "surface30", GRAY, "30 px block"),
        (.14, "scalar_farfield30", ORANGE, "Far-field scalar"),
        (.28, "surface20_bf_shift", GREEN, "Partial translation"),
    ]:
        batch = sorted((r for r in rows if r["method"] == key), key=lambda r: num(r, "dose_nm"))
        point, lo, hi = [np.array([num(r, k) for r in batch]) / 1e6
                         for k in ("did_fixed_minus_dynamic", "pointwise_low", "pointwise_high")]
        interval(a, X[1:] + offset, point, lo, hi, color, label, cap=0)
    a.set_xlim(.6, 6.4)
    a.legend(fontsize=6, ncols=2)
    axis(b, "b", "Frames eligible for translation", "Post-baseline frames (%)")
    fractions = []
    for dose in DOSES:
        batch = [r for r in accepted if num(r, "dose_nm") == dose and num(r, "frame") > 0]
        fractions.append(np.mean([num(r, "accepted_translation") for r in batch]) * 100)
    b.bar(X, fractions, color=GREEN, width=.57)
    b.set_ylim(0, 100)
    fig.align_xlabels((a, b))
    save(fig, "S8", True)


def s10():
    rows = read("background_joint_intervals.tsv")
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.05), layout="constrained")
    for ax, family, letter, title, scale, unit in [
        (axes[0], "auc", "a", "AUC", 1e6, "DiD (scaled PI·h, ×10⁶)"),
        (axes[1], "endpoint", "b", "72 h", 1e3, "DiD (scaled PI, ×10³)"),
    ]:
        axis(ax, letter, title, unit)
        zero(ax)
        for offset, key, color, label in [
            (-.13, "current_mask", GRAY, "Current-mask background"),
            (.13, "fixed_union", BLUE, "Fixed-union background"),
        ]:
            batch = [r for r in rows if r["family"] == family and r["background"] == key]
            point, lo, hi = [np.array([num(r, k) for r in batch]) / scale
                             for k in ("did", "simultaneous_24_low", "simultaneous_24_high")]
            interval(ax, X[1:] + offset, point, lo, hi, color, label, cap=0)
        ax.set_xlim(.6, 6.4)
        ax.legend(fontsize=6.4)
    save(fig, "S10", True)


def s11():
    rows = read("oseg2_pixel_region_check.tsv")
    methods = sorted({r["baseline_mask_method"] for r in rows})
    assert len(rows) == 24 and len(methods) == 2, (len(rows), methods)
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.85), layout="constrained", sharey=True)
    for ax, well, letter, title in zip(axes, ("C02", "C03"), "ab", ("C02, 0 Gy", "C03, 1 Gy")):
        axis(ax, letter, title, "Dynamic-to-fixed NucView sum ratio" if well == "C02" else "", False)
        ax.axhline(1, color="#788189", lw=.65)
        for key in methods:
            batch = [r for r in rows if r["well"] == well and r["baseline_mask_method"] == key]
            assert len(batch) == 6, (well, key)
            common_day6 = int(batch[0]["baseline_bf_frame_1based"]) == 3
            x = [num(r, "culture_day_from_figure_code") for r in batch]
            ax.plot(x, [num(r, "dynamic_over_fixed_sum") for r in batch],
                    marker="s" if common_day6 else "o", ms=3.5,
                    color=GREEN if common_day6 else BLUE, linestyle="--" if common_day6 else "-",
                    label="Day 6 footprint" if common_day6 else "First acquired footprint")
        ax.set_xticks(x)
        ax.set_xlabel("Culture day")
    axes[0].legend(fontsize=6.4)
    save(fig, "S11", True)
