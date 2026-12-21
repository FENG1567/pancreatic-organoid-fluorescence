"""Render the six main exhibits and the observed MTS agreement supplement."""
import argparse
import csv
from collections import defaultdict
from pathlib import Path

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager, transforms
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "data" / "derived"
OUTPUT = ROOT / "outputs"
MTS_SOURCE = None
DOSES = [0, 3, 10, 30, 100, 300, 1000]
X = np.arange(len(DOSES))
BLUE, ORANGE, GREEN, GRAY = "#176487", "#BC5A22", "#477567", "#5C6269"
PANEL_FONT = None


def configure_font(path):
    global PANEL_FONT
    font_manager.fontManager.addfont(str(path))
    family = font_manager.FontProperties(fname=str(path)).get_name()
    PANEL_FONT = font_manager.FontProperties(fname=str(path), size=18)
    mpl.rcParams.update({"font.size": 10.5, "font.family": family, "font.weight": "bold",
                         "axes.labelweight": "bold", "axes.titleweight": "bold", "axes.titlesize": 11.5,
                         "xtick.labelsize": 10, "ytick.labelsize": 10, "legend.fontsize": 9.5,
                         "mathtext.fontset": "custom", "mathtext.rm": f"{family}:bold",
                         "mathtext.bf": f"{family}:bold", "mathtext.default": "bf", "pdf.fonttype": 42,
                         "svg.fonttype": "none", "axes.spines.top": False, "axes.spines.right": False,
                         "legend.frameon": False, "axes.axisbelow": True, "savefig.facecolor": "white"})


def read(filename):
    path = MTS_SOURCE if filename == "MTS_source_replicates.csv" else SRC / filename
    if path is None:
        raise ValueError("This figure or table requires --mts-source.")
    with path.open(encoding="utf-8-sig", newline="") as stream:
        separator = "," if filename.endswith(".csv") else "\t"
        return list(csv.DictReader(stream, delimiter=separator))


def write(filename, rows):
    directory = OUTPUT / "derived"
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / filename).open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, list(rows[0]), delimiter="\t")
        writer.writeheader()
        writer.writerows(rows)


def num(row, key):
    return float(row[key])


def field_groups(rows, key, dose_key="dose"):
    return [[num(row, key) for row in rows if num(row, dose_key) == dose] for dose in DOSES]


def axis(ax, letter, title, ylabel="", dosage=True, rotate=0):
    heading = ax.set_title(title, loc="left", pad=10)
    if letter:
        heading.set_transform(heading.get_transform() +
                              transforms.ScaledTranslation(21 / 72, 0, ax.figure.dpi_scale_trans))
        ax.annotate(letter.upper(), xy=(0, 1), xycoords="axes fraction",
                    xytext=(0, 10), textcoords="offset points", ha="left", va="baseline",
                    fontproperties=PANEL_FONT, annotation_clip=False)
    ax.set_ylabel(ylabel)
    if dosage:
        ax.set_xticks(X, ["Vehicle", "3", "10", "30", "100", "300", "1,000"],
                      rotation=rotate, ha="right" if rotate else "center")
        ax.set_xlabel("Gemcitabine (nM)")
    ax.grid(axis="y", color="#E8EBEE", linewidth=0.55)


def zero(ax, vertical=False):
    (ax.axvline if vertical else ax.axhline)(0, color="#788189", lw=0.65)


def save(fig, name, supplementary=False):
    directory = OUTPUT / ("supplementary/figures" if supplementary else "figures")
    directory.mkdir(parents=True, exist_ok=True)
    fig.savefig(directory / f"{name}.svg", bbox_inches="tight", pad_inches=0.08)
    fig.savefig(directory / f"{name}.pdf", bbox_inches="tight", pad_inches=0.08)
    fig.savefig(directory / f"{name}.png", bbox_inches="tight", pad_inches=0.08, dpi=300)
    plt.close(fig)


def panels(nrows, ncols, figsize, **kwargs):
    fig, axes = plt.subplots(nrows, ncols, figsize=figsize, layout="constrained", **kwargs)
    fig.get_layout_engine().set(w_pad=0.06, h_pad=0.07, wspace=0.04, hspace=0.095)
    return fig, axes


def dose_label(fig, axes, text="Gemcitabine (nM)"):
    for ax in np.asarray(axes).flat:
        ax.set_xlabel("")
    fig.supxlabel(text, fontsize=11, fontweight="bold")


def legend_band(ax, **kwargs):
    return ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.15),
                     borderaxespad=0, handlelength=1.5, columnspacing=0.95,
                     labelspacing=0.35, **kwargs)


def interval(ax, x, point, lo, hi, color, label=None, cap=2, marker="o"):
    ax.errorbar(x, point, yerr=[np.asarray(point) - lo, hi - np.asarray(point)],
                fmt=marker, ms=3.1, elinewidth=0.85, capsize=cap, color=color,
                label=label, zorder=3)


def show_fields(ax, groups, shift=0.0, scale=1.0, color=BLUE, label=None, x_values=X):
    median = [np.median(group) / scale for group in groups]
    for i, group in enumerate(groups):
        jitter = np.linspace(-0.09, 0.09, len(group))
        ax.scatter(x_values[i] + shift + jitter, np.asarray(group) / scale, s=10, alpha=0.55,
                   color=color, edgecolors="none", zorder=2)
    ax.plot(x_values + shift, median, ls="", marker="_", markersize=11, markeredgewidth=2,
            color=color, label=label, zorder=4)


def draw_f4():
    integral = read("group_comparison_5dose.tsv")
    fig, b = panels(1, 1, (7.55, 3.05))
    axis(b, "", "Alternative 72 h PI-integral effects", "72 h effect (scaled PI, ×10³)")
    zero(b)
    for offset, color, label, key, marker in [(-.19, BLUE, "Dynamic", "A1_dyn", "o"),
                                               (0, ORANGE, "Baseline footprint", "A3_fixR", "s"),
                                               (.19, GREEN, "Baseline disks", "A4_disk", "^")]:
        group = sorted((r for r in integral if r["method"] == key), key=lambda r: num(r, "dose"))
        assert len(group) == len(DOSES), (key, len(group))
        point, lo, hi = [np.array([num(r, k) for r in group]) / 1000
                         for k in ("effect_vs_ctrl", "ci_low", "ci_high")]
        interval(b, X + offset, point, lo, hi, color, label, marker=marker)
    fig.legend(*b.get_legend_handles_labels(), loc="outside upper center", ncols=3, handlelength=1.6)
    save(fig, "F4")


def draw_f1():
    by_field = defaultdict(list)
    for row in read("image_19frame_readouts.tsv"):
        by_field[int(row["xy"])].append(row)
    archived = {int(r["xy"]): r for r in read("field_endpoints.tsv")}
    out = []
    for xy, rows in sorted(by_field.items()):
        rows.sort(key=lambda row: num(row, "hour"))
        stack = lambda key: np.array([num(row, key) for row in rows])
        time, entering, censored = map(stack, ("hour", "s_ent", "s_cens"))
        physical = stack("s_fixR") - stack("s_dyn")
        assert time[0] == 0 and time[-1] == 72 and len(rows) == 19
        closure = np.max(np.abs(physical - (censored - entering)))
        assert closure < 1e-7, (xy, closure)
        integrated = np.trapezoid(physical - physical[0], time)
        assert np.isclose(integrated, num(archived[xy], "auc_delta"), rtol=1e-10, atol=1e-6)
        out.append(dict(xy=xy, dose_nm=int(num(rows[0], "dose")),
                        entering_auc=np.trapezoid(entering, time), excluded_auc=np.trapezoid(censored, time),
                        delta_auc=integrated, entering_72h=entering[-1], excluded_72h=censored[-1],
                        delta_72h=physical[-1] - physical[0], max_pixel_identity_residual=closure))
    assert len(out) == 42
    fig, axes = panels(1, 2, (7.75, 3.15), sharey=True)
    a, b = axes
    axis(a, "a", "PI signal unique to each mask", "PI AUC (scaled PI·h, ×10⁶)")
    axis(b, "b", "Fixed minus dynamic within field")
    for ax in axes:
        zero(ax)
    for shift, color, key, label in [(-.16, BLUE, "entering_auc", "Current region only"),
                                      (.16, ORANGE, "excluded_auc", "Baseline footprint only")]:
        show_fields(a, field_groups(out, key, "dose_nm"), shift, 1e6, color, label)
    show_fields(b, field_groups(out, "delta_auc", "dose_nm"), scale=1e6, color=GRAY)
    fig.legend(*a.get_legend_handles_labels(), loc="outside upper center", ncols=2)
    dose_label(fig, axes)
    save(fig, "F1")


def draw_f2():
    fields = read("field_endpoints.tsv")
    intervals = read("paired_fixed_dynamic.tsv")
    assert np.all(np.asarray(DOSES[1:], dtype=float) > 0), "Doses passed to log10 must be strictly positive"
    log_x = np.r_[0, 2 * np.log10(DOSES[1:])]
    fig, axes = panels(2, 2, (7.75, 5.20))
    for row_idx, (key, title, scale, units) in enumerate([
        ("auc", "AUC", 1e6, "Scaled PI·h (×10⁶)"),
        ("endpoint", "72 h", 1e3, "Scaled PI (×10³)"),
    ]):
        a, b = axes[row_idx]
        for ax, label, panel_title in [(a, "ac"[row_idx], "within-field difference"),
                                       (b, "bd"[row_idx], "difference versus vehicle")]:
            axis(ax, label, f"{title}: {panel_title}", units if ax is a else "", False)
            x = log_x if ax is a else log_x[1:]
            ax.set_xticks(x, ["Vehicle" if d == 0 else f"{d:,}" for d in (DOSES if ax is a else DOSES[1:])])
        zero(a)
        zero(b)
        show_fields(a, field_groups(fields, f"{key}_delta"), scale=scale, color=BLUE, x_values=log_x)
        subset = [r for r in intervals if r["family"] == key]
        for i, r in zip(log_x[1:], subset):
            b.vlines(i, num(r, "combined_12_contrasts_95_low") / scale, num(r, "combined_12_contrasts_95_high") / scale,
                     color="#9AA3AD", lw=1.2, label="95% simultaneous (both outcomes)" if r is subset[0] else None)
            b.vlines(i, num(r, "pointwise_95_low") / scale, num(r, "pointwise_95_high") / scale,
                     color=BLUE, lw=2.7, label="95% pointwise" if r is subset[0] else None)
            b.plot(i, num(r, "did_fixed_minus_dynamic") / scale, "o", ms=3.1, color=BLUE)
    fig.legend(*axes[0, 1].get_legend_handles_labels(), loc="outside upper center", ncols=2)
    dose_label(fig, axes, "Gemcitabine (nM, log spacing)")
    save(fig, "F2")


def draw_f3():
    boundary = read("boundary_joint_intervals.tsv")
    series = read("screening_threshold_sensitivity.tsv")
    fig, (a, b) = panels(1, 2, (7.75, 3.75))
    axis(a, "a", "Contour perturbations", "AUC DiD (scaled PI·h, ×10⁶)")
    zero(a)
    for offset, color, edge in zip((-.23, -.075, .075, .23), (GREEN, BLUE, GRAY, ORANGE), (-2, 0, 2, 4)):
        rows = sorted((r for r in boundary if num(r, "boundary_px") == edge), key=lambda r: num(r, "dose_nm"))
        points, lows, highs = [np.array([num(r, k) for r in rows]) / 1e6
                               for k in ("did_fixed_minus_dynamic", "simultaneous_low", "simultaneous_high")]
        interval(a, X[1:] + offset, points, lows, highs, color, f"{edge:+d} px" if edge else "0 px", cap=0)
    a.set_xlim(.6, 6.4)
    legend_band(a, ncols=4)
    axis(b, "b", "Common positive cutoffs", "Effect / pooled vehicle SD")
    zero(b)
    for cutoff in (0.5, 1, 1.5, 2):
        b.axhline(cutoff, lw=0.55, ls=":", color="#A8ACB0")
    for family, color, line in [("auc", BLUE, "-"), ("endpoint", GREEN, "--")]:
        for key, marker, label in [("dynamic", "o", "dynamic"), ("fixed", "s", "fixed")]:
            rows = sorted((r for r in series if r["family"] == family and r["region"] == key
                           and num(r, "threshold_multiplier") == 1), key=lambda r: num(r, "dose_nm"))
            assert len(rows) == 6, (family, key, len(rows))
            points = [num(r, "effect_over_control_scale") for r in rows]
            b.plot(X[1:], points, marker=marker, ms=3.5, ls=line, color=color,
                   markerfacecolor=color if key == "fixed" else "white",
                   label=f"{'AUC' if family == 'auc' else '72 h'} {label}")
    b.set_xlim(.6, 6.4)
    legend_band(b, ncols=2)
    dose_label(fig, (a, b))
    save(fig, "F3")


def draw_f6():
    rows = [r for r in read("deathpro_reference_effects.tsv") if r["reference"] == "all_controls"
            and r["aggregation"] == "pooled_positions"]
    fig, (a, b) = panels(1, 2, (8.25, 3.95))
    axis(a, "a", "DeathPro: 2D monolayers", "Fixed PI effect (×10³ source units)", False)
    a.set_xlabel("Dynamic PI effect (×10³ source units)")
    a.set_xscale("symlog", linthresh=1)
    a.set_yscale("symlog", linthresh=1)
    zero(a)
    zero(a, True)
    for red, face, edge, marker, label in [
        (False, "#AEB8C0", "none", "o", "Other wells"),
        (True, "white", ORANGE, "D", "Opposite signs, cutoff met")]:
        batch = [r for r in rows if bool(int(r["substantive_reversal"])) == red]
        a.scatter([num(r, "effect_dynamic") / 1000 for r in batch],
                  [num(r, "effect_fixed") / 1000 for r in batch], s=19, marker=marker,
                  facecolors=face, edgecolors=edge, linewidths=.9, label=label)
    a.legend(loc="upper center", bbox_to_anchor=(0.5, -0.23), ncols=2,
             handlelength=1.2, columnspacing=0.9, borderaxespad=0)
    projected = read("omezarr_motion.tsv")
    x = [int(r["t"]) for r in projected]
    axis(b, "b", "OME-Zarr: organoid geometry", "Projected area (×10³ pixels)", False)
    b.set_xlabel("Frame index")
    b.yaxis.label.set_color(BLUE)
    b.tick_params(axis="y", colors=BLUE)
    c = b.twinx()
    c.spines["right"].set_visible(True)
    c.set_ylabel("Footprint IoU")
    c.yaxis.label.set_color(ORANGE)
    c.tick_params(axis="y", colors=ORANGE)
    c.set_ylim(.5, 1.04)
    area = b.plot(x, [num(r, "area") / 1000 for r in projected], color=BLUE, marker="o",
                  ms=2.7, markevery=5, label="Projected area")
    iou = c.plot(x, [num(r, "iou") for r in projected], color=ORANGE, ls="--", marker="s",
                 ms=2.7, markevery=5, label="Footprint IoU")
    b.legend(handles=area + iou, loc="upper center", bbox_to_anchor=(0.5, -0.23),
             ncols=2, handlelength=1.4, columnspacing=0.9, borderaxespad=0)
    save(fig, "F6")


def draw_f5():
    published = read("published_readouts.tsv")
    curves = sorted(read("fig1_dose_response.csv"), key=lambda r: num(r, "dose"))
    p95_intervals = sorted((r for r in read("screening_metrics.tsv") if r["readout"] == "P95"),
                           key=lambda r: num(r, "dose"))
    density_intervals = sorted((r for r in read("screening_metrics.tsv") if r["readout"] == "density"),
                                key=lambda r: num(r, "dose"))
    assert len(p95_intervals) == len(DOSES) - 1
    assert len(density_intervals) == len(DOSES) - 1
    assert np.allclose([num(r, "P95") for r in curves[1:]],
                       [num(r, "effect") for r in p95_intervals], rtol=0, atol=0)
    assert np.allclose([num(r, "density") for r in curves[1:]],
                       [num(r, "effect") for r in density_intervals], rtol=0, atol=0)
    fig, axes = panels(2, 3, (8.35, 5.35), sharex=True)
    definitions = [
        ("MTS", "Endpoint MTS", "MTS (recorded scale)", None, 1),
        ("delta_bf_area", "Brightfield area change", "Area (×10³ pixels)", published, 1e3),
        ("delta_pi_area", "PI-positive area change", "Area (×10³ pixels)", published, 1e3),
        ("ratio_pi_bf", "PI-to-brightfield area", "Endpoint area ratio", published, 1),
        ("P95", "Object PI 95th percentile", "72 h effect (PI intensity, ×10³)", None, 1e3),
        ("density", "Field PI density", "72 h effect (scaled PI/px)", None, 1),
    ]
    for letter, ax, (key, title, label, field, scale) in zip("abcdef", axes.flat, definitions):
        axis(ax, letter, title, label, rotate=27)
        if key == "MTS":
            show_fields(ax, field_groups(read("MTS_source_replicates.csv"), "Viability", "Dosage"), color=GRAY)
        elif field:
            show_fields(ax, field_groups(field, key), scale=scale, color=BLUE)
        elif key == "P95":
            values = np.array([num(r, key) for r in curves]) / scale
            ax.plot(X, values, "-", lw=1, color=GREEN, zorder=2)
            ax.plot(X[0], values[0], "o", ms=3.4, color=GREEN, zorder=3)
            point, lo, hi = [np.array([num(r, column) for r in p95_intervals]) / scale
                             for column in ("effect", "ci_low", "ci_high")]
            interval(ax, X[1:], point, lo, hi, GREEN, cap=1)
        elif key == "density":
            values = np.array([num(r, key) for r in curves]) / scale
            ax.plot(X, values, "-", lw=1, color=GREEN, zorder=2)
            ax.plot(X[0], values[0], "o", ms=3.4, color=GREEN, zorder=3)
            point, lo, hi = [np.array([num(r, column) for r in density_intervals]) / scale
                             for column in ("effect", "ci_low", "ci_high")]
            interval(ax, X[1:], point, lo, hi, GREEN, cap=1)
        else:
            ax.plot(X, [num(r, key) / scale for r in curves], "o-", ms=3.4, color=GREEN if key != "MTS" else GRAY)
        if key not in ("MTS", "ratio_pi_bf"):
            zero(ax)
    dose_label(fig, axes)
    save(fig, "F5")


def extra_tables():
    mts = read("MTS_source_replicates.csv")
    groups = field_groups(mts, "Viability", "Dosage")
    if any(len(group) != 3 for group in groups):
        raise ValueError("Expected three MTS observations at each source dose.")
    control = groups[0]
    rows = []
    for dose, vals in zip(DOSES, groups):
        ratios = np.array(vals)[:, None] / np.array(control)[None, :]
        rows.append(dict(dose_nm=dose, n_observations=len(vals), median=np.median(vals),
                         minimum=min(vals), maximum=max(vals),
                         median_over_vehicle_median=np.median(vals) / np.median(control),
                         min_cross_ratio=ratios.min(), max_cross_ratio=ratios.max(),
                         count_cross_ratios_below_0_5=int((ratios < 0.5).sum()),
                         total_cross_ratios=ratios.size))
    write("mts_observed_sensitivity.tsv", rows)
    groups = defaultdict(list)
    for r in read("deathpro_well_position_sensitivity.tsv"):
        groups[(r["reference"], r["aggregation"], r["threshold_fraction"])].append(r)
    rows = []
    for (reference, aggregation, cut), group in groups.items():
        old = [r for r in group if int(r["substantive_reversal_well_medians"])]
        bilateral = [r for r in old if int(r["both_regions_cross_threshold"])]
        stable = [r for r in old if all(int(r[k]) for k in ("pos1_substantive_reversal", "pos2_substantive_reversal"))
                  and all(np.sign(num(r, k)) == np.sign(num(r, "effect_dynamic_well_median"))
                          for k in ("pos1_effect_dynamic", "pos2_effect_dynamic"))]
        rows.append(dict(reference=reference, aggregation=aggregation, threshold_fraction=cut,
                         wells=len(group), historical_max_side_count=len(old), bilateral_count=len(bilateral),
                         same_orientation_in_both_positions_count=len(stable)))
    assert len(rows) == 24
    write("deathpro_bilateral_summary.tsv", rows)



def main():
    global SRC, OUTPUT, MTS_SOURCE
    builds = {"F1": draw_f1, "F2": draw_f2, "F3": draw_f3, "F4": draw_f4,
              "F5": draw_f5, "F6": draw_f6, "tables": extra_tables}
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=SRC)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT)
    parser.add_argument("--mts-source", type=Path)
    parser.add_argument("--font", type=Path, required=True)
    parser.add_argument("figures", nargs="+", choices=tuple(builds))
    args = parser.parse_args()
    SRC, OUTPUT, MTS_SOURCE = args.data_dir, args.output_dir, args.mts_source
    configure_font(args.font)
    for name in args.figures:
        builds[name]()


if __name__ == "__main__":
    main()
