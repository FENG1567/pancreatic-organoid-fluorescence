#!/usr/bin/env python3
"""Render S9 overlays from the original server-resident BF, PI, and label stacks."""
import argparse
import csv
from pathlib import Path

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.font_manager import FontProperties, findfont, fontManager
from matplotlib.text import Text
import numpy as np
import tifffile


def read_tsv(path):
    with path.open(newline="", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f, delimiter="\t"))


def main():
    p = argparse.ArgumentParser()
    source_data = Path(__file__).resolve().parents[1] / "source_data"
    p.add_argument("--raw", type=Path, required=True)
    p.add_argument("--fields", type=Path, default=source_data / "field_endpoints.tsv")
    p.add_argument("--registration", type=Path, default=source_data / "frame_registration_crop_qc.tsv")
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--font", type=Path, help="Path to a licensed Arial Bold font file")
    a = p.parse_args()
    if a.font is None:
        try:
            a.font = Path(findfont(FontProperties(family="Arial", weight="bold"), fallback_to_default=False))
        except ValueError:
            p.error("Arial Bold was not found. Supply its path with --font.")
    fontManager.addfont(str(a.font))
    family = FontProperties(fname=str(a.font)).get_name()
    mpl.rcParams.update({
        "font.family": family, "font.weight": "bold", "axes.labelweight": "bold",
        "axes.titleweight": "bold", "pdf.fonttype": 42, "ps.fonttype": 42,
        "savefig.facecolor": "white", "axes.linewidth": .8,
    })
    field_rows = read_tsv(a.fields)
    fields = [{"xy": int(r["xy"]), "dose": int(float(r["dose"]))} for r in field_rows]
    if len(fields) != 42 or len({f["xy"] for f in fields}) != 42:
        raise ValueError(f"S9 requires the same 42 unique fields; found {len(fields)}")
    reg = {(int(r["xy"]), int(r["frame"])): r for r in read_tsv(a.registration)}
    overlays = {}
    for f in fields:
        xy = f["xy"]
        stem = f"20210518_U049MIS002_XY{xy:03d}_Z3"
        # Preserve source pixel values, frame selection, downsampling, and overlay construction.
        labels = tifffile.imread(a.raw / f"{stem}_C1_labeled.tif", key=[0, 18]) > 0
        pi = tifffile.imread(a.raw / f"{stem}_C3.tif", key=[0, 18]).astype(np.float64)
        bf = tifffile.imread(a.raw / f"{stem}_C1.tif", key=[0, 18])
        overlays[xy] = {"bf": bf[:, ::2, ::2].copy(), "pi": pi[:, ::2, ::2].astype(np.float32),
                        "mask": labels[:, ::2, ::2].copy()}
    sample_bf = np.concatenate([x["bf"].ravel()[::97] for x in overlays.values()])
    sample_pi = np.concatenate([x["pi"].ravel()[::97] for x in overlays.values()])
    bf_lo, bf_hi = np.quantile(sample_bf, [.01, .995])
    pi_lo, pi_hi = 0., max(1., float(np.quantile(sample_pi, .995)))
    a.output.parent.mkdir(parents=True, exist_ok=True)
    doses = sorted({f["dose"] for f in fields})
    with PdfPages(a.output, metadata={"Title": "Supplementary Figure S9 | BF, PI, and mask overlays",
                                      "Creator": "Python and Matplotlib"}) as pdf:
        for dose in doses:
            batch = [f for f in fields if f["dose"] == dose]
            if len(batch) != 6:
                raise ValueError(f"Expected six S9 fields at {dose} nM; found {len(batch)}")
            fig_w, fig_h = 6.5, 6.58
            panel = 1.50
            fig = plt.figure(figsize=(fig_w, fig_h))
            fig.text(.12 / fig_w, 6.47 / fig_h, f"Fig. S9 | Gemcitabine: {dose} nM",
                     fontsize=13, va="top")
            fig.text(.12 / fig_w, 6.19 / fig_h, "Grayscale: brightfield | Magenta: raw PI",
                     fontsize=9, va="top")
            fig.text(.12 / fig_w, 6.00 / fig_h, "Green: current contour | Dashed cyan: baseline footprint",
                     fontsize=9, va="top")
            for ri, f in enumerate(batch):
                xy = f["xy"]
                arr = overlays[xy]
                pair_left = .12 + (ri % 2) * 3.195
                bottom = .23 + (2 - ri // 2) * 1.94
                for col, ti, hour in ((0, 0, 0), (1, 1, 72)):
                    gray = np.clip((arr["bf"][ti].astype(np.float32) - bf_lo) / max(bf_hi-bf_lo, 1), 0, 1)
                    mag = np.clip((arr["pi"][ti] - pi_lo) / max(pi_hi-pi_lo, 1), 0, 1)
                    rgb = np.repeat((gray * .76)[..., None], 3, axis=2)
                    rgb[..., 0] = np.clip(rgb[..., 0] + .7 * mag, 0, 1)
                    rgb[..., 2] = np.clip(rgb[..., 2] + .7 * mag, 0, 1)
                    left = pair_left + col * 1.565
                    ax = fig.add_axes([left / fig_w, bottom / fig_h, panel / fig_w, panel / fig_h])
                    ax.imshow(rgb, interpolation="none")
                    current = arr["mask"][ti].astype(bool)
                    baseline = arr["mask"][0].astype(bool)
                    if ti:
                        if baseline.any():
                            ax.contour(baseline, levels=[.5], colors=["#00e5ff"], linewidths=.7, linestyles="--")
                        if current.any():
                            ax.contour(current, levels=[.5], colors=["#32ff32"], linewidths=.65, linestyles="-")
                    elif current.any():
                        ax.contour(current, levels=[.5], colors=["#32ff32"], linewidths=.7, linestyles="-")
                    if ti:
                        q = reg[(xy, 18)]
                        dy = f"{float(q['bf_shift_applied_dy_px']):g}"
                        dx = f"{float(q['bf_shift_applied_dx_px']):g}"
                        applied = "applied" if int(q["bf_shift_accepted"]) else "not applied"
                        iou = float(q["registered_baseline_current_iou"])
                        fig.text(pair_left / fig_w, (bottom - .045) / fig_h,
                                 f"Shift ({dy}, {dx}) px · {applied} · IoU {iou:.2f}",
                                 va="top", fontsize=8.5)
                    letter = chr(65 + ri*2 + col)
                    label = f"XY{xy:03d} · {hour} h"
                    y_label = (bottom + panel + .054) / fig_h
                    fig.text((left + .30) / fig_w, y_label, label, va="baseline", fontsize=9)
                    fig.text(left / fig_w, y_label, letter, va="baseline", fontsize=18)
                    ax.set_axis_off()
            for t in fig.findobj(match=Text):
                t.set_fontfamily(family)
                t.set_fontweight("bold")
            pdf.savefig(fig)
            plt.close(fig)
            print(f"PAGE dose={dose} nM fields={len(batch)} panels=12", flush=True)


if __name__ == "__main__":
    main()




