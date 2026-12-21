"""Document the adopted release frame and compare TSR with and without blackbody correction."""

import argparse
import csv
from pathlib import Path

import numpy as np
from matplotlib.colors import TwoSlopeNorm

from HW4_TSR import (
    COUNT, DECLARED, HERE, REGISTRATION, RELEASE_FRAME, SHOW, ARRAY_NAMES,
    blackbody_data, contrast_series, fit_full_images, load_registration, overlay,
    plt, write_contrast,
)


THERMAL_ONSET = 1962
WRIST = HERE.parent / "04_時間差分與釋放候選" / "roi_time_series.csv"


def wrist_curve(size):
    with WRIST.open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    if len(rows) != size or any(int(row["frame"]) != i for i, row in enumerate(rows)):
        raise ValueError("Wrist CSV does not match the aligned data.")
    columns = ("wrist_raw", "wrist_raw_smoothed", "wrist_minus_blackbody",
               "wrist_minus_blackbody_smoothed")
    samples = np.array([[float(r[k]) if r[k] else np.nan for k in columns] for r in rows])
    return samples


def release_figure(output, wrist, reference, frames):
    fig, axes = plt.subplots(2, 2, figsize=(12.6, 7.1), layout="constrained")
    n = np.arange(len(wrist))
    for row, (measured, smooth, color, ylabel) in enumerate([
        (wrist[:, 0], wrist[:, 1], "#9e4779", "Registered IR pixel value"),
        (wrist[:, 2]+reference, wrist[:, 3]+reference, "#197e87", "Offset-corrected pixel value"),
    ]):
        for col, ax in enumerate(axes[row]):
            limits = (0, len(wrist)-1) if col == 0 else (1950, 2115)
            selected = slice(limits[0], limits[1]+1)
            ax.axvspan(frames[0]-.5, frames[-1]+.5, color="#f4be52", alpha=.31,
                       label=f"TSR frames {frames[0]}–{frames[-1]}")
            ax.axvspan(DECLARED-.5, len(wrist)-.5, color="#cbd2df", alpha=.45)
            ax.axvline(RELEASE_FRAME, color="#941f39", linewidth=1.6,
                       label=f"Adopted release: {RELEASE_FRAME}")
            if col == 1:
                ax.axvline(THERMAL_ONSET, color="#52677f", linestyle="--", linewidth=1.15,
                           label=f"Smoothed thermal onset: {THERMAL_ONSET}")
            ax.plot(n[selected], measured[selected], color=color, alpha=.42, lw=.8,
                    label="Measured values")
            ax.plot(n[selected], smooth[selected], color=color, lw=1.45, label="31-frame fit")
            ax.set(xlim=limits, ylabel=ylabel, xlabel="Frame index (zero-based)")
            ax.grid(alpha=.17)
            ax.legend(fontsize=7.4, loc="best", ncol=2 if col == 0 else 1)
            if row == 0:
                ax.set_title("Full wrist series" if col == 0 else "Detail · frames 1950–2115")
    fig.suptitle("Wrist ROI · adopted cuff-release frame and thermal response", fontsize=14)
    fig.savefig(output/"04_release_decision.png", dpi=165)
    plt.close(fig)


def comparison_maps(output, aligned, uncorrected, corrected, valid, frames, zoom):
    times = np.array(SHOW)-1
    roi = (slice(181, 232), slice(269, 320)) if zoom else (slice(None), slice(None))
    keep = valid[roi]
    view = [np.where(keep, stack[times][:, roi[0], roi[1]], np.nan)
            for stack in (aligned, uncorrected[0], corrected[0], uncorrected[1], corrected[1])]
    ir_low, ir_high = np.nanpercentile(view[0], [1, 99])
    scales = [max(float(np.nanpercentile(np.abs(np.stack(view[a:b])), 98)), 1e-12)
              for a, b in ((1, 3), (3, 5))]
    if zoom:
        extent = (roi[1].start-.5, roi[1].stop-.5, roi[0].stop-.5, roi[0].start-.5)
    else:
        extent = (-.5, valid.shape[1]-.5, valid.shape[0]-.5, -.5)
    cmap_ir = plt.get_cmap("inferno").with_extremes(bad="#252837")
    cmap_diff = plt.get_cmap("RdBu_r").with_extremes(bad="#252837")
    opts = [
        dict(cmap=cmap_ir, vmin=ir_low, vmax=ir_high),
        *(dict(cmap=cmap_diff, norm=TwoSlopeNorm(0, -scale, scale))
          for scale in (scales[0], scales[0], scales[1], scales[1])),
    ]
    names = ("Original IR", "D1 · no correction", "D1 · corrected",
             "D2 · no correction", "D2 · corrected")
    fig, axes = plt.subplots(3, 5, figsize=(15, 8.6), layout="constrained")
    for col, images in enumerate(view):
        for row, i in enumerate(times):
            ax = axes[row, col]
            panel = ax.imshow(images[row], extent=extent, interpolation="nearest", **opts[col])
            overlay(ax)
            if zoom:
                ax.set(xticks=(275, 295, 315), yticks=(185, 205, 225))
            else:
                ax.set_axis_off()
            ax.set_title(f"{names[col]}\nFrame {frames[i]} · t={i+1}", fontsize=9.4)
        if col in (0, 2, 4):
            group = axes[:, col] if col == 0 else axes[:, col-1:col+1]
            label = ("IR pixel value", "d ln(I) / d ln(t)", "d² ln(I) / d[ln(t)]²")[col//2]
            fig.colorbar(panel, ax=group, label=label, shrink=.77, extend="both")
    title = "Wrist detail" if zoom else "Full-image TSR"
    fig.suptitle(f"{title} · blackbody offset comparison · shared scales for each derivative order")
    name = "02_wrist_derivative_comparison.png" if zoom else "01_full_derivative_comparison.png"
    fig.savefig(output/name, dpi=150)
    plt.close(fig)


def compare_curves(output, frames, uncorrected, corrected):
    fig, axes = plt.subplots(2, 1, figsize=(10.4, 6.1), layout="constrained", sharex=True)
    for order, ax in enumerate(axes, start=1):
        ax.plot(frames, corrected[:, 0, 3], color="#626871", linestyle=":",
                label="Original registered IR", linewidth=1.2)
        ax.plot(frames, uncorrected[:, order, 3], color="#8966b6",
                label="No blackbody correction", linewidth=1.4)
        ax.plot(frames, corrected[:, order, 3], color="#117d86",
                label="Blackbody corrected", linewidth=1.25, linestyle="--")
        ax.set(title=f"Order {order} · wrist versus existing tissue control", ylabel="CNR")
        ax.legend(loc="best", ncol=3, fontsize=8)
        ax.grid(alpha=.20)
    axes[-1].set_xlabel("Frame index (zero-based)")
    fig.savefig(output/"03_cnr_comparison.png", dpi=160)
    plt.close(fig)


def joint_summary(output, frames, uncorrected, corrected, rmse, n_valid):
    unc = uncorrected[:, :, 3]
    cor = corrected[:, :, 3]
    values = np.column_stack((cor[:, 0], unc[:, 1], cor[:, 1], unc[:, 2], cor[:, 2]))
    with (output/"cnr_comparison.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["frame", "relative_frame", "original_cnr",
                         "first_no_correction_cnr", "first_corrected_cnr",
                         "second_no_correction_cnr", "second_corrected_cnr"])
        for i, (frame, row) in enumerate(zip(frames, values), start=1):
            writer.writerow([int(frame), i, *[f"{v:.9g}" if np.isfinite(v) else "" for v in row]])
    rows = [
        f"Release {RELEASE_FRAME} adopted by manual judgment; no synchronized release log.",
        f"Smoothed wrist thermal onset {THERMAL_ONSET}; rate from the 31-frame fit.",
        f"Common 100-frame interval {frames[0]}–{frames[-1]}, same wrist and tissue ROIs, masks and polynomial degree.",
        f"Valid profiles in both methods: {n_valid}; uncorrected log-space RMSE: {rmse:.9g}.",
        "CNR column order: original IR, first uncorrected, first corrected, second uncorrected, second corrected.",
        f"100-frame median CNR: {np.nanmedian(values, axis=0).round(6).tolist()}",
        f"100-frame mean CNR: {np.nanmean(values, axis=0).round(6).tolist()}",
        "Frames out of 100 where derivative CNR exceeds original IR: "
        f"{np.count_nonzero(values[:,1:] > values[:,[0]], axis=0).tolist()} "
        "(first uncorrected, first corrected, second uncorrected, second corrected).",
    ]
    for t in SHOW:
        rows.append(f"Frame {frames[t-1]} (t={t}): {values[t-1].round(6).tolist()}")
    result = "\n".join(rows)+"\n"
    (output/"Comparison_Results.txt").write_text(result, encoding="utf-8")
    print(result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=HERE,
                        help="Directory for supplements; formal inputs stay in the default folder")
    args = parser.parse_args()
    aligned = np.load(REGISTRATION/"registered_all.npy", mmap_mode="r", allow_pickle=False)
    quality, _ = load_registration(REGISTRATION/"tracking.csv", len(aligned), DECLARED)
    start = RELEASE_FRAME+1
    stop = start+COUNT
    window = aligned[start:stop]
    frames = np.arange(start, stop)
    formal = HERE/"derivatives"
    if stop > DECLARED or not quality[start:stop].all() or not np.array_equal(
        frames, np.load(formal/"frame_indices.npy", allow_pickle=False)
    ):
        raise ValueError("The designated window must match the QC-passing formal TSR frames.")
    formal_valid = np.load(formal/"valid_pixel_mask.npy", allow_pickle=False)
    existing = [np.load(formal/name, mmap_mode="r", allow_pickle=False) for name in ARRAY_NAMES]
    if any(stack.shape != window.shape for stack in existing):
        raise ValueError("The formal derivative arrays do not match the aligned window.")

    figures = args.output/"figures"
    supplemental = args.output/"without_blackbody"
    derivative_dir = supplemental/"derivatives"
    figures.mkdir(parents=True, exist_ok=True)
    derivative_dir.mkdir(parents=True, exist_ok=True)
    _, reference = blackbody_data(len(aligned))
    release_figure(figures, wrist_curve(len(aligned)), reference, frames)

    print("Fitting the same registered frames without blackbody offset correction.", flush=True)
    raw_valid, derivatives, rmse, _, _ = fit_full_images(window, np.zeros(COUNT), derivative_dir)
    if not np.array_equal(formal_valid, raw_valid):
        raise RuntimeError("Formal and uncorrected runs must have identical valid-pixel masks here.")
    np.save(derivative_dir/"frame_indices.npy", frames, allow_pickle=False)
    uncorrected, _ = contrast_series((window, *derivatives), raw_valid)
    corrected, _ = contrast_series((window, *existing), formal_valid)
    np.testing.assert_array_equal(uncorrected[:, 0], corrected[:, 0])
    write_contrast(supplemental/"contrast_by_frame.csv", frames, uncorrected)

    comparison_maps(supplemental, window, derivatives, existing, raw_valid, frames, zoom=False)
    comparison_maps(supplemental, window, derivatives, existing, raw_valid, frames, zoom=True)
    compare_curves(supplemental, frames, uncorrected, corrected)
    joint_summary(supplemental, frames, uncorrected, corrected, rmse, raw_valid.sum())


if __name__ == "__main__":
    main()
