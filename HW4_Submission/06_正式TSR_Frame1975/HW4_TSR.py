"""Full-frame TSR using the 100 registered frames immediately after frame 1975."""

import argparse
import csv
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

HERE = Path(__file__).resolve().parent
TRIAL = HERE.parent / "05_手腕ROI_TSR_試算"
sys.path.insert(0, str(TRIAL))

from HW4_Wrist_TSR import (
    CENTER, COUNT, DECLARED, DEGREE, RADIUS, REGISTRATION, SHOW,
    blackbody_data, fit_figure, fit_pixels, load_registration, plt,
)
from matplotlib.colors import TwoSlopeNorm
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle


RELEASE_FRAME = 1975
# Adjacent tissue from the original wrist comparison, at the same rows.
TISSUE = (297, 208)
TILE_ROWS = 24
WRIST_COLOR = "#ff70b8"
TISSUE_COLOR = "#51e6d1"
ARRAY_NAMES = ("first_derivative.npy", "second_derivative.npy")


def roi_slice(center):
    x, y = center
    return slice(y-RADIUS, y+RADIUS+1), slice(x-RADIUS, x+RADIUS+1)


def fit_full_images(raw, offsets, output):
    """Fit the established TSR model in row tiles and save complete derivative images."""
    offset = offsets[:, None, None]
    n, height, width = raw.shape
    mask = np.zeros((height, width), dtype=bool)
    total_log_squared_error = 0.
    nonfinite = 0
    nonpositive = 0
    with TemporaryDirectory(dir=output, prefix=".tsr_tiles_") as temporary:
        staging = Path(temporary)
        targets = [np.lib.format.open_memmap(staging/name, mode="w+", dtype=np.float32,
                                             shape=(n, height, width)) for name in ARRAY_NAMES]
        for top in range(0, height, TILE_ROWS):
            rows = slice(top, min(top+TILE_ROWS, height))
            tile = raw[:, rows, :]-offset
            finite = np.isfinite(tile).all(axis=0)
            positive = (tile > 0).all(axis=0)
            nonfinite += np.count_nonzero(~finite)
            nonpositive += np.count_nonzero(finite & ~positive)
            if not np.any(finite & positive):
                for target in targets:
                    target[:, rows, :] = np.nan
                continue
            valid, _, _, _, first, second, rmse = fit_pixels(tile)
            mask[rows, :] = valid
            total_log_squared_error += rmse**2 * n * valid.sum()
            for target, derivative in zip(targets, (first, second)):
                target[:, rows, :] = derivative

        if not mask.any():
            raise RuntimeError("No valid pixel profiles across the 100 frames.")
        for target in targets:
            target.flush()
        del target, targets
        for name in ARRAY_NAMES:
            (staging/name).replace(output/name)
    np.save(output/"valid_pixel_mask.npy", mask, allow_pickle=False)
    derivatives = [np.load(output/name, mmap_mode="r", allow_pickle=False) for name in ARRAY_NAMES]
    rmse = float(np.sqrt(total_log_squared_error/(n*mask.sum())))
    return mask, derivatives, rmse, nonfinite, nonpositive


def contrast_series(stacks, mask):
    roi_masks = [mask[roi_slice(point)] for point in (CENTER, TISSUE)]
    if min(roi.sum() for roi in roi_masks) < 2:
        raise ValueError("The fixed wrist and tissue ROIs need at least two valid pixels each.")
    measures = []
    for stack in stacks:
        values = []
        for point, valid in zip((CENTER, TISSUE), roi_masks):
            y, x = roi_slice(point)
            values.append(stack[:, y, x][:, valid].astype(float))
        wrist, tissue = values
        delta = wrist.mean(axis=1)-tissue.mean(axis=1)
        spread = np.sqrt((wrist.var(axis=1, ddof=1)+tissue.var(axis=1, ddof=1))/2)
        cnr = np.divide(np.abs(delta), spread, where=spread>0, out=np.full_like(spread, np.nan))
        measures.append(np.column_stack((wrist.mean(axis=1), tissue.mean(axis=1), delta, cnr)))
    return np.stack(measures, axis=1), [int(mask.sum()) for mask in roi_masks]


def write_contrast(path, frames, measures):
    names = ["wrist_mean", "tissue_mean", "signed_difference", "cnr"]
    header = ["frame", "relative_frame"]+[
        f"{kind}_{suffix}" for kind in ("original", "first_derivative", "second_derivative")
        for suffix in names
    ]
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(header)
        for relative, (frame, values) in enumerate(zip(frames, measures), start=1):
            writer.writerow([int(frame), relative,
                             *[f"{v:.9g}" if np.isfinite(v) else "" for v in values.ravel()]])


def overlay(ax):
    span = 2*RADIUS+1
    for (x, y), color in ((CENTER, WRIST_COLOR), (TISSUE, TISSUE_COLOR)):
        for edge, lw in (("#17191e", 2.8), (color, 1.3)):
            ax.add_patch(Rectangle((x-RADIUS-.5, y-RADIUS-.5), span, span,
                                   fill=False, edgecolor=edge, lw=lw))


def comparison_figure(output, frames, stacks, valid, zoom=False):
    chosen = np.asarray(SHOW)-1
    section = (slice(181, 232), slice(269, 320)) if zoom else (slice(None), slice(None))
    keep = valid[section]
    view = [np.where(keep, stack[chosen][:, section[0], section[1]], np.nan) for stack in stacks]
    ir_low, ir_high = np.nanpercentile(view[0], [1, 99])
    peaks = [max(float(np.nanpercentile(np.abs(images), 98)), 1e-12) for images in view[1:]]
    cmap_ir = plt.get_cmap("inferno").with_extremes(bad="#252837")
    cmap_diff = plt.get_cmap("RdBu_r").with_extremes(bad="#252837")
    if zoom:
        extent = (section[1].start-.5, section[1].stop-.5,
                  section[0].stop-.5, section[0].start-.5)
    else:
        extent = (-.5, valid.shape[1]-.5, valid.shape[0]-.5, -.5)
    fig, axes = plt.subplots(3, 3, figsize=(11.4, 8.2) if zoom else (11.4, 8.8),
                             layout="constrained")
    titles = ("Original registered IR", "First derivative", "Second derivative")
    labels = ("IR pixel value", "d ln(I) / d ln(t)", "d² ln(I) / d[ln(t)]²")
    for col, (name, label) in enumerate(zip(titles, labels)):
        if col == 0:
            options = dict(cmap=cmap_ir, vmin=ir_low, vmax=ir_high)
        else:
            peak = peaks[col-1]
            options = dict(cmap=cmap_diff, norm=TwoSlopeNorm(0, -peak, peak))
        for row, time_index in enumerate(chosen):
            ax = axes[row, col]
            panel = ax.imshow(view[col][row], extent=extent, interpolation="nearest", **options)
            overlay(ax)
            ax.set_title(f"{name}\nFrame {frames[time_index]} · t = {time_index+1}", fontsize=10)
            if zoom:
                ax.set(xticks=(275, 290, 305), yticks=(185, 200, 215, 230))
            else:
                ax.set_axis_off()
        fig.colorbar(panel, ax=axes[:, col], label=label, shrink=.83, extend="both")
    fig.legend(handles=[Line2D([0], [0], color=WRIST_COLOR, lw=2, label="Wrist hotspot"),
                        Line2D([0], [0], color=TISSUE_COLOR, lw=2, label="Adjacent tissue")],
               ncol=2, loc="outside lower center", frameon=False)
    if zoom:
        title = "Wrist detail at matched frames and coordinates"
        filename = "06b_wrist_comparison.png"
    else:
        title = "Full-frame TSR · first 100 frames after cuff release"
        filename = "06_derivative_comparison.png"
    fig.suptitle(title, fontsize=14)
    fig.savefig(output/filename, dpi=155)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=HERE,
                        help="Directory for figures and derivative arrays (default: %(default)s)")
    args = parser.parse_args()
    aligned = np.load(REGISTRATION/"registered_all.npy", mmap_mode="r", allow_pickle=False)
    if aligned.shape != (2735, 240, 320):
        raise ValueError("Expected the registered 20241211_1 recording.")
    quality, _ = load_registration(REGISTRATION/"tracking.csv", len(aligned), DECLARED)
    start, stop = RELEASE_FRAME+1, RELEASE_FRAME+COUNT+1
    if stop > DECLARED or not quality[start:stop].all():
        raise ValueError("The 100-frame post-release window must fit the header and pass registration QC.")
    frames = np.arange(start, stop)
    blackbody, reference = blackbody_data(len(aligned))
    offsets = blackbody[start:stop]-reference
    if not np.isfinite(offsets).all():
        raise ValueError("The established relative correction needs 100 valid blackbody measurements.")
    raw = aligned[start:stop]
    if raw.shape[0] != COUNT:
        raise ValueError("Expected exactly 100 consecutive frames after release.")

    output = args.output
    figures = output/"figures"
    image_data = output/"derivatives"
    for path in (figures, image_data):
        path.mkdir(parents=True, exist_ok=True)
    print(f"Fitting {COUNT} frames from {start} to {stop-1}, all image pixels in row tiles.", flush=True)
    mask, arrays, rmse, nonfinite, nonpositive = fit_full_images(raw, offsets, image_data)
    np.save(image_data/"frame_indices.npy", frames, allow_pickle=False)

    wrist_y, wrist_x = roi_slice(CENTER)
    wrist_raw = raw[:, wrist_y, wrist_x]
    wrist_corrected = wrist_raw-offsets[:, None, None]
    wrist_valid, t, log_t, fitted, first, second, _ = fit_pixels(wrist_corrected)
    np.testing.assert_array_equal(mask[wrist_y, wrist_x], wrist_valid)
    np.testing.assert_allclose(arrays[0][:, wrist_y, wrist_x], first, rtol=1e-6, atol=1e-10)
    np.testing.assert_allclose(arrays[1][:, wrist_y, wrist_x], second, rtol=1e-6, atol=1e-10)
    fit_figure(figures, (RADIUS, RADIUS), wrist_raw, wrist_corrected, t, log_t, fitted, first, second)
    (figures/"02_wrist_tsr_fit.png").replace(figures/"05_tsr_fit.png")

    stacks = (raw, *arrays)
    measures, roi_counts = contrast_series(stacks, mask)
    write_contrast(output/"contrast_by_frame.csv", frames, measures)
    comparison_figure(figures, frames, stacks, mask)
    comparison_figure(figures, frames, stacks, mask, zoom=True)

    cnr = measures[:, :, 3]
    rows = [
        "Formal full-frame thermal signal reconstruction.",
        "Source: registered_all.npy; original raw recording 20241211_1 (ENVI).",
        f"Release frame: {RELEASE_FRAME} (supplied by user, zero-based).",
        f"First 100 post-release frames: {start}–{stop-1}, inclusive. QC pass: {quality[start:stop].sum()}/{COUNT}.",
        f"Shape of each derivative sequence (frame,y,x): {arrays[0].shape}; staged storage float32.",
        f"Mask: {mask.sum()}/{mask.size} complete positive profiles; {nonfinite} nonfinite or uncovered "
        f"profiles; {nonpositive} finite but nonpositive profiles.",
        f"Degree {DEGREE}; natural logarithms. t=1..{COUNT} relative frames. Sampling rate unknown.",
        f"Blackbody reference median, frames 0–59: {reference:.5f}; window offset range "
        f"{offsets.min():.5f} to {offsets.max():.5f} pixel-value units.",
        f"Log-space RMSE, all valid pixel samples: {rmse:.9g}.",
        f"Wrist center {CENTER} and existing tissue center {TISSUE}, 7×7 each; common valid counts {roi_counts}.",
        "Original CNR uses raw registered IR. Derivative CNR uses TSR from blackbody-offset-corrected float IR.",
        "Triplet order: original IR, first derivative, second derivative.",
        f"Median CNR across {COUNT} frames: {np.nanmedian(cnr, axis=0).round(6).tolist()}.",
        f"Mean CNR across {COUNT} frames: {np.nanmean(cnr, axis=0).round(6).tolist()}.",
        "Frames with derivative CNR above original: "
        f"first {(cnr[:,1]>cnr[:,0]).sum()}/{COUNT}; second {(cnr[:,2]>cnr[:,0]).sum()}/{COUNT}.",
    ]
    for relative in SHOW:
        i = relative-1
        rows.append(f"Frame {frames[i]} (t={relative}): signed differences "
                    f"{measures[i, :, 2].round(8).tolist()}, CNR {cnr[i].round(6).tolist()}.")
    summary = "\n".join(rows)+"\n"
    (output/"Results.txt").write_text(summary, encoding="utf-8")
    print(summary)


if __name__ == "__main__":
    main()
