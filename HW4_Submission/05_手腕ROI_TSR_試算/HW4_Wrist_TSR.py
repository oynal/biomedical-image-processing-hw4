"""Exploratory per-pixel TSR of the single selected wrist ROI."""

import argparse
import csv
import sys
from pathlib import Path

import numpy as np
from scipy.signal import savgol_filter

HERE = Path(__file__).resolve().parent
ROI_STAGE = HERE.parent / "02_藍框熱區"
sys.path.insert(0, str(ROI_STAGE))
from HW4_Blue_ROI import REGISTRATION, load_registration, plt

from matplotlib.colors import TwoSlopeNorm
from matplotlib.patches import Rectangle


CENTER = (309, 208)
RADIUS = 3
COUNT = 100
DEGREE = 4
SMOOTH = 31
MIN_POSITIVE = 20
ONSET_SEARCH = (1950, 2000)
SHOW = (25, 50, 75)
DECLARED = 2700
PINK = "#eb67a9"
TEAL = "#127588"


def blackbody_data(size):
    source = ROI_STAGE/"blue_roi_blackbody_corrected.csv"
    with source.open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    if len(rows) != size or any(int(row["frame"]) != i or
        bool(int(row["in_header"])) != (i < DECLARED) for i, row in enumerate(rows)):
        raise ValueError("Blackbody rows do not match the native frame index.")
    values = np.asarray([float(row["blackbody_value"]) if row["blackbody_value"] else np.nan
                         for row in rows])
    reference = np.nanmedian(values[:60])
    return values, reference


def smoothed_rate(signal):
    smooth = np.full_like(signal, np.nan)
    rate = np.full_like(signal, np.nan)
    present = np.flatnonzero(np.isfinite(signal))
    for run in np.split(present, np.flatnonzero(np.diff(present) > 1)+1):
        if len(run) >= SMOOTH:
            smooth[run] = savgol_filter(signal[run], SMOOTH, 2)
            rate[run] = savgol_filter(signal[run], SMOOTH, 2, deriv=1)
    return smooth, rate


def select_start(rate):
    first, last = ONSET_SEARCH
    for i in range(first, last+1):
        if rate[i-1] <= 0 and np.all(rate[i:i+MIN_POSITIVE] > 0):
            return i
    raise RuntimeError("No sustained positive wrist rate in the reviewed onset interval.")


def fit_pixels(block):
    """Evaluate the polynomial and its derivatives with respect to ln(relative frame)."""
    valid = np.isfinite(block).all(axis=0) & (block > 0).all(axis=0)
    if not valid.any():
        raise ValueError("No complete positive pixel profile in the wrist ROI.")
    t = np.arange(1, block.shape[0]+1, dtype=float)
    x = np.log(t)
    midpoint = (x[0]+x[-1])/2
    half_range = (x[-1]-x[0])/2
    z = (x-midpoint)/half_range
    order = np.arange(DEGREE+1)
    vandermonde = z[:, None]**order
    data = np.log(block[:, valid])
    coeff = np.linalg.lstsq(vandermonde, data, rcond=None)[0]
    predictions = (
        vandermonde @ coeff,
        (vandermonde[:, :-1] @ (order[1:, None]*coeff[1:]))/half_range,
        (vandermonde[:, :-2] @ ((order[2:]*(order[2:]-1))[:, None]*coeff[2:]))/half_range**2,
    )
    fit, first, second = (np.full(block.shape, np.nan) for _ in predictions)
    for canvas, values in zip((fit, first, second), predictions):
        canvas[:, valid] = values
    rmse = float(np.sqrt(np.mean((data-predictions[0])**2)))
    return valid, t, x, fit, first, second, rmse


def local_contrast(image, valid):
    y, x = np.indices(valid.shape)
    inner = (np.abs(x-RADIUS) <= 1) & (np.abs(y-RADIUS) <= 1)
    center = image[inner & valid]
    ring = image[~inner & valid]
    if min(center.size, ring.size) < 2:
        return np.nan, np.nan
    difference = float(center.mean()-ring.mean())
    pooled = np.sqrt((center.var(ddof=1)+ring.var(ddof=1))/2)
    return difference, abs(difference)/pooled if pooled > 0 else np.nan


def window_figure(output, aligned, corrected_mean, smooth, rate, start, end):
    fig, axes = plt.subplot_mosaic([["ir", "curve"], ["ir", "rate"]],
                                   figsize=(10.9, 5.5), layout="constrained")
    ax = axes["ir"]
    example = start+SHOW[1]-1
    ax.imshow(aligned[example], cmap="inferno", vmin=32, vmax=44.6)
    x, y = CENTER
    size = 2*RADIUS+1
    ax.add_patch(Rectangle((x-RADIUS-.5, y-RADIUS-.5), size, size, fill=False,
                           edgecolor="black", lw=3))
    ax.add_patch(Rectangle((x-RADIUS-.5, y-RADIUS-.5), size, size, fill=False,
                           edgecolor=PINK, lw=1.6))
    ax.annotate(f"Wrist ({x}, {y})", (x-3, y), (186, 214), color="white",
                arrowprops={"arrowstyle": "->", "color": PINK})
    ax.set(title=f"Registered IR · frame {example}", xlabel="Reference x (px)",
           ylabel="Reference y (px)")
    indices = np.arange(max(0, start-90), min(len(corrected_mean), end+125))
    for name, measured, model, title, ylabel in (
        ("curve", corrected_mean, smooth, "Wrist ROI average · blackbody offset corrected", "Pixel value"),
        ("rate", rate, None, "Smoothed wrist rate", "Pixel value / frame"),
    ):
        ax = axes[name]
        ax.plot(indices, measured[indices], color=TEAL, lw=.9,
                alpha=.48 if model is not None else 1)
        if model is not None:
            ax.plot(indices, model[indices], color=TEAL, lw=1.4)
        else:
            ax.axhline(0, color="#555", lw=.7, ls=":")
        ax.axvspan(start-.5, end+.5, color=PINK, alpha=.19, label=f"Trial {start}–{end}")
        ax.set(title=title, xlabel="Frame index (zero-based)", ylabel=ylabel)
        ax.grid(alpha=.18)
        ax.legend(loc="best", fontsize=8)
    fig.savefig(output/"01_wrist_roi_and_window.png", dpi=160)
    plt.close(fig)


def fit_figure(output, center_idx, raw, corrected, t, x, fit, first, second):
    y, col = center_idx
    fig, axes = plt.subplots(2, 2, figsize=(10.5, 6.9), layout="constrained")
    plots = (
        (axes[0, 0], t, corrected[:, y, col], np.exp(fit[:, y, col]),
         "Corrected samples and reconstruction", "Relative frame", "Pixel value"),
        (axes[0, 1], x, np.log(corrected[:, y, col]), fit[:, y, col],
         "Log-log fit", "ln(relative frame)", "ln(pixel value)"),
    )
    for ax, horizontal, measured, model, title, xlabel, ylabel in plots:
        if ax is axes[0, 0]:
            ax.plot(t, raw[:, y, col], color="#9ba1ad", lw=1, label="Raw aligned IR")
        ax.scatter(horizontal, measured, color=TEAL, s=8, alpha=.65, label="Corrected sample")
        ax.plot(horizontal, model, color="#af416b", lw=1.55, label=f"Degree {DEGREE} fit")
        ax.set(title=title, xlabel=xlabel, ylabel=ylabel)
        ax.legend(loc="best", fontsize=8)
        ax.grid(alpha=.15)
    for index, (ax, derivative, ylabel) in enumerate(zip(
        axes[1], (first, second), ("d ln(I) / d ln(t)", "d² ln(I) / d[ln(t)]²")
    ), start=1):
        ax.plot(t, derivative[:, y, col], color=TEAL, lw=1.5)
        ax.axhline(0, color="#666", lw=.7, ls=":")
        ax.set(title=f"Order {index} · vs ln(t)", xlabel="Relative frame", ylabel=ylabel)
        ax.grid(alpha=.15)
    px = CENTER[0]+col-RADIUS
    py = CENTER[1]+y-RADIUS
    fig.suptitle(f"Representative wrist pixel ({px}, {py})")
    fig.savefig(output/"02_wrist_tsr_fit.png", dpi=160)
    plt.close(fig)


def derivative_figure(output, raw, first, second, valid, start):
    indices = np.asarray(SHOW)-1
    source = np.where(valid, raw[indices], np.nan)
    vmin, vmax = np.nanmin(source), np.nanmax(source)
    limits = [np.nanmax(np.abs(maps[indices])) for maps in (first, second)]
    titles = ("Original IR", "First derivative", "Second derivative")
    color_labels = ("IR pixel value", "d ln(I) / d ln(t)", "d² ln(I) / d[ln(t)]²")
    x, y = CENTER
    extent = [x-RADIUS-.5, x+RADIUS+.5, y+RADIUS+.5, y-RADIUS-.5]
    fig, axes = plt.subplots(3, 3, figsize=(10.8, 8.6), layout="constrained")
    for row, i in enumerate(indices):
        for col, (ax, image) in enumerate(zip(axes[row], (source[row], first[i], second[i]))):
            options = dict(cmap="inferno", vmin=vmin, vmax=vmax) if col == 0 else dict(
                cmap="RdBu_r", norm=TwoSlopeNorm(0, -max(limits[col-1], 1e-12),
                                                 max(limits[col-1], 1e-12)))
            panel = ax.imshow(image, extent=extent, interpolation="nearest", **options)
            ax.add_patch(Rectangle((x-1.5, y-1.5), 3, 3, fill=False, edgecolor="#44ab83",
                                   linestyle=":", lw=1.3))
            ax.set(title=f"{titles[col]}\nFrame {start+i} · sample {i+1}",
                   xticks=(x-3, x, x+3), yticks=(y-3, y, y+3))
            if row == 2:
                ax.set_xlabel("Reference x (px)")
            if col == 0:
                ax.set_ylabel("Reference y (px)")
            if row == 2:
                fig.colorbar(panel, ax=axes[:, col], label=color_labels[col], shrink=.79)
    fig.suptitle("Same 7×7 wrist ROI and frames · dotted box marks the inner 3×3")
    fig.savefig(output/"03_wrist_derivative_comparison.png", dpi=165)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--start-frame", type=int, help="Optional explicit trial start index")
    parser.add_argument("--output", type=Path, default=HERE,
                        help="Directory for the wrist-only trial (default: %(default)s)")
    args = parser.parse_args()
    aligned = np.load(REGISTRATION/"registered_all.npy", mmap_mode="r", allow_pickle=False)
    if aligned.shape != (2735, 240, 320):
        raise ValueError("Expected registered 20241211_1 data.")
    quality, _ = load_registration(REGISTRATION/"tracking.csv", len(aligned), DECLARED)
    bb, reference = blackbody_data(len(aligned))
    x, y = CENTER
    view = aligned[:, y-RADIUS:y+RADIUS+1, x-RADIUS:x+RADIUS+1]
    mean = np.where(quality, view.mean(axis=(1, 2)), np.nan)
    adjusted_mean = mean-(bb-reference)
    smooth, rate = smoothed_rate(adjusted_mean)
    start = select_start(rate) if args.start_frame is None else args.start_frame
    stop = start+COUNT
    if not (0 <= start and stop <= DECLARED and quality[start:stop].all()):
        raise ValueError("The trial must contain 100 consecutive header frames with passing registration QC.")
    raw = view[start:stop].copy()
    corrected = raw-(bb[start:stop]-reference)[:, None, None]
    valid, t, log_t, fitted, first, second, rmse = fit_pixels(corrected)
    end = stop-1

    center_idx = (RADIUS, RADIUS)
    if not valid[center_idx]:
        positions = np.argwhere(valid)
        center_idx = tuple(positions[np.argmin(np.sum((positions-RADIUS)**2, axis=1))])
    out = args.output
    out.mkdir(parents=True, exist_ok=True)
    window_figure(out, aligned, adjusted_mean, smooth, rate, start, end)
    fit_figure(out, center_idx, raw, corrected, t, log_t, fitted, first, second)
    derivative_figure(out, raw, first, second, valid, start)

    frames = np.arange(start, stop)
    np.savez_compressed(out/"wrist_tsr_arrays.npz", frame=frames, relative_frame=t,
                        center_xy=CENTER, valid_pixels=valid, original_ir=raw,
                        blackbody_corrected=corrected, fitted_ln_I=fitted,
                        d_lnI_d_lnt=first, d2_lnI_d_lnt2=second)
    rows = [
        f"Wrist ROI (x,y): {CENTER}; size {2*RADIUS+1}×{2*RADIUS+1}.",
        "Exploratory wrist-only fit. Actual cuff release index unknown.",
        f"Trial start: {'sustained positive wrist rate' if args.start_frame is None else 'explicit frame input'}.",
        f"100 consecutive frames: {start}–{end} (zero-based, inclusive).",
        f"Blackbody correction anchor (median of 0–59): {reference:.5f}.",
        f"Usable pixels: {valid.sum()}/{valid.size}; all frames passed registration QC.",
        f"Degree {DEGREE}; ln(pixel value) vs ln(relative frame 1–100); log-space RMSE {rmse:.7g}.",
        f"Corrected ROI mean first/last: {corrected[0,valid].mean():.6f} / {corrected[-1,valid].mean():.6f}.",
        "Contrast: inner 3×3 vs remaining ring of the same ROI. Triplet order is original, first, second.",
    ]
    for rel in SHOW:
        i = rel-1
        scores = np.asarray([local_contrast(image, valid) for image in (raw[i], first[i], second[i])])
        rows.append(f"Frame {frames[i]} (sample {rel}): signed differences "
                    f"{scores[:, 0].round(7).tolist()}, CNR {scores[:, 1].round(5).tolist()}.")
    summary = "\n".join(rows)+"\n"
    (out/"Wrist_TSR_Results.txt").write_text(summary, encoding="utf-8")
    print(summary)


if __name__ == "__main__":
    main()
