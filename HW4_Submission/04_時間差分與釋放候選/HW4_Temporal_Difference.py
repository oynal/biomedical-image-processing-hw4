"""Inspect real float IR data and temporal differences without rerunning registration."""

import argparse
import csv
import sys
from pathlib import Path

from scipy.signal import savgol_filter

HERE = Path(__file__).resolve().parent
ROI = HERE.parent / "02_藍框熱區"
sys.path.insert(0, str(ROI))

from HW4_Blue_ROI import (
    DEFAULT_DATA, REGISTRATION, blackbody_track, cv2, forearm_mask, load_registration,
    np, plt, read_envi, roi_means, write_video,
)
from matplotlib.colors import TwoSlopeNorm
from matplotlib.patches import Patch, Rectangle


LAGS = (10, 20, 50, 100)
BLUE = (205, 39)
NEAR = (193, 35)
MARKED = (272, 158)
WRIST = (309, 208)
POSITIONS = (BLUE, NEAR, MARKED, WRIST)
COLORS = ("#36ddec", "#b0ed8b", "#ffce48", "#fb78ad")
PLOT_COLORS = ("#107487", "#48772f", "#8e640a", "#9a416f")
PLOT_NAMES = ("Blue hotspot", "Nearby skin", "Marked yellow control", "Distal wrist check")
SERIES_NAMES = ("blue_raw", "near_raw", "yellow_raw", "wrist_raw", "blackbody_raw",
                "blue_minus_blackbody", "blue_minus_near", "blue_minus_yellow",
                "wrist_minus_blackbody")
# Observed thermal/motion intervals for review, not release assignments.
CASES = (
    (1320, 1390, "Early edge contrast", (1262, 1362), "#d6b63d"),
    (1840, 1940, "Transient distal changes", (1824, 1924), "#ad8ac6"),
    (1975, 2065, "Distal rebound", (1961, 2061), "#4fbbae"),
    (2490, 2570, "Late motion", (2435, 2535), "#e58660"),
)
DIFF_ENDS = (("Early edge contrast", 1362), ("Transient distal changes", 1924),
             ("Distal rebound", 2061), ("Later in the same rebound", 2110),
             ("Late motion", 2535))


def change_rates(series):
    """Return unsmoothed and 31-point Savitzky–Golay signals and rates per frame."""
    smooth = np.full_like(series, np.nan)
    raw_rate = np.full_like(series, np.nan)
    smooth_rate = np.full_like(series, np.nan)
    for column in range(series.shape[1]):
        signal = series[:, column]
        indices = np.flatnonzero(np.isfinite(signal))
        for segment in np.split(indices, np.flatnonzero(np.diff(indices) > 1)+1):
            if len(segment) >= 2:
                raw_rate[segment, column] = np.gradient(signal[segment])
            if len(segment) >= 31:
                smooth[segment, column] = savgol_filter(signal[segment], 31, 2)
                smooth_rate[segment, column] = savgol_filter(signal[segment], 31, 2, deriv=1)
    return smooth, raw_rate, smooth_rate


def read_series(raw, aligned, usable):
    blue_near = roi_means(aligned, usable, BLUE, NEAR)
    yellow_wrist = roi_means(aligned, usable, MARKED, WRIST)
    blackbody = blackbody_track(raw)
    blue, near = blue_near.T
    yellow, wrist = yellow_wrist.T
    ref = blackbody[:, 3]
    series = np.column_stack((blue, near, yellow, wrist, ref, blue-ref, blue-near,
                              blue-yellow, wrist-ref))
    return series, blackbody


def interior_masks(reference):
    upper = forearm_mask(reference)
    lower = np.zeros(upper.shape, dtype=np.uint8)
    border = np.array([[243, 147], [275, 147], [311, 180], [312, 226], [290, 226],
                       [285, 211], [268, 195], [241, 160]], dtype=np.int32)
    cv2.fillConvexPoly(lower, border, 1)
    yy, xx = np.indices(lower.shape)
    lower = (lower != 0) & ((xx-288)**2+(yy-160)**2 >= 13**2)
    return upper, lower


def delta_image(aligned, end, lag):
    return np.subtract(aligned[end], aligned[end-lag])


def temporal_scan(aligned, blackbody, quality, masks):
    """Evaluate every pair with QC-pass endpoints; track continuity separately."""
    prefix = np.r_[0, np.cumsum(~quality)]
    offsets = blackbody[:, 3]
    scans = {}
    for lag in LAGS:
        metrics = np.full((len(aligned), 2, 3), np.nan)
        valid_area = np.full(len(aligned), np.nan)
        continuous = np.zeros(len(aligned), dtype=bool)
        good = quality[lag:] & quality[:-lag] & np.isfinite(offsets[lag:]) & np.isfinite(offsets[:-lag])
        for end in np.flatnonzero(good)+lag:
            difference = delta_image(aligned, end, lag)
            valid = np.isfinite(difference)
            valid_area[end] = valid.mean()
            continuous[end] = prefix[end+1] == prefix[end-lag]
            relative = difference-(offsets[end]-offsets[end-lag])
            for zone, mask in enumerate(masks):
                region = relative[mask & valid]
                if region.size >= .90*mask.sum():
                    med, p95 = np.percentile(region, [50, 95])
                    metrics[end, zone] = med, p95, np.mean(region > 0)
        scans[lag] = (metrics, valid_area, continuous)
    return scans


def draw_rois(ax, include_wrist=True):
    count = len(POSITIONS) if include_wrist else len(POSITIONS)-1
    for i, ((x, y), color) in enumerate(zip(POSITIONS[:count], COLORS[:count])):
        props = dict(fill=False, linestyle="--" if i in (1, 3) else "-")
        ax.add_patch(Rectangle((x-3.5, y-3.5), 7, 7, edgecolor="#22222a", lw=2.7, **props))
        ax.add_patch(Rectangle((x-3.5, y-3.5), 7, 7, edgecolor=color, lw=1.25, **props))


def savefig(fig, output, name):
    fig.savefig(output/name, dpi=150)
    plt.close(fig)


def draw_intervals(ax, declared, size):
    for lo, hi, _, _, color in CASES:
        ax.axvspan(lo-.5, hi+.5, color=color, alpha=.25, lw=0)
    ax.axvspan(declared-.5, size-.5, color="#ccd2dc", lw=0, alpha=.55)
    ax.set_xlim(0, size-1)
    ax.grid(alpha=.17)


def plot_time(output, series, smooth, raw_rate, smooth_rate, declared):
    groups = (
        ((0, 1, 2), PLOT_NAMES[:3], PLOT_COLORS[:3], "Aligned ROI and reference skin values"),
        ((4,), ("Native blackbody",), ("#684b91",), "Native blackbody"),
        ((5, 8), ("Blue minus blackbody", "Wrist minus blackbody"),
         (PLOT_COLORS[0], PLOT_COLORS[3]), "Blackbody-relative values"),
        ((6, 7), ("Blue minus nearby skin", "Blue minus marked control"),
         (PLOT_COLORS[1], PLOT_COLORS[2]), "Skin-to-skin differences"),
    )
    fig, axes = plt.subplots(4, 1, figsize=(12, 9.7), sharex=True, layout="constrained")
    for ax, (cols, labels, colors, title) in zip(axes, groups):
        for index, label, color in zip(cols, labels, colors):
            ax.plot(series[:, index], color=color, lw=.6, alpha=.42)
            ax.plot(smooth[:, index], color=color, label=label, lw=1.3)
        ax.set(title=title, ylabel="Pixel value")
        ax.legend(loc="best", ncol=3, fontsize=8)
        draw_intervals(ax, declared, len(series))
    axes[-1].set_xlabel("Frame index (zero-based)")
    fig.suptitle("Full recording · paired ROI signals · gray marks extra file layers")
    savefig(fig, output, "01_full_curves.png")

    groups = (
        ((0, 4), ("Raw blue", "Native blackbody"), (PLOT_COLORS[0], "#684b91")),
        ((5, 8), ("Blue minus blackbody", "Wrist minus blackbody"),
         (PLOT_COLORS[0], PLOT_COLORS[3])),
        ((6, 7), ("Blue minus nearby skin", "Blue minus marked control"),
         (PLOT_COLORS[1], PLOT_COLORS[2])),
    )
    fig, axes = plt.subplots(3, 1, figsize=(12, 8), sharex=True, layout="constrained")
    for ax, (indices, labels, colors) in zip(axes, groups):
        for index, label, color in zip(indices, labels, colors):
            ax.plot(raw_rate[:, index], color=color, lw=.55, alpha=.2)
            ax.plot(smooth_rate[:, index], color=color, label=label, lw=1.25)
        ax.axhline(0, color="#3a3a3a", ls=":", lw=.9)
        ax.set_ylabel("Pixel value / frame")
        ax.legend(loc="best", ncol=2, fontsize=8)
        draw_intervals(ax, declared, len(series))
    axes[-1].set_xlabel("Frame index (zero-based)")
    fig.suptitle("Frame-to-frame rates · thin: unsmoothed · dark: 31-frame fit")
    savefig(fig, output, "02_full_rates.png")


def plot_candidate_curves(output, series, smooth, rates, scans):
    fig, axes = plt.subplots(3, len(CASES), figsize=(15, 8.5), layout="constrained")
    for col, (lo, hi, title, _, shade) in enumerate(CASES):
        x = np.arange(lo-55, min(hi+65, len(series)-1))
        for idx, label, color in ((5, "Blue", PLOT_COLORS[0]), (8, "Wrist check", PLOT_COLORS[3])):
            center = np.nanmedian(series[lo-50:lo, idx])
            axes[0, col].plot(x, series[x, idx]-center, color=color, alpha=.37, lw=.6)
            axes[0, col].plot(x, smooth[x, idx]-center, color=color, lw=1.3, label=label)
            axes[1, col].plot(x, rates[x, idx], color=color, lw=1.15, label=label)
        for lag, color in zip(LAGS, ("#5c7881", "#a07b47", "#815a9c", "#b54c6b")):
            metrics, _, continuous = scans[lag]
            p95 = np.where(continuous, metrics[:, 1, 1], np.nan)
            axes[2, col].plot(x, p95[x], color=color, lw=.8, alpha=.8, label=f"{lag} frames")
        for row in range(3):
            ax = axes[row, col]
            ax.axvspan(lo-.5, hi+.5, color=shade, lw=0, alpha=.26)
            ax.axhline(0, color="#444", ls=":", lw=.6)
            ax.set_xlim(x[0], x[-1])
            ax.grid(alpha=.18)
        axes[0, col].set_title(f"{title}\nFrames {lo}–{hi}")
        axes[2, col].set_xlabel("Frame index (zero-based)")
    for row, ylabel in enumerate(("Change vs prior 50-frame median",
                                  "Rate · pixel value/frame", "Distal difference · P95")):
        axes[row, 0].set_ylabel(ylabel)
        axes[row, 0].legend(loc="best", fontsize=7)
    fig.suptitle("Candidate detail · entire gap-free spans used for distal scores")
    savefig(fig, output, "03_candidate_zoom.png")


def plot_frame_pairs(output, raw, aligned):
    fig, axes = plt.subplots(len(CASES), 4, figsize=(11.2, 9.2), layout="constrained")
    for row, (_, _, name, (before, after), _) in enumerate(CASES):
        for col, (stack, index) in enumerate(((raw, before), (raw, after),
                                               (aligned, before), (aligned, after))):
            ax = axes[row, col]
            panel = ax.imshow(stack[index], cmap="inferno", vmin=31.5, vmax=44.6)
            ax.set_title(f"{'Native' if col < 2 else 'Aligned'} {index}"
                         + (f"\n{name}" if col == 0 else ""))
            if col >= 2:
                draw_rois(ax)
            ax.set_axis_off()
    fig.colorbar(panel, ax=axes, label="IR pixel value (unit unknown)", shrink=.85)
    savefig(fig, output, "04_native_aligned.png")


def plot_difference_maps(output, aligned, blackbody, quality, masks):
    examples = []
    inside = masks[0] | masks[1]
    for label, end in DIFF_ENDS:
        row = []
        for lag in LAGS:
            frame = delta_image(aligned, end, lag)
            correction = blackbody[end, 3]-blackbody[end-lag, 3]
            row.append((frame, correction, quality[end-lag:end+1].all()))
        examples.append(row)
    for correction_on, filename in ((True, "05_differences_blackbody.png"),
                                    (False, "06_differences_raw.png")):
        panels = [[frame-offset if correction_on else frame for frame, offset, _ in row]
                  for row in examples]
        values = np.concatenate([np.abs(image[inside]) for row in panels for image in row])
        scale = max(float(np.nanpercentile(values, 99)), .10)
        fig, axes = plt.subplots(len(DIFF_ENDS), len(LAGS), figsize=(11.3, 12.5), layout="constrained")
        for row, (label, end) in enumerate(DIFF_ENDS):
            for col, lag in enumerate(LAGS):
                ax = axes[row, col]
                im = ax.imshow(panels[row][col], cmap="RdBu_r", norm=TwoSlopeNorm(0, -scale, scale))
                suffix = "" if examples[row][col][2] else " · QC gap"
                ax.set_title((label+"\n" if col == 0 else "")+f"{end-lag} → {end}{suffix}", fontsize=9)
                draw_rois(ax)
                ax.set_axis_off()
        fig.colorbar(im, ax=axes, label="Later minus earlier · pixel value", shrink=.83, extend="both")
        fig.suptitle("Blackbody-relative differences" if correction_on else "Raw aligned differences")
        savefig(fig, output, filename)


def plot_distal_detail(output, aligned, blackbody):
    pairs = ((1961, 2061), (2010, 2110))
    fig, axes = plt.subplots(2, 4, figsize=(11.5, 5.2), layout="constrained")
    for row, (before, after) in enumerate(pairs):
        raw = delta_image(aligned, after, after-before)
        relative = raw-(blackbody[after, 3]-blackbody[before, 3])
        for col, (ax, im, title) in enumerate(zip(
                axes[row], (aligned[before], aligned[after], raw, relative),
                (f"Aligned {before}", f"Aligned {after}", "Raw difference", "Blackbody-relative difference"))):
            options = dict(cmap="inferno", vmin=40, vmax=44) if col < 2 else dict(
                cmap="RdBu_r", norm=TwoSlopeNorm(0, -.75, .75))
            panel = ax.imshow(im, interpolation="nearest", **options)
            ax.set(xlim=(277, 319.5), ylim=(228, 183), title=title)
            draw_rois(ax)
            ax.set_axis_off()
            if row == 1 and col in (1, 3):
                fig.colorbar(panel, ax=axes[:, col-1:col+1], shrink=.78, label="Pixel value")
    fig.suptitle("Distal wrist check · two gap-free 100-frame comparisons")
    savefig(fig, output, "07_distal_rebound_detail.png")


def plot_roi_map(output, aligned, masks):
    fig, ax = plt.subplots(figsize=(7, 5.1), layout="constrained")
    ax.imshow(aligned[0], cmap="inferno", vmin=30, vmax=38.5)
    ax.contour(masks[0] | masks[1], levels=[.5], colors=["#dbdbdb"], linewidths=.75, alpha=.85)
    draw_rois(ax)
    ax.set(xlabel="Reference x (px)", ylabel="Reference y (px)", title="Reference frame · analysis regions")
    fig.legend(handles=[Patch(facecolor="none", edgecolor=color, label=label)
                        for color, label in zip(PLOT_COLORS, PLOT_NAMES)],
               loc="outside lower center", ncol=2, frameon=False)
    savefig(fig, output, "00_roi_locations.png")


def write_csv(path, headings, rows):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(headings)
        for row in rows:
            writer.writerow([f"{x:.9g}" if np.isfinite(x) else "" for x in row])


def report(series, scans, declared, quality, blackbody):
    good = np.isfinite(series[:, [0, 1, 2, 4]]).all(axis=1)
    lines = [
        f"Data: {len(series)} physical layers; header 0–{declared-1}; finite paired ROI data {good[:declared].sum()}.",
        f"Blue/near/marked/wrist centers (x,y): {POSITIONS}. All windows are 7×7.",
        f"Blackbody native NCC: {blackbody[:, 2].min():.5f}–{blackbody[:, 2].max():.5f}.",
        f"Marked skin is below blue in "
        f"{((series[:declared, 2] < series[:declared, 0]) & good[:declared]).sum()} "
        f"of {good[:declared].sum()} paired primary frames.",
        "Frame units only. Rates from raw contiguous runs and 31-frame order-2 fit.",
        "Temperature changes: pixel value. No cuff release frame or TSR window assigned.",
    ]
    for lag, (_, area, continuous) in scans.items():
        lines.append(f"Lag {lag}: finite, QC-passing endpoints {np.isfinite(area[:declared]).sum()}, "
                     f"with no QC gap {continuous[:declared].sum()} (header frames).")
    checks = ((0, 99), (1325, 1345), (1365, 1384), (1860, 1890), (1900, 1940),
              (1965, 1984), (2010, 2039), (2045, 2065), (2075, 2115),
              (2400, 2499), (2470, 2499), (2514, 2539), (2540, 2569))
    for first, last in checks:
        med = np.nanmedian(series[first:last+1], axis=0)
        lines.append(f"Frames {first}–{last}: " + ", ".join(f"{key}={val:.5f}"
                                                           for key, val in zip(SERIES_NAMES, med)))
    for label, end in DIFF_ENDS:
        for lag in LAGS:
            metrics, _, continuous = scans[lag]
            change = series[end, [5, 8]]-series[end-lag, [5, 8]]
            lines.append(f"{label}, lag {lag}, {end-lag}→{end}: corrected blue {change[0]:+.5f}, "
                         f"wrist {change[1]:+.5f}, upper/distal medians {metrics[end,:,0].round(5).tolist()}, "
                         f"gap_free={bool(continuous[end])}.")
    contiguous = np.flatnonzero(np.convolve(quality[:declared].astype(int), np.ones(100, dtype=int),
                                            mode="valid") == 100)
    for lo, hi, title, _, _ in CASES:
        candidate = np.count_nonzero((lo+1 <= contiguous) & (contiguous <= hi+1))
        lines.append(f"{title}: {candidate}/{hi-lo+1} possible event frames have 100 subsequent QC-pass frames.")
    return "\n".join(lines)+"\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=HERE,
                        help="Directory for analysis results (default: %(default)s)")
    parser.add_argument("--marked-video", action="store_true",
                        help="Export the blackbody-relative video with the marked yellow control.")
    args = parser.parse_args()
    cv2.setNumThreads(1)
    raw, declared, _, _ = read_envi(DEFAULT_DATA)
    aligned = np.load(REGISTRATION/"registered_all.npy", mmap_mode="r", allow_pickle=False)
    if raw.shape != aligned.shape or raw.shape[1:] != (240, 320):
        raise ValueError("Native and aligned recording shapes do not match.")
    quality, matrices = load_registration(REGISTRATION/"tracking.csv", len(raw), declared)
    output = args.output
    output.mkdir(parents=True, exist_ok=True)
    series, blackbody = read_series(raw, aligned, quality)
    if args.marked_video:
        video = write_video(output, aligned, quality, declared, BLUE, MARKED, series[:, [0, 2]],
                            blackbody=blackbody, matrices=matrices)
        print(f"Exported {len(aligned)} frames to {video}")
        return
    smooth, raw_rate, smooth_rate = change_rates(series)
    masks = interior_masks(aligned[0])
    scans = temporal_scan(aligned, blackbody, quality, masks)
    print("Completed scans for frame separations 10, 20, 50 and 100.", flush=True)
    plot_roi_map(output, aligned, masks)
    plot_time(output, series, smooth, raw_rate, smooth_rate, declared)
    plot_candidate_curves(output, series, smooth, smooth_rate, scans)
    plot_frame_pairs(output, raw, aligned)
    plot_difference_maps(output, aligned, blackbody, quality, masks)
    plot_distal_detail(output, aligned, blackbody)

    frames = np.arange(len(raw))
    header = frames < declared
    write_csv(output/"roi_time_series.csv",
              ("frame", "in_header", "registration_qc", *SERIES_NAMES,
               *(name+"_smoothed" for name in SERIES_NAMES),
               *(name+"_raw_rate" for name in SERIES_NAMES),
               *(name+"_smoothed_rate" for name in SERIES_NAMES)),
              np.column_stack((frames, header, quality, series, smooth, raw_rate, smooth_rate)))
    summary_names = ("frame", "in_header", "lag", "pair_valid_area", "continuous_qc",
                     "upper_median", "upper_p95", "upper_positive_fraction",
                     "distal_median", "distal_p95", "distal_positive_fraction")
    write_csv(output/"temporal_pair_summary.csv", summary_names,
              np.concatenate([np.column_stack((frames, header, np.full(len(raw), lag), area,
                                               continuous, metrics.reshape(len(raw), -1)))
                              for lag, (metrics, area, continuous) in scans.items()]))
    result = report(series, scans, declared, quality, blackbody)
    (output/"Results.txt").write_text(result, encoding="utf-8")
    print(result)


if __name__ == "__main__":
    main()
