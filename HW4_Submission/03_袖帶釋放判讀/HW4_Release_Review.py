"""Review cuff-release evidence using the confirmed blue and yellow ROIs."""

import argparse
import csv
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROI = HERE.parent / "02_藍框熱區"
TRACKING = HERE.parent / "01_三角形影像對位" / "tracking.csv"
CORRECTED = ROI / "blue_roi_blackbody_corrected.csv"
sys.path.insert(0, str(ROI))

from HW4_Blue_ROI import DEFAULT_DATA, median_sections, np, plt, read_envi


BLUE = "#0f7587"
YELLOW = "#8b6d17"
CONTROL = "#9a537c"
COLUMNS = ("blue_raw", "yellow_raw", "blackbody_value",
           "blue_corrected", "yellow_corrected", "corrected_blue_minus_yellow")
# These ranges annotate observations for manual review. They do not assign a release frame.
INTERVALS = (
    (1450, 1740, "Contrast rise", "#f1b74a"),
    (1975, 2040, "Prior wrist clue", "#ab88bf"),
    (2490, 2569, "Late motion / short rise", "#e68c64"),
)
CHECKS = ((0, 99), (100, 199), (1400, 1499), (1700, 1799), (1965, 1984),
          (2010, 2039), (2400, 2499), (2470, 2499), (2514, 2539), (2540, 2569))
LATE_WINDOWS = ((2470, 2499, "Before movement"), (2514, 2539, "After movement"),
                (2540, 2569, "Short rise"))


def load_curves(size, declared):
    with CORRECTED.open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    if len(rows) != size or any(
        int(row["frame"]) != i or bool(int(row["in_header"])) != (i < declared)
        for i, row in enumerate(rows)
    ):
        raise ValueError("Corrected ROI rows must match the native ENVI recording.")
    with TRACKING.open(newline="", encoding="utf-8") as stream:
        tracking = list(csv.DictReader(stream))
    if len(tracking) != size or any(int(row["frame"]) != i for i, row in enumerate(tracking)):
        raise ValueError("Registration quality rows must match the native ENVI recording.")
    series = np.array([[float(row[name]) if row[name] else np.nan for name in COLUMNS]
                       for row in rows])
    usable = np.isfinite(series[:, [0, 1, 3, 4]]).all(axis=1)
    quality = np.array([bool(int(row["registration_qc"])) for row in rows])
    original_quality = np.array([bool(int(row["passes_qc"])) for row in tracking])
    if not np.array_equal(quality, original_quality) or np.any(usable & ~quality):
        raise ValueError("Corrected ROI quality does not match the registration checks.")
    contour_error = np.array([float(row["registered_contour_error_px"])
                             if row["registered_contour_error_px"] else np.nan for row in tracking])
    offsets = np.array([float(row["blackbody_offset"]) if row["blackbody_offset"] else np.nan
                        for row in rows])
    return series, usable, contour_error, offsets


def adjacent_median_changes(series, usable, width):
    """Compare neighboring median windows without filling rejected frames."""
    changes = np.full_like(series, np.nan)
    required = int(np.ceil(width * .85))
    for i in range(width, len(series)-width+1):
        left, right = slice(i-width, i), slice(i, i+width)
        if min(usable[left].sum(), usable[right].sum()) >= required:
            changes[i] = np.nanmedian(series[right], axis=0)-np.nanmedian(series[left], axis=0)
    return changes


def traces(ax, items):
    for data, label, color in items:
        ax.plot(data, color=color, alpha=.36, lw=.62)
        ax.plot(median_sections(data), color=color, lw=1.37, label=label)
    ax.grid(alpha=.18)
    ax.legend(loc="best", fontsize=8.5, ncol=3)


def plot_full(output, series, usable, scan60, scan100):
    fig, axes = plt.subplots(4, 1, figsize=(11.6, 10.3), layout="constrained", sharex=True)
    traces(axes[0], [(series[:, 0], "Blue ROI", BLUE), (series[:, 1], "Yellow ROI", YELLOW),
                     (series[:, 2], "Blackbody", CONTROL)])
    traces(axes[1], [(series[:, 3], "Blue ROI", BLUE), (series[:, 4], "Yellow ROI", YELLOW)])
    traces(axes[2], [(series[:, 5], "Blue minus yellow", BLUE)])
    axes[3].plot(scan60[:, 3], color=BLUE, lw=.8, alpha=.85, label="Blue, ±60-frame medians")
    axes[3].plot(scan100[:, 3], color="#725596", lw=.9, label="Blue, ±100-frame medians")
    axes[3].legend(loc="lower right", fontsize=8.5)
    axes[3].axhline(0, color="#3c3c3c", ls="--", lw=.8)
    axes[3].grid(alpha=.18)
    titles = ["Original aligned ROI values and native blackbody", "Blackbody-relative corrected ROIs",
              "Local contrast independent of a shared additive offset",
              "Corrected blue change across neighboring windows"]
    for ax, title in zip(axes, titles):
        ax.set(title=title, xlim=(0, len(series)-1), ylabel="Pixel value")
        for lo, hi, _, color in INTERVALS:
            ax.axvspan(lo-.5, hi+.5, color=color, alpha=.22)
        for lo, hi in ((2589, 2597), (2679, 2696)):
            ax.axvspan(lo-.5, hi+.5, color="#a2a8b2", alpha=.30)
    low, high = axes[2].get_ylim()
    axes[2].plot(np.flatnonzero(~usable), np.full((~usable).sum(), low+.035*(high-low)),
                 "|", color="#a02f25", ms=5)
    axes[-1].set_xlabel("Frame index (zero-based)")
    fig.suptitle("Blue and yellow forearm ROIs · cuff-release frame unconfirmed", fontsize=14)
    fig.savefig(output / "01_full_release_curves.png", dpi=155)
    plt.close(fig)


def plot_details(output, series):
    fig, axes = plt.subplots(2, 3, figsize=(13.2, 5.8), layout="constrained")
    frames = np.arange(len(series))
    for col, (start, end, label, color) in enumerate(INTERVALS):
        left, right = start-90, min(end+95, len(series)-1)
        window = slice(left, right+1)
        for row, (indices, names) in enumerate([
            ((3, 4), ("Blue, corrected", "Yellow, corrected")),
            ((5,), ("Blue minus yellow",)),
        ]):
            ax = axes[row, col]
            for j, (index, name) in enumerate(zip(indices, names)):
                values = series[:, index]
                hue = (BLUE, YELLOW)[j]
                ax.plot(frames[window], values[window], color=hue, alpha=.38, lw=.65)
                ax.plot(frames[window], median_sections(values, width=31)[window],
                        color=hue, lw=1.30, label=name)
            ax.axvspan(start, end, color=color, alpha=.25)
            ax.set(xlim=(left, right), ylabel="Pixel value")
            ax.grid(alpha=.19)
            ax.legend(loc="best", fontsize=8)
        axes[0, col].set_title(f"{label}\nFrames {start}–{end}")
        axes[1, col].set_xlabel("Frame index (zero-based)")
    fig.savefig(output / "02_candidate_detail.png", dpi=155)
    plt.close(fig)


def plot_native(output, raw, usable):
    checks = [
        ("Contrast rise", (1435, 1600, 1755)),
        ("Prior wrist clue", (1960, 2000, 2060)),
        ("Late short rise", (2499, 2508, 2541)),
        ("Late pose loss", (2585, 2593, 2601)),
        ("End of recording", (2675, 2687, 2699)),
    ]
    fig, axes = plt.subplots(len(checks), 3, figsize=(10.4, 12.1), layout="constrained")
    for row, (label, indices) in enumerate(checks):
        for col, i in enumerate(indices):
            ax = axes[row, col]
            image = ax.imshow(raw[i], cmap="inferno", vmin=32, vmax=44.5,
                              interpolation="nearest")
            title = f"Frame {i}" + (" · ROI QC flagged" if not usable[i] else "")
            ax.set_title(f"{label}\n{title}" if col == 1 else title)
            ax.set_axis_off()
    fig.colorbar(image, ax=axes, label="Native IR pixel value (unit unknown)", shrink=.82)
    fig.savefig(output / "03_candidate_native_frames.png", dpi=155)
    plt.close(fig)


def plot_late_check(output, series, usable, contour):
    fig, axes = plt.subplots(3, 1, figsize=(10.5, 7.8), layout="constrained", sharex=True)
    frames = np.arange(2440, 2600)
    for index, color, label in ((3, BLUE, "Blue corrected"), (4, YELLOW, "Yellow corrected")):
        values = series[:, index]
        axes[0].plot(frames, values[frames], color=color, lw=.7, alpha=.45)
        axes[0].plot(frames, median_sections(values, width=21)[frames], color=color, label=label)
    axes[1].plot(frames, series[frames, 5], color=BLUE, lw=.7, alpha=.45)
    axes[1].plot(frames, median_sections(series[:, 5], width=21)[frames], color=BLUE,
                 label="Blue minus yellow")
    axes[2].plot(frames, contour[frames], color="#68548e", lw=1.2, label="Arm contour error")
    axes[2].plot(frames[~usable[frames]], np.zeros((~usable[frames]).sum()), "|", color="#9a3126",
                 ms=7, label="ROI samples unavailable")
    axes[2].axhline(4.5, color="#9a3126", ls=":", lw=.85, label="Contour QC limit")
    colors = ("#96aac5", "#deb66d", "#80baaa")
    for ax in axes:
        for (lo, hi, label), color in zip(LATE_WINDOWS, colors):
            ax.axvspan(lo-.5, hi+.5, color=color, alpha=.29, lw=0,
                       label=label if ax is axes[0] else None)
        ax.axvspan(2502.5, 2513.5, color="#dd7968", alpha=.27, lw=0)
        ax.set_xlim(frames[0], frames[-1])
        ax.grid(alpha=.18)
        ax.legend(loc="best", fontsize=8, ncol=3)
    axes[0].set(title="Corrected ROI values before and after arm movement", ylabel="Pixel value")
    axes[1].set(title="Local contrast", ylabel="Pixel value")
    axes[2].set(title="Arm registration quality", ylabel="Contour error (px)",
                xlabel="Frame index (zero-based)")
    fig.suptitle("The late short rise follows a motion-related drop · compare with the pre-movement level")
    fig.savefig(output / "04_late_motion_check.png", dpi=155)
    plt.close(fig)


def summarize(series, usable, scans, offsets, tail_usable):
    contiguous = np.flatnonzero(np.convolve(usable.astype(int), np.ones(100, dtype=int),
                                             mode="valid") == 100)
    rows = [
        f"Source: {CORRECTED.resolve()}",
        f"Header frames: 0–{len(series)-1}. Complete paired ROI frames: {usable.sum()}.",
        f"Blackbody-relative offsets available: {np.isfinite(offsets).sum()}/{len(offsets)} "
        "physical layers. Tail valid pairs outside the header: "
        f"{tail_usable.sum()}/{len(tail_usable)}.",
        "Blue: (205,39); yellow: (193,35). Both 7×7.",
        "Acquisition rate and pixel value unit unknown. No release timestamp supplied.",
        "Columns below: raw blue, raw yellow, blackbody, corrected blue, corrected yellow, blue minus yellow.",
    ]
    for start, end in CHECKS:
        medians = np.nanmedian(series[start:end+1], axis=0)
        rows.append(f"{start}–{end}: {', '.join(f'{v:.5f}' for v in medians)}")
    rows += [
        "",
        "Scan of adjacent windows: medians after minus before; require >=85% paired frames per side.",
    ]
    for width, scan in scans.items():
        best = np.nanargmax(scan[:, 3])
        joint = np.flatnonzero((scan[:, 3] > 0) & (scan[:, 5] > 0))
        rows.append(f"{width}-frame windows: maximum corrected-blue rise {scan[best, 3]:+.5f} "
                    f"at boundary {best}, corrected-yellow {scan[best, 4]:+.5f}, "
                    f"blue-minus-yellow change {scan[best, 5]:+.5f}.")
        if joint.size:
            peak = int(joint[np.argmax(scan[joint, 3])])
            rows.append(f"{width}-frame windows: largest blue rise with positive contrast change "
                        f"{scan[peak, 3]:+.5f} at boundary {peak} "
                        f"(blue-minus-yellow change {scan[peak, 5]:+.5f}).")
    before = np.nanmedian(series[2470:2500, 3:6], axis=0)
    after_drop = np.nanmedian(series[2514:2540, 3:6], axis=0)
    after_rise = np.nanmedian(series[2540:2570, 3:6], axis=0)
    for label, delta in (("2540–2569 minus 2514–2539", after_rise-after_drop),
                         ("2540–2569 minus 2470–2499 (pre-motion reference)", after_rise-before)):
        rows.append(f"{label}: corrected blue/yellow/contrast changes "
                    f"{', '.join(f'{v:+.5f}' for v in delta)}.")
    for lo, hi, name, _ in INTERVALS:
        ready = int(np.count_nonzero((lo+1 <= contiguous) & (contiguous <= hi+1)))
        rows.append(f"{lo}–{hi}, {name}: {usable[lo:hi+1].sum()}/{hi-lo+1} paired frames, "
                    f"{ready}/{hi-lo+1} possible event frames with 100 subsequent QC-pass frames.")
    if contiguous.size:
        start = contiguous[-1]
        rows.append(f"Last complete 100-frame window by QC alone: {start}–{start+99}.")
    rows += ["Release unconfirmed. No TSR window selected."]
    return "\n".join(rows)+"\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=HERE,
                        help="Directory for the release review (default: %(default)s)")
    args = parser.parse_args()
    raw, declared, _, _ = read_envi(DEFAULT_DATA)
    all_series, all_usable, contour, offsets = load_curves(len(raw), declared)
    series, usable = all_series[:declared], all_usable[:declared]
    scans = {width: adjacent_median_changes(series, usable, width) for width in (30, 60, 100)}
    output = args.output
    output.mkdir(parents=True, exist_ok=True)
    plot_full(output, series, usable, scans[60], scans[100])
    plot_details(output, series)
    plot_native(output, raw, usable)
    plot_late_check(output, series, usable, contour)
    report = summarize(series, usable, scans, offsets, all_usable[declared:])
    (output / "Release_Results.txt").write_text(report, encoding="utf-8")
    print(report)


if __name__ == "__main__":
    main()
