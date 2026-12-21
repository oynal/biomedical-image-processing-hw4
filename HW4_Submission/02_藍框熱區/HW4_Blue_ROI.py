"""Reproduce the selected blue ROI next to the upper registration triangle."""

import argparse
import csv
import shutil
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

HERE = Path(__file__).resolve().parent
REGISTRATION = HERE.parent / "01_三角形影像對位"
sys.path.insert(0, str(REGISTRATION))

from HW4_Registration import (
    DEFAULT_DATA, arm_edges, cv2, highpass, locate, np, plt, read_envi, template_bank,
)
from matplotlib.colors import LogNorm
from matplotlib.patches import Patch, Rectangle


ROWS = np.arange(24, 145)
EDGE_HINT_ROWS = [20, 40, 60, 76, 90, 110, 128, 144]
EDGE_HINTS = ([138, 148, 161, 166, 187, 202, 215, 226],
              [215, 225, 234, 241, 249, 261, 273, 287])
MARGIN = 10
BLACKBODY_SEED = (163, 160)


def load_registration(path, size, declared):
    with path.open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    if len(rows) != size or any(int(row["frame"]) != i for i, row in enumerate(rows)):
        raise ValueError("Tracking CSV frame indexing does not match the aligned recording.")
    if any(bool(int(row["in_header"])) != (i < declared) for i, row in enumerate(rows)):
        raise ValueError("Tracking CSV header bounds do not match the original recording.")
    quality = np.asarray([bool(int(row["passes_qc"])) for row in rows])
    fields = ("m00", "m01", "tx", "m10", "m11", "ty")
    matrices = np.array([[float(row[name]) for name in fields] for row in rows]).reshape(-1, 2, 3)
    return quality, matrices


def mean_reference(registered, trusted, declared):
    sampled = np.arange(0, declared, 30)
    sampled = sampled[trusted[sampled]]
    if not sampled.size:
        raise ValueError("No trusted aligned frames are available for ROI selection.")
    sample = np.asarray(registered[sampled])
    return np.mean(sample, axis=0), sampled


def median_sections(values, width=61):
    half = width//2
    padded = np.pad(values, (half, half), constant_values=np.nan)
    windows = np.lib.stride_tricks.sliding_window_view(padded, width)
    usable = np.isfinite(values) & (np.sum(np.isfinite(windows), axis=1) >= half+1)
    smooth = np.full(len(values), np.nan)
    smooth[usable] = np.nanmedian(windows[usable], axis=1)
    return smooth


def patch(image, point):
    x, y = point
    return image[y-3:y+4, x-3:x+4]


def plot_roi(output, mean, counts, center, adjacent, selection):
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 4.6), layout="constrained")
    cut = mean[22:66, 169:233]
    thermal = axes[0].imshow(mean, cmap="inferno", interpolation="nearest",
                             vmin=np.nanpercentile(cut, 3), vmax=np.nanpercentile(cut, 99.7))
    hits = axes[1].imshow(np.ma.masked_equal(counts, 0), cmap="magma", interpolation="nearest",
                          norm=LogNorm(vmin=1, vmax=counts.max()))
    axes[1].set_facecolor("#171622")
    for ax, title in zip(axes, ("Registered mean · marker A at left", "Forearm peak votes · selected cluster")):
        ax.set(title=title, xlim=(169, 233), ylim=(66, 22),
               xlabel="Reference x (px)", ylabel="Reference y (px)")
        ax.contour(selection, levels=[.5], colors=["#f5f9ff"], linewidths=.85,
                   linestyles="dashed", alpha=.85)
        for (x, y), color in ((center, "#44f4e2"), (adjacent, "#e7f86a")):
            ax.add_patch(Rectangle((x-3.5, y-3.5), 7, 7, fill=False,
                                   edgecolor="#1c1927", lw=2.6))
            ax.add_patch(Rectangle((x-3.5, y-3.5), 7, 7, fill=False,
                                   edgecolor=color, lw=1.25))
        ax.scatter(*center, marker="+", color="white", s=60)
    fig.colorbar(thermal, ax=axes[0], label="Mean pixel value", shrink=.8)
    fig.colorbar(hits, ax=axes[1], label="Frames as forearm maximum", shrink=.8)
    fig.legend(handles=[Patch(facecolor="none", edgecolor="#0d7874", label="Upper hotspot"),
                        Patch(facecolor="none", edgecolor="#73802d", label="Adjacent tissue")],
               loc="outside lower center", ncol=2, frameon=False)
    fig.savefig(output / "blue_roi.png", dpi=165)
    plt.close(fig)


def forearm_mask(reference):
    hints = np.column_stack([
        np.rint(np.interp(ROWS, EDGE_HINT_ROWS, columns)).astype(int) for columns in EDGE_HINTS
    ])
    detected = arm_edges(reference, ROWS, hints, radius=10)
    boundaries = []
    for side in detected.T:
        found = np.isfinite(side)
        if found.mean() < .90:
            raise RuntimeError("Forearm boundary needs manual review.")
        boundaries.append(np.interp(ROWS, ROWS[found], side[found]))
    mask = np.zeros(reference.shape, dtype=bool)
    for y, left, right in zip(ROWS, *boundaries):
        mask[y, int(left)+MARGIN:int(right)-MARGIN+1] = True
    yy, xx = np.indices(mask.shape)
    for x, y, radius in ((182, 51, 15), (288, 160, 16)):
        mask &= (xx-x)**2+(yy-y)**2 >= radius**2
    return mask


def hotspot_votes(images, trusted, search, cluster):
    rows, columns = np.where(search)
    in_cluster = cluster[rows, columns]
    forearm = np.zeros(search.shape, dtype=np.int32)
    local = np.zeros_like(forearm)
    for i in np.flatnonzero(trusted):
        values = images[i, rows, columns]
        finite = np.isfinite(values)
        peak = np.max(values, where=finite, initial=-np.inf)
        points = finite & (values == peak)
        forearm[rows[points], columns[points]] += 1
        local_peak = np.max(values, where=finite & in_cluster, initial=-np.inf)
        points = finite & in_cluster & (values == local_peak)
        local[rows[points], columns[points]] += 1
    return np.where(cluster, forearm, 0), local


def blackbody_track(raw):
    bank = template_bank(highpass(raw[0].astype(np.float32)), BLACKBODY_SEED,
                         22, (145, 176), (150, 180), [0])
    track = np.full((len(raw), 4), np.nan)
    for i, native in enumerate(raw):
        image = native.astype(np.float32)
        x, y, score = locate(highpass(image), bank)
        track[i, :3] = (x, y, score)
        if score >= .80:
            track[i, 3] = cv2.getRectSubPix(image, (11, 11), (x, y)).mean()
    return track


def roi_means(aligned, quality, center, tissue):
    values = np.full((len(quality), 2), np.nan)
    for i in np.flatnonzero(quality):
        values[i] = [patch(aligned[i], point).mean() for point in (center, tissue)]
    return values


def blackbody_offsets(blackbody):
    reference = np.nanmedian(blackbody[:60])
    if not np.isfinite(reference):
        raise RuntimeError("No valid blackbody measurement in the first 60 frames.")
    return reference, blackbody-reference


def write_corrected_values(output, means, track, offsets, quality, declared):
    adjusted = means-offsets[:, None]
    rows = np.column_stack((track, offsets, means, adjusted, adjusted[:, 0]-adjusted[:, 1]))
    with (output / "blue_roi_blackbody_corrected.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["frame", "in_header", "registration_qc", "blackbody_x_native",
                         "blackbody_y_native", "blackbody_ncc", "blackbody_value",
                         "blackbody_offset", "blue_raw", "yellow_raw", "blue_corrected",
                         "yellow_corrected", "corrected_blue_minus_yellow"])
        for i, values in enumerate(rows):
            writer.writerow([i, int(i < declared), int(quality[i]),
                             *[f"{v:.9g}" if np.isfinite(v) else "" for v in values]])


def plot_curves(output, series, trial, difference):
    fig, axes = plt.subplots(3, 1, figsize=(9.8, 8.2), layout="constrained", sharex=True)
    labels = ("Blue hotspot ROI", "Yellow tissue reference")
    panels = [
        (series[:, :2], labels, "Aligned IR pixel values"),
        (trial, labels, "Blackbody offset trial"),
        (difference[:, None], ("Blue ROI minus adjacent tissue",), "Local contrast"),
    ]
    for ax, (data, names, title) in zip(axes, panels):
        for values, color, label in zip(data.T, ("#128592", "#8f7826"), names):
            ax.plot(values, color=color, alpha=.42, lw=.6)
            ax.plot(median_sections(values), color=color, lw=1.2, label=label)
        ax.set(title=title, ylabel="Pixel value")
        ax.grid(alpha=.19)
        ax.legend(loc="best", ncol=2)
    axes[-1].set(xlabel="Frame index (zero-based)", xlim=(0, len(series)-1))
    fig.suptitle("Selected forearm ROI · right of triangle A", fontsize=14)
    fig.savefig(output / "blue_roi_curves.png", dpi=165)
    plt.close(fig)


def color_frame(frame, lo, hi, scale):
    finite = np.isfinite(frame)
    levels = np.zeros(frame.shape, dtype=np.uint8)
    levels[finite] = np.rint(np.clip((frame[finite]-lo)/(hi-lo), 0, 1)*255)
    color = cv2.applyColorMap(levels, cv2.COLORMAP_INFERNO)
    color[~finite] = (22, 22, 22)
    return cv2.resize(color, None, fx=scale, fy=scale, interpolation=cv2.INTER_NEAREST)


def write_video(output, aligned, quality, declared, center, tissue, means,
                blackbody=None, matrices=None):
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        raise RuntimeError("ffmpeg is required to export the MP4 preview.")
    width, height, fps = 1232, 592, 30
    canvas = np.full((height, width, 3), (25, 21, 21), dtype=np.uint8)
    ink, muted = (235, 238, 240), (167, 175, 179)
    blue, yellow, bb_color = (252, 210, 63), (102, 226, 243), (244, 163, 214)
    separated = abs(tissue[1]-center[1]) > 40
    panels = [(16, 52, 0, 0, 320, 240, 2, ((center, blue), (tissue, yellow)))]
    if separated:
        for point, y, color in ((center, 82, blue), (tissue, 305, yellow)):
            crop_x = min(max(point[0]-34, 0), 252)
            panels.append((672, y, crop_x, point[1]-12, 68, 24, 8, ((point, color),)))
    else:
        panels.append((672, 84, 166, 19, 68, 52, 8, ((center, blue), (tissue, yellow))))
    corrected = blackbody is not None
    if corrected:
        reference, offsets = blackbody_offsets(blackbody[:, 3])
        overview_limits = (27.5, 39)
        detail_limits = (34.5, 38.6) if separated else (35.6, 38.6)
        filename = "blue_roi_blackbody_preview.mp4"
        bb_corners = np.array([[-5.5, -5.5], [5.5, -5.5], [5.5, 5.5], [-5.5, 5.5]])
    else:
        offsets = np.zeros(len(aligned))
        overview_limits, detail_limits = (29, 44.5), (35.5, 43.5)
        filename = "blue_roi_preview.mp4"

    def label(image, value, xy, color=ink, size=.59):
        cv2.putText(image, value, xy, cv2.FONT_HERSHEY_SIMPLEX, size, color, 1, cv2.LINE_AA)

    mode = "BLACKBODY OFFSET CORRECTED" if corrected else "FULL FRAME"
    label(canvas, f"REGISTERED IR  |  {mode}", (16, 33))
    label(canvas, "FOREARM DETAIL", (672, 33))
    label(canvas, f"Blue: hotspot {center}", (672, 62), blue, .54)
    if separated:
        label(canvas, f"Yellow: marked cooler skin {tissue}", (672, 297), yellow, .54)
    else:
        label(canvas, "Yellow: adjacent skin", (951, 62), yellow, .54)
    label(canvas, f"30 fps preview   |   Fixed scales: overview {overview_limits[0]}-{overview_limits[1]} "
                  f"/ detail {detail_limits[0]}-{detail_limits[1]}", (16, 577), muted, .48)
    if corrected:
        label(canvas, f"Blackbody baseline {reference:.3f} (frames 0-59)", (672, 577), muted, .48)

    with TemporaryDirectory(prefix=".roi_video_", dir=output) as temporary:
        pending = Path(temporary) / filename
        command = [
            ffmpeg, "-v", "error", "-f", "rawvideo", "-pixel_format", "bgr24",
            "-video_size", f"{width}x{height}", "-framerate", str(fps), "-i", "pipe:0",
            "-an", "-c:v", "libx264", "-preset", "fast", "-crf", "18",
            "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(pending),
        ]
        with subprocess.Popen(command, stdin=subprocess.PIPE) as process:
            for i, frame in enumerate(aligned):
                view = canvas.copy()
                offset = offsets[i]
                displayed = frame-offset
                for ox, oy, crop_x, crop_y, crop_w, crop_h, scale, marks in panels:
                    limits = overview_limits if scale == 2 else detail_limits
                    crop = displayed[crop_y:crop_y+crop_h, crop_x:crop_x+crop_w]
                    view[oy:oy+crop_h*scale, ox:ox+crop_w*scale] = color_frame(crop, *limits, scale)
                    for (x, y), color in marks:
                        left = (ox+(x-3-crop_x)*scale, oy+(y-3-crop_y)*scale)
                        right = (left[0]+7*scale-1, left[1]+7*scale-1)
                        cv2.rectangle(view, left, right, (16, 16, 16), 4, cv2.LINE_AA)
                        cv2.rectangle(view, left, right, color, 2, cv2.LINE_AA)
                if corrected and np.isfinite(offset):
                    transform = matrices[i]
                    corners = (bb_corners+blackbody[i, :2]) @ transform[:, :2].T + transform[:, 2]
                    outline = np.rint(2*corners+[16, 52]).astype(np.int32)
                    cv2.polylines(view, [outline], True, bb_color, 2, cv2.LINE_AA)
                    label(view, "Blackbody", tuple(outline[1]+[8, 3]), bb_color, .48)
                    values_x = 440 if i < declared else 535
                    label(view, f"BB offset {offset:+.3f}", (values_x, 553), bb_color, .48)

                text = f"Frame {i:04d} / {len(aligned)-1:04d}"
                if i >= declared:
                    text += "   |   Extra layer outside header"
                label(view, text, (16, 553))
                values = means[i]-offset
                if not np.isfinite(offset):
                    label(view, "Blackbody measurement unavailable", (672, 537), (125, 171, 255), .54)
                elif quality[i] and np.isfinite(values).all():
                    label(view, f"Blue {values[0]:.3f}", (672, 537), blue, .54)
                    label(view, f"Yellow {values[1]:.3f}", (826, 537), yellow, .54)
                    label(view, f"Difference {values[0]-values[1]:+.3f}", (990, 537), ink, .54)
                else:
                    label(view, "Frame flagged by registration / ROI quality check",
                          (672, 537), (125, 171, 255), .54)
                process.stdin.write(view.tobytes())
            process.stdin.close()
            if process.wait():
                raise RuntimeError("MP4 encoding failed.")
        pending.replace(output / filename)
    return output / filename


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=HERE,
                        help="Directory for ROI outputs (default: %(default)s)")
    videos = parser.add_mutually_exclusive_group()
    videos.add_argument("--video", action="store_true",
                        help="Export the full 30 fps MP4 preview with ffmpeg.")
    videos.add_argument("--blackbody-video", action="store_true",
                        help="Export the blackbody-relative MP4 and per-frame values.")
    args = parser.parse_args()
    cv2.setNumThreads(1)
    raw, declared, _, _ = read_envi(DEFAULT_DATA)
    aligned = np.load(REGISTRATION / "registered_all.npy", mmap_mode="r", allow_pickle=False)
    if raw.shape != aligned.shape or raw.shape[1:] != (240, 320):
        raise ValueError("Registered data must match the native 20241211_1 recording.")
    quality, matrices = load_registration(REGISTRATION / "tracking.csv", len(raw), declared)
    trusted = quality[:declared]
    mean, sampled = mean_reference(aligned, quality, declared)
    search = forearm_mask(aligned[0])
    yy, xx = np.indices(search.shape)
    # Rectangle covering the frequency cluster selected by the user.
    cluster = search & (196 <= xx) & (xx <= 220) & (27 <= yy) & (yy <= 55)
    counts, local = hotspot_votes(aligned, trusted, search, cluster)
    y, x = np.unravel_index(np.argmax(counts), counts.shape)
    center, tissue = (int(x), int(y)), (int(x)-12, int(y)-4)
    if not all(patch(search, point).all() for point in (center, tissue)):
        raise RuntimeError("A 7×7 ROI overlaps the forearm exclusion mask.")

    output = args.output
    output.mkdir(parents=True, exist_ok=True)
    if args.video or args.blackbody_video:
        means = roi_means(aligned, quality, center, tissue)
        if args.blackbody_video:
            track = blackbody_track(raw)
            reference, offsets = blackbody_offsets(track[:, 3])
            video = write_video(output, aligned, quality, declared, center, tissue,
                                means, blackbody=track, matrices=matrices)
            write_corrected_values(output, means, track, offsets, quality, declared)
            print(f"Blackbody baseline: {reference:.5f}. Finite offsets: "
                  f"{np.isfinite(offsets).sum()}/{len(offsets)}.")
        else:
            video = write_video(output, aligned, quality, declared, center, tissue, means)
        print(f"Exported {len(aligned)} frames to {video}")
        return

    track = blackbody_track(raw[:declared])
    series = np.column_stack((roi_means(aligned, trusted, center, tissue), track[:, 3]))
    _, offsets = blackbody_offsets(track[:, 3])
    trial = series[:, :2]-offsets[:, None]
    difference = series[:, 0]-series[:, 1]
    plot_roi(output, mean, counts, center, tissue, cluster)
    plot_curves(output, series, trial, difference)
    with (output / "blue_roi_curves.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["frame", "registration_qc", "blue_roi", "adjacent_tissue", "blackbody",
                         "blue_trial_offset", "tissue_trial_offset", "blue_minus_tissue"])
        for i, row in enumerate(np.column_stack((series, trial, difference))):
            writer.writerow([i, int(trusted[i]), *[f"{v:.9g}" if np.isfinite(v) else "" for v in row]])
    blue, yellow = [patch(mean, point).mean() for point in (center, tissue)]
    details = [
        "Selected blue ROI, right of upper triangle A. Reference frame 0.",
        f"Blue center (x,y) {center}, x={x-3}–{x+3}, y={y-3}–{y+3}.",
        f"Adjacent tissue (yellow) center (x,y) {tissue}; both ROIs 7×7 pixels.",
        f"Blue center maxima: {counts[y, x]} in the forearm; {local[y, x]} in the selected cluster.",
        f"Mean image from {len(sampled)} sampled QC-pass frames.",
        f"Mean-image blue, yellow, difference: {blue:.5f}, {yellow:.5f}, {blue-yellow:.5f}.",
        f"Complete blue and yellow measurements: {np.isfinite(difference).sum()}/{declared} header frames.",
        "Pixel value unit and acquisition rate unknown. No TSR window selected.",
    ]
    summary = "\n".join(details)+"\n"
    (output / "Blue_ROI_Results.txt").write_text(summary, encoding="utf-8")
    print(summary)


if __name__ == "__main__":
    main()
