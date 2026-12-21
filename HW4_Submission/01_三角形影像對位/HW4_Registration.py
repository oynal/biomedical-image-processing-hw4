"""Register every physical frame in the 20241211_1 infrared sequence."""

import argparse
import csv
import os
import re
import tempfile
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "hw4-mpl"))
import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Polygon


HERE = Path(__file__).resolve().parent
DEFAULT_DATA = HERE.parent.parent / "紅外線作業資料" / "20241211_1" / "temp4envi"
REFERENCE = 0
MIN_NCC = 0.80
MAX_SPACING_ERROR = 5.0
MAX_CONTOUR_ERROR = 4.5
COLORS = ("#41ffeb", "#ffcc52")
ARM_ROWS = np.array([92, 110, 128])
ARM_EDGE_SEEDS = np.array([[187, 252], [202, 263], [216, 274]])
TRIANGLES = (
    ((182, 51), [(176, 51), (186, 42), (182, 60)], (147, 214), (18, 85),
     [0, -9, 9, -18, 18]),
    ((288, 160), [(282, 154), (282, 164), (298, 163)], (247, 306), (106, 197),
     [0, -9, 9, -18, 18, 27, -27]),
)
# Checks on enlarged native IR crops when automatic two-marker tracking fails.
# None indicates that the second marker is not reliably visible.
INSPECTED = {
    2504: ((166.3, 50.7), (264.0, 158.0)),
    2505: ((166.9, 54.8), (260.0, 166.5)),
    2506: ((167.2, 54.3), (261.0, 171.0)),
    2589: ((158.1, 43.3), None),
    2635: ((158.4, 32.7), (293.7, 122.3)),
    2636: ((154.1, 31.2), (276.1, 108.1)),
    2679: ((135.5, 22.0), None),
}


def read_envi(path):
    header = path.with_name(path.name + ".hdr").read_text(encoding="ascii")
    fields = {key.strip().lower(): value.strip() for key, value in
              re.findall(r"^([^=\n]+)=\s*([^\n]+)", header, flags=re.M)}
    width, height, declared = (int(fields[key]) for key in ("samples", "lines", "bands"))
    offset, kind, endian = (int(fields[key]) for key in
                            ("header offset", "data type", "byte order"))
    if kind != 5 or endian not in (0, 1) or fields["interleave"].lower() != "bsq":
        raise ValueError("Expected ENVI double-precision BSQ with a known byte order.")
    size = path.stat().st_size
    physical, remainder = divmod(size - offset, width * height * 8)
    if physical < declared or remainder:
        raise ValueError("Unexpected ENVI file length.")
    data = np.memmap(path, mode="r", dtype=("<f8" if endian == 0 else ">f8"),
                     offset=offset, shape=(physical, height, width))
    return data, declared, offset, size


def highpass(frame):
    return frame - cv2.GaussianBlur(frame, (0, 0), 4)


def template_bank(reference, center, radius, x_range, y_range, angles, vertices=None):
    x, y = center
    length = 2 * radius + 1
    patch = reference[y-radius:y+radius+1, x-radius:x+radius+1]
    mask = np.ones(patch.shape, dtype=np.uint8)
    if vertices is not None:
        mask.fill(0)
        cv2.fillConvexPoly(mask, np.array(vertices, dtype=np.int32) - (x-radius, y-radius), 1)
        mask = cv2.dilate(mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7)))
    templates = []
    for angle in angles:
        matrix = cv2.getRotationMatrix2D((radius, radius), angle, 1)
        image = cv2.warpAffine(patch, matrix, (length, length))
        support = cv2.warpAffine(mask, matrix, (length, length), flags=cv2.INTER_NEAREST)
        templates.append((image, support))
    return radius, x_range, y_range, templates


def locate(frame, bank):
    radius, (left, right), (top, bottom), templates = bank
    search = frame[top-radius:bottom+radius+1, left-radius:right+radius+1]
    highest = -np.inf
    for patch, mask in templates:
        correlation = cv2.matchTemplate(search, patch, cv2.TM_CCOEFF_NORMED, mask=mask)
        correlation[~np.isfinite(correlation)] = -1
        _, score, _, (x, y) = cv2.minMaxLoc(correlation)
        if score > highest:
            highest, best_x, best_y, best = score, x, y, correlation
        # Near-exact matches are already reliable without a rotated template.
        if score >= 0.97:
            break

    def refine(index, profile):
        if 0 < index < len(profile) - 1:
            a, b, c = profile[index-1:index+2]
            curvature = a + c - 2*b
            if curvature < 0:
                return float(np.clip(0.5*(a-c)/curvature, -0.5, 0.5))
        return 0.0

    x, y = best_x, best_y
    return (left+x+refine(x, best[y]), top+y+refine(y, best[:, x]), highest)


def arm_edges(frame, rows, centers, radius):
    """Measure signed horizontal gradients at six off-marker arm boundaries."""
    smooth = cv2.GaussianBlur(frame.astype(np.float32, copy=False), (0, 0), 1.3)
    gradient = np.gradient(smooth, axis=1)[rows]
    found = np.full(centers.shape, np.nan)
    for row, pair in enumerate(centers):
        for side, center in enumerate(pair):
            lo, hi = int(center)-radius, int(center)+radius+1
            sharpness = gradient[row, lo:hi] * (1 if side == 0 else -1)
            if not np.isfinite(sharpness).any():
                continue
            index = int(np.nanargmax(sharpness))
            if 0 < index < len(sharpness)-1 and sharpness[index] >= 0.12:
                found[row, side] = lo + index
    return found


def track_sequence(raw):
    ref = highpass(raw[REFERENCE].astype(np.float32))
    banks = [template_bank(ref, xy, 13, xr, yr, angles, vertices)
             for xy, vertices, xr, yr, angles in TRIANGLES]
    matched = np.empty((len(raw), 2, 3))
    for i, image in enumerate(raw):
        features = highpass(image.astype(np.float32))
        matched[i] = [locate(features, bank) for bank in banks]

    initial = matched[:, :, :2].copy()
    length = np.linalg.norm(initial[:, 1]-initial[:, 0], axis=1)
    automatic = ((matched[:, :, 2].min(axis=1) >= MIN_NCC)
                 & (np.abs(length-length[REFERENCE]) <= MAX_SPACING_ERROR))
    observed = np.where(automatic[:, None, None], initial, np.nan)
    method = np.where(automatic, "two_template", "pose_interpolated").astype("<U20")
    for i, points in INSPECTED.items():
        if not automatic[i]:
            observed[i] = [point if point is not None else (np.nan, np.nan) for point in points]
            method[i] = "two_visual" if points[1] is not None else "one_visual"
    return matched, observed, method


def rigid_matrices(markers, method):
    ref = markers[REFERENCE]
    vector = markers[:, 1]-markers[:, 0]
    spacing = np.linalg.norm(vector, axis=1)
    measured = np.isfinite(spacing)
    frames = np.arange(len(markers))
    direction = np.arctan2(vector[measured, 1], vector[measured, 0])
    known = direction[0]-np.unwrap(direction)
    angle = np.interp(frames, frames[measured], known)
    cosine, sine = np.cos(angle), np.sin(angle)
    rotations = np.array([[cosine, -sine], [sine, cosine]]).transpose(2, 0, 1)

    ref_center = ref.mean(axis=0)
    center = markers.mean(axis=1)
    translation = ref_center - np.einsum("nij,nj->ni", rotations, center)
    # If one marker is clear, retain its translation and use the interpolated angle.
    single = method == "one_visual"
    translation[single] = ref[0]-np.einsum("nij,nj->ni", rotations[single], markers[single, 0])
    known_position = measured | single
    translation = np.column_stack([
        np.interp(frames, frames[known_position], translation[known_position, dimension])
        for dimension in range(2)
    ])
    transformed = np.einsum("nij,nkj->nki", rotations, markers) + translation[:, None]
    matrix = np.concatenate((rotations, translation[..., None]), axis=2)
    return matrix, spacing, np.degrees(angle), transformed


def write_registered(raw, matrix, out, contour_hint):
    width, height = raw.shape[2], raw.shape[1]
    edge_error = np.full((len(raw), 2), np.nan)
    valid_fraction = np.empty(len(raw))
    coverage_input = np.ones((height, width), dtype=np.float32)
    with tempfile.TemporaryDirectory(dir=out, prefix=".registration_") as temp:
        staging = Path(temp) / "registered_all.npy"
        registered = np.lib.format.open_memmap(staging, mode="w+", dtype="<f8", shape=raw.shape)
        for i, native in enumerate(raw):
            transform = matrix[i]
            warped = cv2.warpAffine(native, transform, (width, height), flags=cv2.INTER_LINEAR)
            coverage = cv2.warpAffine(coverage_input, transform, (width, height),
                                      flags=cv2.INTER_LINEAR)
            warped[coverage < 1.0] = np.nan
            registered[i] = warped
            valid_fraction[i] = np.isfinite(warped).mean()
            for j, image in enumerate((native, warped)):
                points = arm_edges(image, ARM_ROWS, contour_hint, radius=15)
                if np.isfinite(points).sum() >= 4:
                    edge_error[i, j] = np.nanmedian(np.abs(points-contour_hint))
        registered.flush()
        del registered
        staging.replace(out / "registered_all.npy")
    return edge_error, valid_fraction


def frame_spans(condition):
    indices = np.flatnonzero(condition)
    groups = np.split(indices, np.flatnonzero(np.diff(indices) > 1)+1)
    return ", ".join(f"{g[0]}–{g[-1]}" if len(g) > 1 else str(g[0])
                     for g in groups if len(g)) or "none"


def save_tracking(out, declared, matched, observed, adjusted, method, matrix, rotation,
                  spacing, edge_error, valid_fraction, good):
    names = ["frame", "in_header", "method", "auto_a_ncc", "auto_b_ncc",
             "native_a_x", "native_a_y", "native_b_x", "native_b_y",
             "registered_a_x", "registered_a_y", "registered_b_x", "registered_b_y",
             "m00", "m01", "tx", "m10", "m11", "ty", "rotation_deg",
             "marker_spacing_px", "raw_contour_error_px", "registered_contour_error_px",
             "valid_pixel_fraction", "passes_qc"]
    with (out / "tracking.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(names)
        for i, kind in enumerate(method):
            values = np.r_[matched[i, :, 2], observed[i].ravel(), adjusted[i].ravel(),
                           matrix[i].ravel(), rotation[i], spacing[i], edge_error[i],
                           valid_fraction[i]]
            writer.writerow([i, int(i < declared), kind,
                             *[f"{v:.10g}" if np.isfinite(v) else "" for v in values],
                             int(good[i])])


def show_markers(ax, points):
    for point, color, name in zip(points, COLORS, ("A", "B")):
        if np.isfinite(point).all():
            ax.scatter(*point, s=64, color=color, marker="+", lw=1.35)
            ax.annotate(name, point, xytext=(7, -6), textcoords="offset points",
                        color=color, weight="bold")


def plot_markers(out, ref_frame, ref_markers):
    fig, axes = plt.subplots(1, 3, figsize=(11, 4.0), layout="constrained",
                             gridspec_kw={"width_ratios": [1.5, 1, 1]})
    limits = (29, 38.5)
    for ax in axes:
        panel = ax.imshow(ref_frame, cmap="inferno", vmin=limits[0], vmax=limits[1],
                          interpolation="nearest")
        ax.set_axis_off()
    axes[0].set_title(f"Reference frame {REFERENCE}")
    show_markers(axes[0], ref_markers)
    for j, ax in enumerate(axes[1:]):
        _, vertices, *_ = TRIANGLES[j]
        x, y = ref_markers[j]
        ax.set(xlim=(x-18, x+18), ylim=(y+18, y-18))
        ax.add_patch(Polygon(vertices, closed=True, fill=False, edgecolor=COLORS[j], lw=1.25))
        ax.scatter(x, y, s=125, marker="+", color=COLORS[j], lw=1.55)
        ax.set_title(f"Triangle {'AB'[j]}\n(x={x:.2f}, y={y:.2f})")
    fig.colorbar(panel, ax=axes, label="Original IR pixel value", shrink=.80)
    fig.savefig(out / "01_triangle_markers.png", dpi=160)
    plt.close(fig)


def plot_comparison(out, raw, registered, observed, adjusted, method, good):
    indices = [730, 2390, 2593, 2660, 2699]
    fig, axes = plt.subplots(2, len(indices), figsize=(13.5, 5.2), layout="constrained")
    ref = observed[REFERENCE]
    for col, i in enumerate(indices):
        # Keep limits identical between each original and registered pair.
        low, high = np.percentile(raw[i], [3, 99.6])
        for k, (im, points) in enumerate([(raw[i], observed[i]), (registered[i], adjusted[i])]):
            ax = axes[k, col]
            ax.imshow(im, cmap="inferno", vmin=low, vmax=high, interpolation="nearest")
            show_markers(ax, points)
            if k == 1:
                ax.scatter(*ref.T, marker="o", s=74, facecolors="none", edgecolors="white", lw=.8)
            ax.set_axis_off()
            status = "pass" if good[i] else ("estimated pose" if method[i] == "pose_interpolated"
                                             else "contour flagged")
            ax.set_title(f"Raw {i}" if k == 0 else f"Rigid {i}\n{status}")
    fig.suptitle("Triangle-based registration to frame 0 · white circles mark reference centers",
                 fontsize=13)
    fig.savefig(out / "02_registration_comparison.png", dpi=160)
    plt.close(fig)


def plot_tracking(out, declared, observed, adjusted, method, edge_error, rotation):
    fig, axes = plt.subplots(3, 1, figsize=(12, 7.3), sharex=True, layout="constrained")
    frames = np.arange(len(method))
    colors = ("#117683", "#a15211")
    for j, color in enumerate(colors):
        label = "AB"[j]
        for k in range(2):
            axes[0].plot(frames, observed[:, j, k]-observed[REFERENCE, j, k],
                         color=color, lw=1, ls=["-", "--"][k], label=f"{label} {'xy'[k]}")
        for positions, linestyle, label_prefix in ((observed, "--", "Before"), (adjusted, "-", "After")):
            error = np.linalg.norm(positions[:, j]-observed[REFERENCE, j], axis=1)
            axes[1].plot(frames, error, color=color, lw=1, ls=linestyle,
                         label=f"{label_prefix} · {label}")
    axes[0].set_ylabel("Native displacement (px)")
    rotation_axis = axes[0].twinx()
    rotation_axis.plot(frames, rotation, color="#6d4da3", alpha=.65, label="Applied rotation", lw=.8)
    rotation_axis.set_ylabel("Applied rotation (°)", color="#6d4da3")
    axes[1].set_ylabel("Error to reference (px)")
    axes[2].plot(frames, edge_error[:, 0], color="#89939b", label="Before", lw=1)
    axes[2].plot(frames, edge_error[:, 1], color="#117683", label="After", lw=1)
    axes[2].axhline(MAX_CONTOUR_ERROR, ls=":", color="#9f2f1b", label="Contour threshold")
    axes[2].set(xlabel="Frame index (zero-based)", ylabel="Arm contour error (px)")
    for ax in axes:
        ax.axvspan(declared-.5, len(method)-.5, color="#ced8e8", alpha=.55)
        for i in np.flatnonzero(method == "pose_interpolated"):
            ax.axvspan(i-.5, i+.5, color="#f1bb43", alpha=.35, lw=0)
        ax.set_xlim(-3, len(method)+2)
        ax.grid(alpha=.2)
        ax.legend(loc="upper left", ncol=4, fontsize=8)
    fig.suptitle("Tracking quality · amber = estimated pose, gray = extra file layers")
    fig.savefig(out / "03_tracking_quality.png", dpi=160)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--output", type=Path, default=HERE,
                        help="Directory for registered data, tracking and figures (default: %(default)s)")
    args = parser.parse_args()
    cv2.setNumThreads(1)
    raw, declared, offset, size = read_envi(args.data)
    if raw.shape != (2735, 240, 320) or declared != 2700:
        parser.error("Marker annotations are specific to the supplied 20241211_1 recording.")
    out = args.output
    out.mkdir(parents=True, exist_ok=True)
    print(f"Tracking both triangles across {len(raw)} native frames...", flush=True)
    matched, observed, method = track_sequence(raw)
    plot_markers(out, raw[REFERENCE], observed[REFERENCE])
    matrix, spacing, angle, adjusted = rigid_matrices(observed, method)
    hint = arm_edges(raw[REFERENCE], ARM_ROWS, ARM_EDGE_SEEDS, radius=7).astype(int)
    print("Resampling and writing the full float64 sequence...", flush=True)
    edge_error, valid_fraction = write_registered(raw, matrix, out, hint)
    registered = np.load(out / "registered_all.npy", mmap_mode="r")
    spacing_ok = np.abs(spacing-spacing[REFERENCE]) <= MAX_SPACING_ERROR
    good = spacing_ok & (edge_error[:, 1] <= MAX_CONTOUR_ERROR)
    save_tracking(out, declared, matched, observed, adjusted, method, matrix, angle,
                  spacing, edge_error, valid_fraction, good)
    plot_comparison(out, raw, registered, observed, adjusted, method, good)
    plot_tracking(out, declared, observed, adjusted, method, edge_error, angle)

    measured = np.isfinite(spacing)
    before = np.linalg.norm(observed[measured]-observed[REFERENCE], axis=-1)
    after = np.linalg.norm(adjusted[measured]-observed[REFERENCE], axis=-1)
    paired = np.isfinite(edge_error).all(axis=1) & measured
    contour = edge_error[paired]
    rows = [
        f"Source: {args.data.resolve()}",
        f"ENVI size: {size:,} bytes, header offset {offset}, dtype {raw.dtype.str}",
        f"Header: {declared} frames (0–{declared-1}); output: {len(raw)} layers "
        f"(0–{len(raw)-1}) in original order, 35 extra physical layers included.",
        f"Reference {REFERENCE}; A and B (x,y): {observed[REFERENCE].round(3).tolist()}",
        f"Reference marker spacing: {spacing[REFERENCE]:.3f} px",
        f"Automatic two-marker poses: {np.count_nonzero(method == 'two_template')}",
        f"Visually checked two-marker poses: {frame_spans(method == 'two_visual')}",
        f"Visually checked one-marker translation with interpolated angle: "
        f"{frame_spans(method == 'one_visual')}",
        f"Interpolated pose only: {frame_spans(method == 'pose_interpolated')}",
        f"Two-marker median error before/after (A,B), px: "
        f"{np.median(before, axis=0).round(3).tolist()} / "
        f"{np.median(after, axis=0).round(3).tolist()}",
        f"Paired contour median before/after, px: {np.median(contour, axis=0).tolist()}",
        f"Paired contour 95th percentile before/after, px: "
        f"{np.percentile(contour, 95, axis=0).tolist()}",
        f"QC pass: {good[:declared].sum()}/{declared} header frames, "
        f"{good[declared:].sum()}/{len(raw)-declared} extra layers.",
        f"Flagged for quantitative reuse: {frame_spans(~good)}",
        f"Valid area range: {valid_fraction.min()*100:.2f}%–{valid_fraction.max()*100:.2f}%",
        "NaN marks invalid resampling borders. Only IR values are in registered_all.npy.",
        "The rigid transform cannot correct out-of-plane changes or deformation.",
    ]
    summary = "\n".join(rows)+"\n"
    (out / "Registration_QC.txt").write_text(summary, encoding="utf-8")
    print(summary)


if __name__ == "__main__":
    main()
