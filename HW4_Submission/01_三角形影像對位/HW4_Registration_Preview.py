"""Reproduce the full-sequence registration preview at 30 fps."""

import argparse
from pathlib import Path
import shutil
import subprocess
from tempfile import TemporaryDirectory

from HW4_Registration import HERE, cv2, np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=HERE,
                        help="Preview output directory (default: %(default)s)")
    args = parser.parse_args()
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        parser.error("ffmpeg with libx264 is needed to render the preview.")
    frames = np.load(HERE/"registered_all.npy", mmap_mode="r", allow_pickle=False)
    _, height, width = frames.shape
    args.output.mkdir(parents=True, exist_ok=True)

    with TemporaryDirectory(dir=args.output, prefix=".registration_preview_") as temp:
        pending = Path(temp)/"registered_preview.mp4"
        command = [
            ffmpeg, "-v", "error", "-f", "rawvideo", "-pixel_format", "bgr24",
            "-video_size", f"{width}x{height}", "-framerate", "30", "-i", "pipe:0",
            "-vf", f"scale={width*2}:{height*2}:flags=neighbor",
            "-an", "-c:v", "libx264", "-preset", "fast", "-crf", "17",
            "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(pending),
        ]
        with subprocess.Popen(command, stdin=subprocess.PIPE) as writer:
            for frame in frames:
                finite = np.isfinite(frame)
                levels = np.zeros(frame.shape, dtype=np.uint8)
                levels[finite] = np.rint(np.clip((frame[finite]-29)/(44.5-29), 0, 1)*255)
                color = cv2.applyColorMap(levels, cv2.COLORMAP_INFERNO)
                color[~finite] = (22, 22, 22)
                writer.stdin.write(color.tobytes())
            writer.stdin.close()
            if writer.wait():
                raise RuntimeError("Preview encoding failed.")
        pending.replace(args.output/"registered_preview.mp4")
    print(f"Exported {len(frames)} registered preview frames.")


if __name__ == "__main__":
    main()
