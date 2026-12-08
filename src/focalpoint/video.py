"""Convert any video to 9:16 vertical format by calling ffmpeg."""
from __future__ import annotations

import shutil
import subprocess
from pathlib import Path
from typing import Literal

Mode = Literal["crop", "blur"]

WIDTH, HEIGHT = 1080, 1920  # 9:16 full-HD vertical
MODES: tuple[Mode, ...] = ("crop", "blur")


def build_ffmpeg_command(
    src: Path,
    dst: Path,
    mode: Mode = "blur",
    max_seconds: float | None = None,
) -> list[str]:
    """Return the ffmpeg argv that converts `src` to a 1080x1920 H.264 MP4 at `dst`.

    crop: fill the frame and centre-crop whatever overflows.
    blur: keep the whole frame and put a blurred copy of it behind.
    """
    if mode == "crop":
        video_filter = (
            f"scale={WIDTH}:{HEIGHT}:force_original_aspect_ratio=increase,"
            f"crop={WIDTH}:{HEIGHT},setsar=1[v]"
        )
        filter_complex = f"[0:v]{video_filter}"
    elif mode == "blur":
        filter_complex = (
            f"[0:v]split=2[bgsrc][fgsrc];"
            f"[bgsrc]scale={WIDTH}:{HEIGHT}:force_original_aspect_ratio=increase,"
            f"crop={WIDTH}:{HEIGHT},boxblur=20:5[bg];"
            f"[fgsrc]scale={WIDTH}:{HEIGHT}:force_original_aspect_ratio=decrease[fg];"
            f"[bg][fg]overlay=(W-w)/2:(H-h)/2,setsar=1[v]"
        )
    else:
        raise ValueError(f"unknown mode {mode!r}; expected one of {MODES}")

    cmd = [
        "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
        "-i", str(src),
        "-filter_complex", filter_complex,
        "-map", "[v]", "-map", "0:a?",
        "-c:v", "libx264", "-preset", "veryfast", "-crf", "23", "-pix_fmt", "yuv420p",
        "-c:a", "aac", "-b:a", "128k",
        "-movflags", "+faststart",
    ]
    if max_seconds is not None:
        cmd += ["-t", str(max_seconds)]
    cmd.append(str(dst))
    return cmd


def ffmpeg_available() -> bool:
    return shutil.which("ffmpeg") is not None


def to_vertical(
    src: Path,
    dst: Path,
    mode: Mode = "blur",
    max_seconds: float | None = None,
    timeout: float = 600,
) -> Path:
    """Convert `src` to vertical video at `dst` and return `dst`."""
    if not ffmpeg_available():
        raise RuntimeError("ffmpeg is not installed or not on PATH")
    cmd = build_ffmpeg_command(src, dst, mode=mode, max_seconds=max_seconds)
    result = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, check=False)
    if result.returncode != 0 or not dst.exists():
        raise RuntimeError(f"ffmpeg failed: {result.stderr.strip() or 'no output'}")
    return dst
