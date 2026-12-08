import subprocess
from pathlib import Path

import pytest

from focalpoint.video import build_ffmpeg_command, ffmpeg_available, to_vertical


def test_blur_command_targets_1080x1920_and_keeps_audio_optional():
    cmd = build_ffmpeg_command(Path("in.mov"), Path("out.mp4"), mode="blur")
    joined = " ".join(cmd)
    assert "1080:1920" in joined
    assert "boxblur" in joined
    assert "-map 0:a?" in joined
    assert cmd[-1] == "out.mp4"


def test_crop_command_uses_centre_crop():
    cmd = build_ffmpeg_command(Path("in.mp4"), Path("out.mp4"), mode="crop")
    joined = " ".join(cmd)
    assert "force_original_aspect_ratio=increase" in joined
    assert "boxblur" not in joined


def test_max_seconds_adds_trim_flag():
    cmd = build_ffmpeg_command(Path("in.mp4"), Path("out.mp4"), max_seconds=15)
    i = cmd.index("-t")
    assert cmd[i + 1] == "15"


def test_unknown_mode_raises():
    with pytest.raises(ValueError):
        build_ffmpeg_command(Path("a.mp4"), Path("b.mp4"), mode="stretch")  # type: ignore[arg-type]


@pytest.mark.skipif(not ffmpeg_available(), reason="ffmpeg not installed")
@pytest.mark.parametrize("mode", ["crop", "blur"])
def test_end_to_end_produces_vertical_video(tmp_path, mode):
    src = tmp_path / "landscape.mp4"
    dst = tmp_path / "vertical.mp4"
    # Generate a 2-second 640x360 test clip with a silent audio track.
    subprocess.run(
        [
            "ffmpeg", "-y", "-loglevel", "error",
            "-f", "lavfi", "-i", "testsrc=size=640x360:rate=25:duration=2",
            "-f", "lavfi", "-i", "anullsrc=r=44100:cl=stereo",
            "-shortest", "-c:v", "libx264", "-c:a", "aac", str(src),
        ],
        check=True,
    )
    to_vertical(src, dst, mode=mode)
    probe = subprocess.run(
        [
            "ffprobe", "-v", "error", "-select_streams", "v:0",
            "-show_entries", "stream=width,height", "-of", "csv=p=0", str(dst),
        ],
        capture_output=True, text=True, check=True,
    )
    assert probe.stdout.strip() == "1080,1920"
