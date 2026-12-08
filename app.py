"""FocalPoint AI: Streamlit front end for background removal and vertical video."""
from __future__ import annotations

import io
import tempfile
from pathlib import Path

import numpy as np
import streamlit as st
from PIL import Image

from focalpoint.background import composite, refine_mask, to_rgba
from focalpoint.segmentation import Segmenter
from focalpoint.video import ffmpeg_available, to_vertical

MAX_SIDE = 1024  # cap image resolution to keep CPU inference and memory bounded

st.set_page_config(page_title="FocalPoint AI", page_icon="🎯", layout="wide")


@st.cache_resource(show_spinner="Loading DeepLabv3-ResNet101 weights…")
def get_segmenter() -> Segmenter:
    return Segmenter()


def hex_to_rgb(value: str) -> tuple[int, int, int]:
    value = value.lstrip("#")
    return tuple(int(value[i : i + 2], 16) for i in (0, 2, 4))  # type: ignore[return-value]


def to_png_bytes(array: np.ndarray) -> bytes:
    buffer = io.BytesIO()
    Image.fromarray(array).save(buffer, format="PNG")
    return buffer.getvalue()


def background_tab() -> None:
    # Options sit in their own column beside the content, so they only appear on this tab.
    options, body = st.columns([1, 3])
    with options:
        st.subheader("Background options")
        output = st.radio("Output", ["Transparent PNG", "Solid background"], key="bg_output")
        colour = st.color_picker(
            "Background colour", "#FFFFFF",
            disabled=output == "Transparent PNG", key="bg_colour",
        )
        keep_largest = st.checkbox("Keep largest object only", value=True, key="bg_keep")
        smoothing = st.slider("Edge smoothing (sigma)", 0.0, 5.0, 2.0, 0.5, key="bg_smooth")

    with body:
        uploaded = st.file_uploader(
            "Upload an ad or product image",
            type=["jpg", "jpeg", "png", "webp"],
            key="bg_upload",
        )
        if uploaded is None:
            st.info("Upload an image to begin.")
            return

        image = Image.open(uploaded).convert("RGB")
        image.thumbnail((MAX_SIDE, MAX_SIDE))
        rgb = np.asarray(image)

        with st.spinner("Segmenting…"):
            soft_mask = get_segmenter().foreground_mask(image)

        mask = refine_mask(soft_mask, keep_largest=keep_largest, blur_sigma=smoothing)
        if output == "Transparent PNG":
            result = to_rgba(rgb, mask)
        else:
            result = composite(rgb, mask, hex_to_rgb(colour))

        left, right = st.columns(2)
        left.image(rgb, caption="Original", use_column_width=True)
        right.image(result, caption="Result", use_column_width=True)

        st.download_button(
            "Download PNG", to_png_bytes(result), file_name="focalpoint.png", mime="image/png"
        )


def video_tab() -> None:
    options, body = st.columns([1, 3])
    with options:
        st.subheader("Video options")
        mode = st.radio(
            "Framing",
            ["blur", "crop"],
            format_func=lambda m: {
                "blur": "Blurred background (keep full frame)",
                "crop": "Fill and centre-crop",
            }[m],
            key="vid_mode",
        )
        max_seconds = st.number_input(
            "Trim to first N seconds (0 = keep full length)",
            min_value=0, max_value=600, value=0, step=5, key="vid_trim",
        )

    with body:
        st.caption("Convert any video to 1080×1920 (9:16) for Reels, Shorts, or TikTok.")
        if not ffmpeg_available():
            st.error("ffmpeg is not installed on this machine. Install it or run the Docker image.")
            return

        uploaded = st.file_uploader(
            "Upload a video",
            type=["mp4", "mov", "avi", "mkv", "webm", "m4v"],
            key="vid_upload",
        )
        if uploaded is None:
            st.info("Upload a video to begin.")
            return

        if not st.button("Convert to vertical", type="primary"):
            return

        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp) / f"input{Path(uploaded.name).suffix.lower() or '.mp4'}"
            dst = Path(tmp) / "vertical.mp4"
            src.write_bytes(uploaded.getbuffer())
            try:
                with st.spinner("Rendering vertical video… this can take a few minutes."):
                    to_vertical(
                        src, dst, mode=mode,
                        max_seconds=float(max_seconds) if max_seconds else None,
                    )
            except RuntimeError as exc:
                st.error(str(exc))
                return
            video_bytes = dst.read_bytes()

        st.video(video_bytes)
        st.download_button(
            "Download MP4", video_bytes, file_name="vertical.mp4", mime="video/mp4"
        )


st.title("🎯 FocalPoint AI")
background_tab_ui, video_tab_ui = st.tabs(["Background removal", "Vertical video"])
with background_tab_ui:
    background_tab()
with video_tab_ui:
    video_tab()
