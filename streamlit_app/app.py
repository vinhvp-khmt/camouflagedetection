from __future__ import annotations

from datetime import datetime
from pathlib import Path

import streamlit as st

from config import (
    DEFAULT_CONF,
    DEFAULT_IMGSZ,
    DEFAULT_IOU,
    HISTORY_DIR,
    IMAGE_EXTENSIONS,
    MODEL_PATH,
    MODEL_URL,
    OUTPUT_DIR,
    VIDEO_EXTENSIONS,
)
from inference import predict_image, predict_video
from model_utils import ensure_model_file, load_yolo_model
from storage import create_history_dir, list_history, prune_history, save_metadata, save_upload


st.set_page_config(page_title="Camouflaged Animal Segmentation", layout="wide")


def inject_css() -> None:
    st.markdown(
        """
        <style>
        .main .block-container {
            max-width: 1180px;
            padding-top: 1.5rem;
        }
        .metric-row {
            display: grid;
            grid-template-columns: repeat(4, minmax(0, 1fr));
            gap: 0.75rem;
        }
        .small-muted {
            color: #667085;
            font-size: 0.9rem;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def file_kind(filename: str) -> str | None:
    suffix = Path(filename).suffix.lower()
    if suffix in IMAGE_EXTENSIONS:
        return "image"
    if suffix in VIDEO_EXTENSIONS:
        return "video"
    return None


def render_metrics(metadata: dict) -> None:
    cols = st.columns(4)
    cols[0].metric("Detections", metadata.get("detections", 0))
    best_conf = metadata.get("best_confidence")
    cols[1].metric("Best confidence", f"{best_conf:.3f}" if best_conf is not None else "-")
    cols[2].metric("Elapsed", f"{metadata.get('elapsed_seconds', 0):.2f}s")
    cols[3].metric("Image size", metadata.get("imgsz", "-"))


def render_output(path: Path, media_type: str) -> None:
    if media_type == "image":
        st.image(str(path), caption=path.name, use_container_width=True)
    elif media_type == "video":
        st.video(str(path))


def render_download(path: Path, key: str | None = None) -> None:
    mime = "video/mp4" if path.suffix.lower() == ".mp4" else "image/png"
    st.download_button(
        "Download output",
        data=path.read_bytes(),
        file_name=path.name,
        mime=mime,
        use_container_width=True,
        key=key,
    )


inject_css()
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
HISTORY_DIR.mkdir(parents=True, exist_ok=True)

st.title("Camouflaged Animal Segmentation")
st.caption("Upload an image or video, run the trained YOLO segmentation model, and keep results in session history.")

with st.sidebar:
    st.subheader("Model")
    st.text_input("Model URL", value=MODEL_URL, disabled=True)
    st.caption(f"Cache path: `{MODEL_PATH}`")

    st.subheader("Inference")
    imgsz = st.select_slider("Image size", options=[512, 640, 704, 768, 896], value=DEFAULT_IMGSZ)
    conf = st.slider("Confidence", 0.01, 0.90, DEFAULT_CONF, 0.01)
    iou = st.slider("IoU", 0.10, 0.95, DEFAULT_IOU, 0.01)
    device_choice = st.selectbox("Device", ["auto", "cpu", "0"], index=0)
    device = None if device_choice == "auto" else device_choice

    with st.expander("Video limits", expanded=False):
        frame_stride = st.slider("Frame stride", 1, 10, 2)
        max_seconds = st.slider("Max seconds", 3, 120, 30)

tabs = st.tabs(["Process", "History"])

with tabs[0]:
    uploaded = st.file_uploader(
        "Upload image or video",
        type=sorted([ext.lstrip(".") for ext in IMAGE_EXTENSIONS | VIDEO_EXTENSIONS]),
    )

    if uploaded is None:
        st.info("Upload an image or video to start.")
    else:
        media_type = file_kind(uploaded.name)
        if media_type is None:
            st.error("Unsupported file type.")
            st.stop()

        left, right = st.columns([1, 1], gap="large")
        with left:
            st.subheader("Input")
            if media_type == "image":
                st.image(uploaded, use_container_width=True)
            else:
                st.video(uploaded)

        with right:
            st.subheader("Output")
            run = st.button("Process", type="primary", use_container_width=True)

            if run:
                try:
                    model_path = ensure_model_file()
                    model = load_yolo_model(str(model_path))

                    item_dir = create_history_dir()
                    input_path = save_upload(uploaded, item_dir)
                    output_path = item_dir / ("output.png" if media_type == "image" else "output.mp4")

                    if media_type == "image":
                        stats = predict_image(
                            model=model,
                            input_path=input_path,
                            output_path=output_path,
                            imgsz=imgsz,
                            conf=conf,
                            iou=iou,
                            device=device,
                        )
                    else:
                        progress = st.progress(0)
                        stats = predict_video(
                            model=model,
                            input_path=input_path,
                            output_path=output_path,
                            imgsz=imgsz,
                            conf=conf,
                            iou=iou,
                            frame_stride=frame_stride,
                            max_seconds=max_seconds,
                            device=device,
                            progress_callback=progress.progress,
                        )

                    metadata = {
                        **stats,
                        "created_at": datetime.now().isoformat(timespec="seconds"),
                        "media_type": media_type,
                        "input_name": uploaded.name,
                        "output_name": output_path.name,
                        "model_url": MODEL_URL,
                    }
                    save_metadata(item_dir, metadata)
                    prune_history()

                    render_output(output_path, media_type)
                    render_metrics(metadata)
                    render_download(output_path, key="download_process")
                    st.success("Saved to history.")
                except Exception as exc:
                    st.error(f"Processing failed: {type(exc).__name__}: {exc}")

with tabs[1]:
    st.subheader("History")
    history = list_history()
    if not history:
        st.info("No processed files yet.")
    else:
        for item in history:
            label = f"{item.created_at} | {item.media_type} | {item.input_name}"
            with st.expander(label, expanded=False):
                render_output(item.output_path, item.media_type)
                render_metrics(item.metadata)
                render_download(item.output_path, key=f"download_history_{item.run_id}")
