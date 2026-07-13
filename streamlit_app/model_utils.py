from pathlib import Path
import os

import requests
import streamlit as st
from ultralytics import YOLO

from config import MODEL_CACHE_DIR, MODEL_PATH, MODEL_URL


def ensure_model_file(model_path: Path = MODEL_PATH, model_url: str = MODEL_URL) -> Path:
    model_path = Path(model_path)
    if model_path.exists() and model_path.stat().st_size > 0:
        return model_path

    if not model_url:
        raise FileNotFoundError(
            f"Model file not found at {model_path}. Set MODEL_URL or provide MODEL_PATH."
        )

    MODEL_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    tmp_path = model_path.with_suffix(model_path.suffix + ".download")

    with st.status("Downloading model weights...", expanded=False) as status:
        response = requests.get(model_url, stream=True, timeout=60)
        response.raise_for_status()
        total = int(response.headers.get("content-length", "0") or 0)
        downloaded = 0
        progress = st.progress(0)

        with tmp_path.open("wb") as f:
            for chunk in response.iter_content(chunk_size=1024 * 1024):
                if not chunk:
                    continue
                f.write(chunk)
                downloaded += len(chunk)
                if total:
                    progress.progress(min(downloaded / total, 1.0))

        os.replace(tmp_path, model_path)
        progress.progress(1.0)
        status.update(label="Model ready", state="complete")

    return model_path


@st.cache_resource(show_spinner=False)
def load_yolo_model(model_path: str):
    return YOLO(model_path)
