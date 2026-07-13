from __future__ import annotations

from pathlib import Path
import time

import cv2
import numpy as np
from PIL import Image


def _result_stats(result) -> dict:
    boxes = getattr(result, "boxes", None)
    if boxes is None or boxes.conf is None:
        return {"detections": 0, "best_confidence": None}

    conf = boxes.conf.detach().cpu().numpy()
    return {
        "detections": int(len(conf)),
        "best_confidence": float(conf.max()) if len(conf) else None,
    }


def _plot_result_rgb(result) -> np.ndarray:
    plotted_bgr = result.plot(masks=True, boxes=True, labels=True, conf=True)
    return cv2.cvtColor(plotted_bgr, cv2.COLOR_BGR2RGB)


def predict_image(
    model,
    input_path: Path,
    output_path: Path,
    imgsz: int,
    conf: float,
    iou: float,
    device: str | None = None,
) -> dict:
    started = time.time()
    predict_kwargs = {
        "source": str(input_path),
        "imgsz": imgsz,
        "conf": conf,
        "iou": iou,
        "retina_masks": True,
        "verbose": False,
    }
    if device:
        predict_kwargs["device"] = device

    result = model.predict(**predict_kwargs)[0]
    image_rgb = _plot_result_rgb(result)
    Image.fromarray(image_rgb).save(output_path)

    stats = _result_stats(result)
    stats.update(
        {
            "output_name": output_path.name,
            "elapsed_seconds": round(time.time() - started, 2),
            "imgsz": imgsz,
            "conf": conf,
            "iou": iou,
        }
    )
    return stats


def _open_video_writer(output_path: Path, fps: float, width: int, height: int):
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    return cv2.VideoWriter(str(output_path), fourcc, fps, (width, height))


def predict_video(
    model,
    input_path: Path,
    output_path: Path,
    imgsz: int,
    conf: float,
    iou: float,
    frame_stride: int,
    max_seconds: int,
    device: str | None,
    progress_callback=None,
) -> dict:
    started = time.time()
    cap = cv2.VideoCapture(str(input_path))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {input_path}")

    source_fps = cap.get(cv2.CAP_PROP_FPS) or 24.0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)

    frame_stride = max(1, int(frame_stride))
    max_frames_by_time = int(max_seconds * source_fps) if max_seconds > 0 else total_frames
    frame_limit = total_frames if total_frames > 0 else max_frames_by_time
    if max_frames_by_time > 0:
        frame_limit = min(frame_limit, max_frames_by_time)

    output_fps = max(source_fps / frame_stride, 1.0)
    writer = _open_video_writer(output_path, output_fps, width, height)

    processed = 0
    written = 0
    detections = 0
    best_confidence = None

    try:
        frame_index = 0
        while True:
            ok, frame_bgr = cap.read()
            if not ok or frame_index >= frame_limit:
                break

            if frame_index % frame_stride == 0:
                frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
                predict_kwargs = {
                    "source": frame_rgb,
                    "imgsz": imgsz,
                    "conf": conf,
                    "iou": iou,
                    "retina_masks": True,
                    "verbose": False,
                }
                if device:
                    predict_kwargs["device"] = device

                result = model.predict(**predict_kwargs)[0]
                plotted_rgb = _plot_result_rgb(result)
                plotted_bgr = cv2.cvtColor(plotted_rgb, cv2.COLOR_RGB2BGR)
                writer.write(plotted_bgr)

                stats = _result_stats(result)
                detections += stats["detections"]
                if stats["best_confidence"] is not None:
                    best_confidence = max(best_confidence or 0.0, stats["best_confidence"])
                written += 1

                if progress_callback and frame_limit:
                    progress_callback(min(frame_index / frame_limit, 1.0))

            processed += 1
            frame_index += 1
    finally:
        cap.release()
        writer.release()

    if progress_callback:
        progress_callback(1.0)

    return {
        "output_name": output_path.name,
        "elapsed_seconds": round(time.time() - started, 2),
        "source_fps": round(float(source_fps), 2),
        "output_fps": round(float(output_fps), 2),
        "processed_frames": processed,
        "written_frames": written,
        "detections": detections,
        "best_confidence": best_confidence,
        "imgsz": imgsz,
        "conf": conf,
        "iou": iou,
        "frame_stride": frame_stride,
        "max_seconds": max_seconds,
    }
