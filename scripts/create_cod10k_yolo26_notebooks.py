import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "notebooks"
OUT.mkdir(exist_ok=True)


def md(source):
    return {"cell_type": "markdown", "metadata": {}, "source": source.splitlines(True)}


def code(source):
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": source.splitlines(True),
    }


def notebook(cells):
    return {
        "cells": cells,
        "metadata": {
            "kernelspec": {
                "display_name": "Python 3",
                "language": "python",
                "name": "python3",
            },
            "language_info": {"name": "python", "pygments_lexer": "ipython3"},
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }


SETUP = r'''
import os
import sys
import gc
import cv2
import json
import math
import time
import glob
import shutil
import random
import subprocess
from pathlib import Path
from datetime import datetime, timedelta

import numpy as np
import pandas as pd
from tqdm.auto import tqdm

try:
    import torch
except Exception:
    torch = None

SEED = 42
random.seed(SEED)
np.random.seed(SEED)

NOTEBOOK_START = time.time()
KAGGLE_INPUT = Path("/kaggle/input")
KAGGLE_WORKING = Path("/kaggle/working")
PROJECT_DIR = KAGGLE_WORKING / "cod10k_yolo26_project"
DATASET_DIR = PROJECT_DIR / "cod10k_yolo_seg"
LOG_DIR = PROJECT_DIR / "logs"
ARTIFACT_DIR = KAGGLE_WORKING / ARTIFACT_SUBDIR

for p in [PROJECT_DIR, DATASET_DIR, LOG_DIR, ARTIFACT_DIR]:
    p.mkdir(parents=True, exist_ok=True)


def now():
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def elapsed_h():
    return (time.time() - NOTEBOOK_START) / 3600


def log(msg):
    text = f"[{now()} | +{elapsed_h():.2f}h] {msg}"
    print(text, flush=True)
    with open(LOG_DIR / f"{STAGE_NAME}.log", "a", encoding="utf-8") as f:
        f.write(text + "\n")


def gpu_report():
    if torch is None or not torch.cuda.is_available():
        log("GPU: CUDA không khả dụng. Notebook vẫn chạy CPU nhưng training sẽ rất chậm.")
        return
    name = torch.cuda.get_device_name(0)
    total = torch.cuda.get_device_properties(0).total_memory / 1024**3
    reserved = torch.cuda.memory_reserved(0) / 1024**3
    allocated = torch.cuda.memory_allocated(0) / 1024**3
    log(f"GPU: {name} | total={total:.1f}GB | reserved={reserved:.2f}GB | allocated={allocated:.2f}GB")


def clear_cuda():
    gc.collect()
    if torch is not None and torch.cuda.is_available():
        torch.cuda.empty_cache()


log(f"Stage: {STAGE_NAME}")
log(f"Artifact dir: {ARTIFACT_DIR}")
gpu_report()
'''


INSTALL = r'''
def ensure_package(import_name, pip_name=None):
    pip_name = pip_name or import_name
    try:
        __import__(import_name)
        return True
    except Exception:
        log(f"Installing {pip_name} ...")
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "-U", pip_name])
        __import__(import_name)
        return True


ensure_package("ultralytics")
ensure_package("skimage", "scikit-image")

from ultralytics import YOLO

try:
    import ultralytics
    log(f"Ultralytics version: {ultralytics.__version__}")
except Exception:
    pass
'''


DATASET = r'''
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
MASK_HINTS = {"mask", "masks", "gt", "gt_object", "groundtruth", "annotation", "annotations", "label"}
IMAGE_HINTS = {"image", "images", "img", "imgs", "jpg"}


def path_has_hint(path, hints):
    parts = {p.lower() for p in path.parts}
    joined = "/".join(path.parts).lower()
    return any(h in parts or h in joined for h in hints)


def split_from_path(path):
    joined = "/".join(path.parts).lower()
    if any(x in joined for x in ["/train/", "_train", "-train", "training"]):
        return "train"
    if any(x in joined for x in ["/val/", "/valid/", "validation"]):
        return "val"
    if any(x in joined for x in ["/test/", "_test", "-test", "testing"]):
        return "val"
    return "unknown"


def normalize_stem(path):
    stem = path.stem.lower()
    for token in ["_mask", "-mask", "_gt", "-gt", "_object", "-object", "_seg", "-seg"]:
        stem = stem.replace(token, "")
    return stem


def find_cod10k_root():
    candidates = []
    for root in [KAGGLE_INPUT, KAGGLE_WORKING]:
        if not root.exists():
            continue
        for d in [root] + [p for p in root.glob("*") if p.is_dir()]:
            files = list(d.rglob("*"))
            n_img = sum(1 for p in files if p.suffix.lower() in IMAGE_EXTS and not path_has_hint(p, MASK_HINTS))
            n_mask = sum(1 for p in files if p.suffix.lower() in IMAGE_EXTS and path_has_hint(p, MASK_HINTS))
            score = n_img + 2 * n_mask
            if n_img > 50 and n_mask > 50:
                candidates.append((score, d, n_img, n_mask))
    if not candidates:
        raise FileNotFoundError("Không tìm thấy COD10K-v3 trong /kaggle/input. Hãy Add Data: boatshuai/cod10k-v3.")
    candidates.sort(reverse=True, key=lambda x: x[0])
    score, root, n_img, n_mask = candidates[0]
    log(f"Detected dataset root: {root} | images~{n_img}, masks~{n_mask}")
    return root


def collect_pairs(root):
    all_files = [p for p in root.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_EXTS]
    masks = [p for p in all_files if path_has_hint(p, MASK_HINTS)]
    images = [p for p in all_files if not path_has_hint(p, MASK_HINTS)]
    mask_by_key = {}
    for m in masks:
        key = normalize_stem(m)
        old = mask_by_key.get(key)
        if old is None or ("gt_object" in str(m).lower() and "gt_object" not in str(old).lower()):
            mask_by_key[key] = m
    pairs = []
    for img in images:
        key = normalize_stem(img)
        mask = mask_by_key.get(key)
        if mask is not None:
            pairs.append({"image": str(img), "mask": str(mask), "split": split_from_path(img)})
    if len(pairs) < 100:
        raise RuntimeError(f"Chỉ ghép được {len(pairs)} image/mask pairs. Cần kiểm tra lại layout dataset.")
    log(f"Paired image/mask samples: {len(pairs)}")
    return pairs


def stable_split(pairs, val_ratio=0.15):
    train = [p for p in pairs if p["split"] == "train"]
    val = [p for p in pairs if p["split"] == "val"]
    unknown = [p for p in pairs if p["split"] == "unknown"]
    if len(train) < 100 or len(val) < 20:
        rng = random.Random(SEED)
        all_pairs = pairs[:]
        rng.shuffle(all_pairs)
        n_val = max(50, int(len(all_pairs) * val_ratio))
        val = all_pairs[:n_val]
        train = all_pairs[n_val:]
        for p in train:
            p["split"] = "train"
        for p in val:
            p["split"] = "val"
    else:
        for p in train:
            p["split"] = "train"
        for p in val:
            p["split"] = "val"
    log(f"Split: train={len(train)}, val={len(val)}")
    return train + val


def link_or_copy(src, dst):
    src, dst = Path(src), Path(dst)
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        return
    try:
        os.symlink(src, dst)
    except Exception:
        shutil.copy2(src, dst)


def mask_to_yolo_segments(mask_path, min_area=32, simplify_ratio=0.002):
    mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
    if mask is None:
        return None
    h, w = mask.shape[:2]
    binary = (mask > 10).astype(np.uint8) * 255
    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    labels = []
    for c in contours:
        area = cv2.contourArea(c)
        if area < min_area:
            continue
        eps = max(1.0, simplify_ratio * cv2.arcLength(c, True))
        approx = cv2.approxPolyDP(c, eps, True).reshape(-1, 2)
        if len(approx) < 3:
            continue
        approx[:, 0] = np.clip(approx[:, 0], 0, w - 1)
        approx[:, 1] = np.clip(approx[:, 1], 0, h - 1)
        pts = []
        for x, y in approx:
            pts.append(f"{x / w:.6f}")
            pts.append(f"{y / h:.6f}")
        labels.append("0 " + " ".join(pts))
    return labels


def stage_dataset_policy():
    if STAGE_NAME == "stage2":
        return {
            "include_empty_labels": True,
            "empty_train_ratio": 0.15,
            "empty_val_ratio": 0.05,
            "policy_name": "stage2_negative_samples",
        }
    return {
        "include_empty_labels": False,
        "empty_train_ratio": 0.00,
        "empty_val_ratio": 0.00,
        "policy_name": "positive_only",
    }


def prepare_yolo_dataset(force=False):
    meta_path = DATASET_DIR / "pairs.json"
    yaml_path = DATASET_DIR / "data.yaml"
    config_path = DATASET_DIR / "dataset_config.json"
    dataset_policy = stage_dataset_policy()
    if yaml_path.exists() and meta_path.exists() and config_path.exists() and not force:
        old_policy = json.loads(config_path.read_text(encoding="utf-8"))
        if old_policy == dataset_policy:
            log(f"Using existing prepared dataset: {DATASET_DIR}")
            return yaml_path, json.loads(meta_path.read_text(encoding="utf-8"))
        log("Prepared dataset policy changed; rebuilding YOLO dataset.")
    elif yaml_path.exists() and meta_path.exists() and not force:
        log("Prepared dataset has no policy metadata; rebuilding YOLO dataset.")

    for sub in ["images", "labels"]:
        shutil.rmtree(DATASET_DIR / sub, ignore_errors=True)

    root = find_cod10k_root()
    pairs = stable_split(collect_pairs(root))

    positives = {"train": [], "val": []}
    empty = {"train": [], "val": []}
    skipped_bad_mask = 0
    for i, p in enumerate(tqdm(pairs, desc="Convert masks to YOLO-seg")):
        split = p["split"]
        labels = mask_to_yolo_segments(p["mask"])
        if labels is None:
            skipped_bad_mask += 1
            continue
        if labels:
            positives[split].append((i, p, labels))
        else:
            empty[split].append((i, p, labels))

    selected = []
    skipped_empty = 0
    rng = random.Random(SEED + 202)
    for split in ["train", "val"]:
        split_pos = positives[split]
        split_empty = empty[split]
        selected.extend(split_pos)
        if dataset_policy["include_empty_labels"]:
            ratio = dataset_policy["empty_train_ratio"] if split == "train" else dataset_policy["empty_val_ratio"]
            max_empty = int(len(split_pos) * ratio)
            split_empty = split_empty[:]
            rng.shuffle(split_empty)
            selected.extend(split_empty[:max_empty])
            skipped_empty += max(0, len(empty[split]) - max_empty)
        else:
            skipped_empty += len(split_empty)

    selected.sort(key=lambda item: item[0])

    kept = []
    kept_positive = 0
    kept_empty = 0
    for i, p, labels in selected:
        split = p["split"]
        img_path = Path(p["image"])
        ext = img_path.suffix.lower()
        out_name = f"{split}_{i:06d}{ext}"
        out_img = DATASET_DIR / "images" / split / out_name
        out_lbl = DATASET_DIR / "labels" / split / f"{Path(out_name).stem}.txt"
        link_or_copy(img_path, out_img)
        out_lbl.parent.mkdir(parents=True, exist_ok=True)
        if labels:
            out_lbl.write_text("\n".join(labels) + "\n", encoding="utf-8")
            kept_positive += 1
        else:
            out_lbl.write_text("", encoding="utf-8")
            kept_empty += 1
        kept.append({
            "image": str(out_img),
            "mask": p["mask"],
            "label": str(out_lbl),
            "split": split,
            "is_empty_label": not bool(labels),
        })
    yaml_text = f"""path: {DATASET_DIR}
train: images/train
val: images/val
names:
  0: camouflaged_animal
"""
    yaml_path.write_text(yaml_text, encoding="utf-8")
    meta_path.write_text(json.dumps(kept, indent=2), encoding="utf-8")
    config_path.write_text(json.dumps(dataset_policy, indent=2), encoding="utf-8")
    log(
        "Prepared YOLO dataset: "
        f"kept={len(kept)}, positives={kept_positive}, empty_labels={kept_empty}, "
        f"skipped_empty={skipped_empty}, skipped_bad_mask={skipped_bad_mask}, "
        f"policy={dataset_policy['policy_name']}"
    )
    return yaml_path, kept


DATA_YAML, PAIRS = prepare_yolo_dataset(force=False)
log(f"data.yaml: {DATA_YAML}")
'''


METRICS = r'''
from skimage.transform import resize


def read_gt_mask(mask_path, shape=None):
    gt = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
    if gt is None:
        raise FileNotFoundError(mask_path)
    gt = (gt > 10).astype(np.float32)
    if shape is not None and gt.shape[:2] != tuple(shape):
        gt = cv2.resize(gt, (shape[1], shape[0]), interpolation=cv2.INTER_NEAREST)
    return gt


def prediction_probability(result):
    h, w = result.orig_shape
    prob = np.zeros((h, w), dtype=np.float32)
    if result.masks is None or result.boxes is None or len(result.boxes) == 0:
        return prob
    masks = result.masks.data.detach().cpu().numpy()
    confs = result.boxes.conf.detach().cpu().numpy()
    for mask, conf in zip(masks, confs):
        if mask.shape != (h, w):
            mask = cv2.resize(mask.astype(np.float32), (w, h), interpolation=cv2.INTER_LINEAR)
        prob = np.maximum(prob, mask.astype(np.float32) * float(conf))
    return np.clip(prob, 0, 1)


def f_measure_curve(pred, gt, beta2=0.3):
    thresholds = np.linspace(0, 1, 256)
    gt_bool = gt.astype(bool)
    gt_sum = gt_bool.sum()
    scores = []
    for t in thresholds:
        pb = pred >= t
        tp = np.logical_and(pb, gt_bool).sum()
        precision = tp / (pb.sum() + 1e-8)
        recall = tp / (gt_sum + 1e-8)
        f = (1 + beta2) * precision * recall / (beta2 * precision + recall + 1e-8)
        scores.append(f)
    return float(np.max(scores)), float(np.mean(scores))


def object_score(region):
    if region.size == 0:
        return 0.0
    mean = region.mean()
    std = region.std()
    return float(2 * mean / (mean * mean + 1 + std + 1e-8))


def centroid(gt):
    ys, xs = np.where(gt > 0.5)
    if len(xs) == 0:
        return gt.shape[1] // 2, gt.shape[0] // 2
    return int(round(xs.mean())), int(round(ys.mean()))


def ssim_region(pred, gt):
    if pred.size == 0:
        return 0.0
    x = pred.astype(np.float32)
    y = gt.astype(np.float32)
    ux, uy = x.mean(), y.mean()
    vx, vy = x.var(), y.var()
    cxy = ((x - ux) * (y - uy)).mean()
    alpha = 4 * ux * uy * cxy
    beta = (ux * ux + uy * uy) * (vx + vy)
    if alpha != 0:
        return float(alpha / (beta + 1e-8))
    if alpha == 0 and beta == 0:
        return 1.0
    return 0.0


def s_measure(pred, gt, alpha=0.5):
    gt_bool = gt > 0.5
    y = gt_bool.mean()
    if y == 0:
        return float(1 - pred.mean())
    if y == 1:
        return float(pred.mean())
    fg = pred[gt_bool]
    bg = 1 - pred[~gt_bool]
    o_fg = object_score(fg)
    o_bg = object_score(bg)
    s_object = y * o_fg + (1 - y) * o_bg
    h, w = gt.shape
    cx, cy = centroid(gt)
    regions = [
        (slice(0, cy), slice(0, cx)),
        (slice(0, cy), slice(cx, w)),
        (slice(cy, h), slice(0, cx)),
        (slice(cy, h), slice(cx, w)),
    ]
    weights = [
        cx * cy / (w * h),
        (w - cx) * cy / (w * h),
        cx * (h - cy) / (w * h),
        (w - cx) * (h - cy) / (w * h),
    ]
    s_region = sum(weights[i] * ssim_region(pred[regions[i]], gt[regions[i]]) for i in range(4))
    return float(alpha * s_object + (1 - alpha) * s_region)


def e_measure(pred, gt):
    gt = gt.astype(np.float32)
    pred = pred.astype(np.float32)
    if gt.max() == 0:
        return float(1 - pred.mean())
    if gt.min() == 1:
        return float(pred.mean())
    fm = pred - pred.mean()
    gm = gt - gt.mean()
    align = 2 * gm * fm / (gm * gm + fm * fm + 1e-8)
    enhanced = ((align + 1) ** 2) / 4
    return float(enhanced.mean())


def cod_metrics_single(pred, gt):
    pred = np.clip(pred.astype(np.float32), 0, 1)
    gt = (gt > 0.5).astype(np.float32)
    pred_bin = pred >= 0.5
    gt_bin = gt.astype(bool)
    inter = np.logical_and(pred_bin, gt_bin).sum()
    union = np.logical_or(pred_bin, gt_bin).sum()
    iou = inter / (union + 1e-8)
    dice = 2 * inter / (pred_bin.sum() + gt_bin.sum() + 1e-8)
    max_f, mean_f = f_measure_curve(pred, gt)
    return {
        "MAE": float(np.mean(np.abs(pred - gt))),
        "IoU@0.5": float(iou),
        "Dice@0.5": float(dice),
        "maxF": max_f,
        "meanF": mean_f,
        "Smeasure": s_measure(pred, gt),
        "Emeasure": e_measure(pred, gt),
    }


def evaluate_cod_metrics(weights_path, pairs, imgsz=768, max_images=None, conf=0.001, name="eval", max_hours=11.75, min_images=50):
    val_pairs = [p for p in pairs if p["split"] == "val"]
    if max_images is not None and len(val_pairs) > max_images:
        rng = random.Random(SEED)
        val_pairs = rng.sample(val_pairs, max_images)
    images = [p["image"] for p in val_pairs]
    model = YOLO(str(weights_path))
    rows = []
    log(f"COD eval: {len(images)} val images | weights={weights_path}")
    for result, p in tqdm(zip(model.predict(
        source=images,
        imgsz=imgsz,
        conf=conf,
        retina_masks=True,
        stream=True,
        verbose=False,
        device=0 if torch is not None and torch.cuda.is_available() else "cpu",
    ), val_pairs), total=len(images), desc=name):
        if max_hours is not None and elapsed_h() >= max_hours:
            log(f"COD eval fallback stop: reached {elapsed_h():.2f}h after {len(rows)} images.")
            break
        pred = prediction_probability(result)
        gt = read_gt_mask(p["mask"], pred.shape)
        rows.append({
            "image": p["image"],
            "mask": p["mask"],
            **cod_metrics_single(pred, gt),
        })
    df = pd.DataFrame(rows)
    summary = df.select_dtypes(include=[np.number]).mean().to_dict() if len(df) else {}
    out_csv = ARTIFACT_DIR / f"{name}_cod_metrics_per_image.csv"
    out_json = ARTIFACT_DIR / f"{name}_cod_metrics_summary.json"
    df.to_csv(out_csv, index=False)
    out_json.write_text(json.dumps({
        "summary": summary,
        "evaluated_images": int(len(df)),
        "requested_images": int(len(images)),
        "partial_due_to_time_budget": bool(len(df) < len(images)),
        "elapsed_hours": elapsed_h(),
    }, indent=2), encoding="utf-8")
    log(f"COD metrics summary: {summary}")
    return summary, df
'''


VISUALIZATION = r'''
def to_uint8_image(path):
    img = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(path)
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def resize_long_edge(img, long_edge=420, interpolation=cv2.INTER_AREA):
    h, w = img.shape[:2]
    scale = long_edge / max(h, w)
    if scale >= 1:
        return img.copy()
    return cv2.resize(img, (int(w * scale), int(h * scale)), interpolation=interpolation)


def pad_to(img, h, w, value=255):
    if img.ndim == 2:
        canvas = np.full((h, w), value, dtype=img.dtype)
        canvas[: img.shape[0], : img.shape[1]] = img
        return canvas
    canvas = np.full((h, w, img.shape[2]), value, dtype=img.dtype)
    canvas[: img.shape[0], : img.shape[1]] = img
    return canvas


def overlay_mask(image_rgb, mask, color=(0, 255, 80), alpha=0.45):
    mask = mask.astype(bool)
    out = image_rgb.copy().astype(np.float32)
    color_arr = np.array(color, dtype=np.float32)
    out[mask] = out[mask] * (1 - alpha) + color_arr * alpha
    return np.clip(out, 0, 255).astype(np.uint8)


def error_map_rgb(gt, pred_bin):
    gt = gt.astype(bool)
    pred_bin = pred_bin.astype(bool)
    out = np.full((*gt.shape, 3), 245, dtype=np.uint8)
    out[np.logical_and(gt, pred_bin)] = (55, 180, 80)      # TP green
    out[np.logical_and(~gt, pred_bin)] = (235, 75, 75)     # FP red
    out[np.logical_and(gt, ~pred_bin)] = (60, 120, 245)    # FN blue
    return out


def add_title(img, title):
    if img.ndim == 2:
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)
    title_h = 42
    canvas = np.full((img.shape[0] + title_h, img.shape[1], 3), 255, dtype=np.uint8)
    canvas[title_h:, :, :] = img
    cv2.putText(
        canvas,
        title,
        (10, 28),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (20, 20, 20),
        2,
        cv2.LINE_AA,
    )
    return canvas


def make_visual_panel(image_path, gt_mask_path, pred_prob, metrics, out_path, mask_out_path):
    image = to_uint8_image(image_path)
    gt = read_gt_mask(gt_mask_path, image.shape[:2])
    pred_prob = cv2.resize(pred_prob.astype(np.float32), (image.shape[1], image.shape[0]), interpolation=cv2.INTER_LINEAR)
    pred_bin = pred_prob >= 0.5

    gt_overlay = overlay_mask(image, gt > 0.5, color=(0, 255, 80), alpha=0.48)
    pred_overlay = overlay_mask(image, pred_bin, color=(255, 190, 40), alpha=0.50)
    err = error_map_rgb(gt > 0.5, pred_bin)
    prob_rgb = cv2.applyColorMap((np.clip(pred_prob, 0, 1) * 255).astype(np.uint8), cv2.COLORMAP_TURBO)
    prob_rgb = cv2.cvtColor(prob_rgb, cv2.COLOR_BGR2RGB)
    gt_rgb = np.dstack([gt * 255, gt * 255, gt * 255]).astype(np.uint8)

    panels = [
        add_title(resize_long_edge(image), "Image"),
        add_title(resize_long_edge(gt_overlay), "Ground truth overlay"),
        add_title(resize_long_edge(pred_overlay), "Prediction overlay"),
        add_title(resize_long_edge(err), "Error: TP green, FP red, FN blue"),
        add_title(resize_long_edge(gt_rgb), "GT mask"),
        add_title(resize_long_edge(prob_rgb), f"Pred prob | IoU {metrics['IoU@0.5']:.3f} Dice {metrics['Dice@0.5']:.3f}"),
    ]
    max_h = max(p.shape[0] for p in panels)
    max_w = max(p.shape[1] for p in panels)
    panels = [pad_to(p, max_h, max_w) for p in panels]
    top = np.concatenate(panels[:3], axis=1)
    bottom = np.concatenate(panels[3:], axis=1)
    composite = np.concatenate([top, bottom], axis=0)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), cv2.cvtColor(composite, cv2.COLOR_RGB2BGR))
    cv2.imwrite(str(mask_out_path), (np.clip(pred_prob, 0, 1) * 255).astype(np.uint8))


def select_visual_samples(per_image_df, max_samples=24):
    df = per_image_df.copy()
    if len(df) <= max_samples:
        return df
    df = df.sort_values("IoU@0.5").reset_index(drop=True)
    n_each = max(1, max_samples // 3)
    worst = df.head(n_each)
    best = df.tail(n_each)
    middle_start = max(0, len(df) // 2 - n_each // 2)
    middle = df.iloc[middle_start: middle_start + n_each]
    selected = pd.concat([worst, middle, best], ignore_index=True)
    selected = selected.drop_duplicates(subset=["image"]).head(max_samples)
    return selected


def generate_visual_report(weights_path, pairs, per_image_df, summary, imgsz=896, max_samples=24, name="stage3_demo", max_hours=11.60):
    report_dir = ARTIFACT_DIR / name
    panels_dir = report_dir / "panels"
    masks_dir = report_dir / "prediction_masks"
    report_dir.mkdir(parents=True, exist_ok=True)
    panels_dir.mkdir(parents=True, exist_ok=True)
    masks_dir.mkdir(parents=True, exist_ok=True)

    if per_image_df is None or len(per_image_df) == 0 or elapsed_h() >= max_hours:
        manifest = pd.DataFrame()
        manifest_csv = report_dir / "demo_manifest.csv"
        manifest.to_csv(manifest_csv, index=False)
        html_path = report_dir / "visual_report.html"
        html_path.write_text(
            "<!doctype html><html><body><h1>Visual report skipped</h1>"
            f"<p>Skipped to protect the 12h notebook timeout. elapsed_hours={elapsed_h():.2f}</p>"
            "</body></html>",
            encoding="utf-8",
        )
        log(f"Visual report skipped or empty: {html_path}")
        return html_path, manifest_csv, report_dir

    selected = select_visual_samples(per_image_df, max_samples=max_samples)
    image_to_pair = {p["image"]: p for p in pairs}
    model = YOLO(str(weights_path))
    images = selected["image"].tolist()
    manifest_rows = []

    log(f"Visual report: rendering {len(images)} samples -> {report_dir}")
    for idx, (result, row) in enumerate(tqdm(zip(model.predict(
        source=images,
        imgsz=imgsz,
        conf=0.001,
        retina_masks=True,
        stream=True,
        verbose=False,
        device=0 if torch is not None and torch.cuda.is_available() else "cpu",
    ), selected.to_dict("records")), total=len(images), desc=name)):
        if max_hours is not None and elapsed_h() >= max_hours:
            log(f"Visual report fallback stop: reached {elapsed_h():.2f}h after {len(manifest_rows)} samples.")
            break
        pred = prediction_probability(result)
        pair = image_to_pair[row["image"]]
        panel_path = panels_dir / f"sample_{idx:03d}_iou_{row['IoU@0.5']:.3f}.png"
        mask_path = masks_dir / f"sample_{idx:03d}_pred_mask.png"
        make_visual_panel(row["image"], pair["mask"], pred, row, panel_path, mask_path)
        manifest_rows.append({
            "sample": idx,
            "image": row["image"],
            "ground_truth_mask": pair["mask"],
            "panel_png": str(panel_path),
            "pred_mask_png": str(mask_path),
            "IoU@0.5": row["IoU@0.5"],
            "Dice@0.5": row["Dice@0.5"],
            "MAE": row["MAE"],
            "Smeasure": row["Smeasure"],
            "Emeasure": row["Emeasure"],
        })

    manifest = pd.DataFrame(manifest_rows)
    manifest_csv = report_dir / "demo_manifest.csv"
    manifest.to_csv(manifest_csv, index=False)

    metric_rows = "\n".join(
        f"<tr><td>{k}</td><td>{v:.5f}</td></tr>"
        for k, v in summary.items()
        if isinstance(v, (int, float, np.floating))
    )
    cards = "\n".join(
        f"""
        <article>
          <h3>Sample {int(r['sample'])} | IoU {r['IoU@0.5']:.3f} | Dice {r['Dice@0.5']:.3f}</h3>
          <img src="panels/{Path(r['panel_png']).name}" alt="visual comparison sample {int(r['sample'])}">
        </article>
        """
        for _, r in manifest.iterrows()
    )
    html = f"""<!doctype html>
<html>
<head>
  <meta charset="utf-8">
  <title>COD10K YOLO26 Stage 3 Visual Report</title>
  <style>
    body {{ font-family: Arial, sans-serif; margin: 28px; color: #17202a; background: #f7f8fa; }}
    h1, h2, h3 {{ margin: 0 0 12px; }}
    table {{ border-collapse: collapse; margin: 16px 0 28px; background: white; }}
    td {{ border: 1px solid #d6dbe1; padding: 8px 12px; }}
    article {{ background: white; border: 1px solid #d6dbe1; padding: 14px; margin: 18px 0; }}
    img {{ width: 100%; max-width: 1320px; display: block; }}
    .note {{ color: #4b5563; margin-bottom: 20px; }}
  </style>
</head>
<body>
  <h1>COD10K YOLO26 Stage 3 Visual Report</h1>
  <p class="note">Panels show original image, ground-truth overlay, prediction overlay, error map, GT mask, and predicted probability mask.</p>
  <h2>Summary COD metrics</h2>
  <table>{metric_rows}</table>
  <h2>Visual samples</h2>
  {cards}
</body>
</html>
"""
    html_path = report_dir / "visual_report.html"
    html_path.write_text(html, encoding="utf-8")
    log(f"Visual report HTML: {html_path}")
    log(f"Demo manifest CSV: {manifest_csv}")
    return html_path, manifest_csv, report_dir


def demo_predict_one(weights_path, image_path, out_dir=None, imgsz=896):
    out_dir = Path(out_dir or (ARTIFACT_DIR / "single_image_demo"))
    out_dir.mkdir(parents=True, exist_ok=True)
    model = YOLO(str(weights_path))
    result = next(model.predict(
        source=[str(image_path)],
        imgsz=imgsz,
        conf=0.001,
        retina_masks=True,
        stream=True,
        verbose=False,
        device=0 if torch is not None and torch.cuda.is_available() else "cpu",
    ))
    pred = prediction_probability(result)
    image = to_uint8_image(image_path)
    pred = cv2.resize(pred, (image.shape[1], image.shape[0]), interpolation=cv2.INTER_LINEAR)
    pred_overlay = overlay_mask(image, pred >= 0.5, color=(255, 190, 40), alpha=0.50)
    cv2.imwrite(str(out_dir / "prediction_overlay.png"), cv2.cvtColor(pred_overlay, cv2.COLOR_RGB2BGR))
    cv2.imwrite(str(out_dir / "prediction_mask.png"), (np.clip(pred, 0, 1) * 255).astype(np.uint8))
    return out_dir
'''


SOTA_POSITIONING = r'''
SOTA_REFERENCES = [
    {
        "model": "CamoDiffusion",
        "year": 2023,
        "type": "COD-specialized diffusion segmentation",
        "COD10K_MAE_ref": 0.019,
        "COD10K_Smeasure_ref": np.nan,
        "note": "Reported strong COD10K MAE; diffusion inference/training is heavier than the 12h T4 staged YOLO setting.",
        "source": "https://arxiv.org/abs/2305.17932",
    },
    {
        "model": "C3Net",
        "year": 2025,
        "type": "COD-specialized context/edge architecture",
        "COD10K_MAE_ref": np.nan,
        "COD10K_Smeasure_ref": 0.898,
        "note": "Reported S-measure on COD10K; useful high-end specialized COD reference.",
        "source": "https://arxiv.org/abs/2511.12627",
    },
    {
        "model": "CamoNAS",
        "year": 2026,
        "type": "frequency-aware NAS for COD",
        "COD10K_MAE_ref": np.nan,
        "COD10K_Smeasure_ref": np.nan,
        "note": "Very recent SOTA-style COD method across CAMO/COD10K/NC4K/CHAMELEON; not reproduced here due to NAS/training cost.",
        "source": "https://arxiv.org/abs/2607.01870",
    },
    {
        "model": "SINet-v2 / PFNet / ZoomNet",
        "year": 2021,
        "type": "classic COD-specialized baselines",
        "COD10K_MAE_ref": np.nan,
        "COD10K_Smeasure_ref": np.nan,
        "note": "Included as recognized COD baselines and robustness references in COD10K-C.",
        "source": "https://arxiv.org/abs/2606.02603",
    },
]


def build_sota_positioning_report(summary, per_image_df=None, robustness_df=None):
    refs = pd.DataFrame(SOTA_REFERENCES)
    ours = {
        "model": "YOLO26-seg staged pipeline (ours)",
        "year": 2026,
        "type": "practical real-time instance segmentation",
        "COD10K_MAE_ref": summary.get("MAE", np.nan),
        "COD10K_Smeasure_ref": summary.get("Smeasure", np.nan),
        "COD10K_Emeasure_ref": summary.get("Emeasure", np.nan),
        "COD10K_Dice_ref": summary.get("Dice@0.5", np.nan),
        "COD10K_IoU_ref": summary.get("IoU@0.5", np.nan),
        "note": "Measured by this notebook on the prepared COD10K-v3 validation split.",
        "source": "this_notebook",
    }
    comparison = pd.concat([refs, pd.DataFrame([ours])], ignore_index=True)
    comparison["ours_gap_to_CamoDiffusion_MAE"] = np.nan
    comparison["ours_gap_to_C3Net_Smeasure"] = np.nan
    if "MAE" in summary:
        comparison.loc[comparison["model"].eq("YOLO26-seg staged pipeline (ours)"), "ours_gap_to_CamoDiffusion_MAE"] = summary["MAE"] - 0.019
    if "Smeasure" in summary:
        comparison.loc[comparison["model"].eq("YOLO26-seg staged pipeline (ours)"), "ours_gap_to_C3Net_Smeasure"] = summary["Smeasure"] - 0.898

    csv_path = ARTIFACT_DIR / "sota_comparison.csv"
    comparison.to_csv(csv_path, index=False)

    lines = []
    lines.append("# SOTA Positioning Report")
    lines.append("")
    lines.append("This project uses SOTA as positioning and comparison, not as a full paper reproduction. The main constraint is Kaggle T4 with three independent 12-hour notebooks, so the deliverable is a practical YOLO26 segmentation pipeline with deployable `best.pt`, COD metrics, visual reports, and bounded robustness checks.")
    lines.append("")
    lines.append("## Our Final COD Metrics")
    lines.append("")
    for k, v in summary.items():
        if isinstance(v, (int, float, np.floating)):
            lines.append(f"- {k}: {v:.5f}")
    lines.append("")
    lines.append("## Reference SOTA / Strong COD Baselines")
    lines.append("")
    lines.append("| Model | Role | Reference Metric | Why It Matters | Source |")
    lines.append("|---|---|---:|---|---|")
    for _, r in refs.iterrows():
        metric = []
        if not pd.isna(r.get("COD10K_MAE_ref", np.nan)):
            metric.append(f"MAE {r['COD10K_MAE_ref']:.3f}")
        if not pd.isna(r.get("COD10K_Smeasure_ref", np.nan)):
            metric.append(f"S {r['COD10K_Smeasure_ref']:.3f}")
        metric_text = ", ".join(metric) if metric else "reported/qualitative reference"
        lines.append(f"| {r['model']} | {r['type']} | {metric_text} | {r['note']} | {r['source']} |")
    lines.append("")
    lines.append("## Gap Interpretation")
    lines.append("")
    if "MAE" in summary:
        lines.append(f"- MAE gap to CamoDiffusion COD10K reference: {summary['MAE'] - 0.019:+.5f}. Lower MAE is better.")
    if "Smeasure" in summary:
        lines.append(f"- S-measure gap to C3Net COD10K reference: {summary['Smeasure'] - 0.898:+.5f}. Higher S-measure is better.")
    lines.append("- These gaps are for positioning only. A strict paper-level comparison requires identical dataset split, resizing, thresholding, evaluation scripts, and ideally official predictions.")
    lines.append("")
    if robustness_df is not None and len(robustness_df):
        lines.append("## Robustness Smoke Test")
        lines.append("")
        lines.append("A small COD10K-C-inspired smoke test is included to show practical behavior under corruptions without running the full 81k-condition benchmark.")
        lines.append("")
        cols = list(robustness_df.columns)
        lines.append("| " + " | ".join(cols) + " |")
        lines.append("| " + " | ".join(["---"] * len(cols)) + " |")
        for _, rr in robustness_df.iterrows():
            vals = []
            for c in cols:
                v = rr[c]
                vals.append(f"{v:.5f}" if isinstance(v, (int, float, np.floating)) else str(v))
            lines.append("| " + " | ".join(vals) + " |")
        lines.append("")
    lines.append("## Final Claim")
    lines.append("")
    lines.append("The correct claim for this project is not paper-level SOTA. The claim is a SOTA-aware, resource-bounded YOLO26 pipeline for camouflaged animal segmentation, with staged training, hard example mining, COD metrics, visual explainability, and deployable artifacts.")

    md_path = ARTIFACT_DIR / "sota_positioning_report.md"
    md_path.write_text("\n".join(lines), encoding="utf-8")
    log(f"SOTA comparison CSV: {csv_path}")
    log(f"SOTA positioning report: {md_path}")
    return md_path, csv_path


def corrupt_image_rgb(image_rgb, mode):
    if mode == "clean":
        return image_rgb.copy()
    if mode == "gaussian_blur":
        return cv2.GaussianBlur(image_rgb, (7, 7), 0)
    if mode == "motion_blur":
        kernel = np.zeros((9, 9), dtype=np.float32)
        kernel[4, :] = 1.0 / 9
        return cv2.filter2D(image_rgb, -1, kernel)
    if mode == "noise":
        noise = np.random.normal(0, 12, image_rgb.shape)
        return np.clip(image_rgb.astype(np.float32) + noise, 0, 255).astype(np.uint8)
    if mode == "jpeg":
        bgr = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2BGR)
        _, buf = cv2.imencode(".jpg", bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 55])
        return cv2.cvtColor(cv2.imdecode(buf, cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
    if mode == "dark":
        return np.clip(image_rgb.astype(np.float32) * 0.70, 0, 255).astype(np.uint8)
    return image_rgb.copy()


def evaluate_robustness_smoke(weights_path, pairs, imgsz=768, max_images=120, max_hours=11.75):
    if elapsed_h() >= max_hours:
        log("Skipping robustness smoke test: near 12h budget.")
        skipped = ARTIFACT_DIR / "robustness_smoke_skipped.json"
        skipped.write_text(json.dumps({"reason": "near_time_budget", "elapsed_hours": elapsed_h()}, indent=2), encoding="utf-8")
        empty_csv = ARTIFACT_DIR / "robustness_smoke_summary.csv"
        pd.DataFrame().to_csv(empty_csv, index=False)
        return pd.DataFrame()

    val_pairs = [p for p in pairs if p["split"] == "val"]
    if len(val_pairs) > max_images:
        val_pairs = random.Random(SEED).sample(val_pairs, max_images)

    modes = ["clean", "gaussian_blur", "motion_blur", "noise", "jpeg", "dark"]
    model = YOLO(str(weights_path))
    rows = []
    smoke_root = ARTIFACT_DIR / "robustness_smoke_inputs"
    smoke_root.mkdir(parents=True, exist_ok=True)
    log(f"Robustness smoke test: {len(val_pairs)} images x {len(modes)} modes")

    for mode in modes:
        if elapsed_h() >= max_hours:
            log(f"Stopping robustness smoke test early at mode={mode}: near 12h budget.")
            break
        mode_dir = smoke_root / mode
        mode_dir.mkdir(parents=True, exist_ok=True)
        image_paths = []
        mode_pairs = []
        for i, p in enumerate(val_pairs):
            img = to_uint8_image(p["image"])
            corrupted = corrupt_image_rgb(img, mode)
            out_img = mode_dir / f"{mode}_{i:04d}.jpg"
            cv2.imwrite(str(out_img), cv2.cvtColor(corrupted, cv2.COLOR_RGB2BGR))
            image_paths.append(str(out_img))
            mode_pairs.append(p)
        metrics_rows = []
        for result, p in tqdm(zip(model.predict(
            source=image_paths,
            imgsz=imgsz,
            conf=0.001,
            retina_masks=True,
            stream=True,
            verbose=False,
            device=0 if torch is not None and torch.cuda.is_available() else "cpu",
        ), mode_pairs), total=len(image_paths), desc=f"robustness {mode}"):
            if max_hours is not None and elapsed_h() >= max_hours:
                log(f"Robustness fallback stop inside mode={mode}: reached {elapsed_h():.2f}h after {len(metrics_rows)} images.")
                break
            pred = prediction_probability(result)
            gt = read_gt_mask(p["mask"], pred.shape)
            metrics_rows.append(cod_metrics_single(pred, gt))
        mode_summary = pd.DataFrame(metrics_rows).select_dtypes(include=[np.number]).mean().to_dict()
        mode_summary["mode"] = mode
        rows.append(mode_summary)
        log(f"Robustness {mode}: {mode_summary}")

    df = pd.DataFrame(rows)
    out_csv = ARTIFACT_DIR / "robustness_smoke_summary.csv"
    df.to_csv(out_csv, index=False)
    log(f"Robustness smoke CSV: {out_csv}")
    return df
'''


STAGE3_REFINEMENT_ABLATION = r'''
def standard_cod_summary(rows):
    """Prefer py_sod_metrics for report-facing COD numbers; fallback to local metrics if unavailable."""
    try:
        from py_sod_metrics import Smeasure, Emeasure, WeightedFmeasure, MAE as MAEm
        sm, em, wfm, mae = Smeasure(), Emeasure(), WeightedFmeasure(), MAEm()
        for pred, gt in rows:
            pred_u8 = (np.clip(pred, 0, 1) * 255).astype(np.uint8)
            gt_u8 = ((gt > 0.5) * 255).astype(np.uint8)
            sm.step(pred_u8, gt_u8)
            em.step(pred_u8, gt_u8)
            wfm.step(pred_u8, gt_u8)
            mae.step(pred_u8, gt_u8)
        em_result = em.get_results().get("em", {})
        return {
            "Salpha": float(sm.get_results().get("sm", np.nan)),
            "Ephi": float(em_result.get("adp", em_result.get("curve", [np.nan])[-1] if isinstance(em_result.get("curve"), list) else np.nan)),
            "Fbw": float(wfm.get_results().get("wfm", np.nan)),
            "MAE": float(mae.get_results().get("mae", np.nan)),
            "metric_backend": "py_sod_metrics",
        }
    except Exception as e:
        local = pd.DataFrame([cod_metrics_single(pred, gt) for pred, gt in rows])
        summary = local.select_dtypes(include=[np.number]).mean().to_dict() if len(local) else {}
        return {
            "Salpha": float(summary.get("Smeasure", np.nan)),
            "Ephi": float(summary.get("Emeasure", np.nan)),
            "Fbw": float(summary.get("maxF", np.nan)),
            "MAE": float(summary.get("MAE", np.nan)),
            "metric_backend": f"local_fallback: {type(e).__name__}",
        }


def result_probability_and_boxes(result):
    prob = prediction_probability(result)
    boxes = []
    confs = []
    if result.boxes is not None and len(result.boxes) > 0:
        boxes = result.boxes.xyxy.detach().cpu().numpy().astype(np.float32).tolist()
        confs = result.boxes.conf.detach().cpu().numpy().astype(float).tolist()
    return prob, boxes, confs


def yolo_raw_predict(model, image_path, imgsz=768, conf=0.001):
    result = model.predict(
        source=str(image_path),
        imgsz=imgsz,
        conf=conf,
        retina_masks=True,
        verbose=False,
        device=0 if torch is not None and torch.cuda.is_available() else "cpu",
    )[0]
    return result_probability_and_boxes(result)


def tile_windows(width, height, tile=640, overlap=0.25):
    step = max(64, int(tile * (1 - overlap)))
    xs = list(range(0, max(1, width - tile + 1), step))
    ys = list(range(0, max(1, height - tile + 1), step))
    if not xs or xs[-1] != max(0, width - tile):
        xs.append(max(0, width - tile))
    if not ys or ys[-1] != max(0, height - tile):
        ys.append(max(0, height - tile))
    for y in ys:
        for x in xs:
            yield x, y, min(width, x + tile), min(height, y + tile)


def sahi_style_yolo_predict(model, image_path, tile=640, overlap=0.25, imgsz=640, conf=0.001, max_tiles=36):
    bgr = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
    if bgr is None:
        raise FileNotFoundError(image_path)
    h, w = bgr.shape[:2]
    prob_full = np.zeros((h, w), dtype=np.float32)
    boxes_full = []
    confs_full = []
    for ti, (x1, y1, x2, y2) in enumerate(tile_windows(w, h, tile=tile, overlap=overlap)):
        if ti >= max_tiles:
            break
        crop = bgr[y1:y2, x1:x2]
        result = model.predict(
            source=crop,
            imgsz=imgsz,
            conf=conf,
            retina_masks=True,
            verbose=False,
            device=0 if torch is not None and torch.cuda.is_available() else "cpu",
        )[0]
        prob, boxes, confs = result_probability_and_boxes(result)
        if prob.shape != crop.shape[:2]:
            prob = cv2.resize(prob, (crop.shape[1], crop.shape[0]), interpolation=cv2.INTER_LINEAR)
        prob_full[y1:y2, x1:x2] = np.maximum(prob_full[y1:y2, x1:x2], prob[: y2 - y1, : x2 - x1])
        for b, c in zip(boxes, confs):
            bx1, by1, bx2, by2 = b
            boxes_full.append([bx1 + x1, by1 + y1, bx2 + x1, by2 + y1])
            confs_full.append(c)
    return prob_full, boxes_full, confs_full


def boxes_from_probability(prob, min_area=24):
    mask = (prob >= 0.5).astype(np.uint8)
    cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    boxes = []
    for c in cnts:
        if cv2.contourArea(c) < min_area:
            continue
        x, y, w, h = cv2.boundingRect(c)
        boxes.append([x, y, x + w, y + h])
    return boxes


def find_sam2_assets():
    ckpts = []
    for root in [KAGGLE_INPUT, KAGGLE_WORKING]:
        if root.exists():
            ckpts += list(root.rglob("*sam2*.pt")) + list(root.rglob("*sam2*.pth"))
    ckpts = [p for p in ckpts if p.is_file()]
    if not ckpts:
        return None, None
    ckpt = sorted(ckpts, key=lambda p: len(str(p)))[0]
    name = ckpt.name.lower()
    if "tiny" in name or "_t" in name:
        cfg = "sam2_hiera_t.yaml"
    elif "small" in name or "_s" in name:
        cfg = "sam2_hiera_s.yaml"
    elif "large" in name or "_l" in name:
        cfg = "sam2_hiera_l.yaml"
    else:
        cfg = "sam2_hiera_b+.yaml"
    return ckpt, cfg


def init_sam2_predictor():
    try:
        from sam2.build_sam import build_sam2
        from sam2.sam2_image_predictor import SAM2ImagePredictor
    except Exception as e:
        log(f"SAM2 unavailable, skip SAM2 refinement: {type(e).__name__}: {e}")
        return None
    ckpt, cfg = find_sam2_assets()
    if ckpt is None:
        log("SAM2 checkpoint not found in /kaggle/input or /kaggle/working; skip SAM2 refinement.")
        return None
    try:
        device = "cuda" if torch is not None and torch.cuda.is_available() else "cpu"
        model = build_sam2(cfg, str(ckpt), device=device)
        predictor = SAM2ImagePredictor(model)
        log(f"SAM2 predictor ready: checkpoint={ckpt}, cfg={cfg}")
        return predictor
    except Exception as e:
        log(f"SAM2 init failed, skip SAM2 refinement: {type(e).__name__}: {e}")
        return None


def sam2_refine_probability(predictor, image_path, boxes, fallback_prob, max_boxes=8):
    if predictor is None or not boxes:
        return fallback_prob
    image = to_uint8_image(image_path)
    h, w = image.shape[:2]
    valid = []
    for b in boxes[:max_boxes]:
        x1, y1, x2, y2 = [float(v) for v in b]
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(w - 1, x2), min(h - 1, y2)
        if x2 - x1 >= 3 and y2 - y1 >= 3:
            valid.append([x1, y1, x2, y2])
    if not valid:
        return fallback_prob
    try:
        predictor.set_image(image)
        masks, scores, _ = predictor.predict(
            box=np.asarray(valid, dtype=np.float32),
            multimask_output=False,
        )
        masks = np.asarray(masks)
        scores = np.asarray(scores).reshape(-1)
        prob = np.zeros((h, w), dtype=np.float32)
        for m, s in zip(masks, scores):
            m = np.squeeze(m).astype(np.float32)
            if m.shape != (h, w):
                m = cv2.resize(m, (w, h), interpolation=cv2.INTER_LINEAR)
            prob = np.maximum(prob, m * float(s))
        return np.clip(prob, 0, 1)
    except Exception as e:
        log(f"SAM2 refine failed for one image, fallback to YOLO mask: {type(e).__name__}: {e}")
        return fallback_prob


def run_stage3_refinement_ablation(weights_path, pairs, max_images=80, max_hours=11.82):
    out_dir = ARTIFACT_DIR / "stage3_refinement_ablation"
    out_dir.mkdir(parents=True, exist_ok=True)
    if elapsed_h() >= max_hours:
        log("Skip refinement ablation: near timeout.")
        empty = pd.DataFrame()
        csv_path = out_dir / "refinement_ablation_summary.csv"
        empty.to_csv(csv_path, index=False)
        return empty, csv_path

    val_pairs = [p for p in pairs if p["split"] == "val"]
    val_pairs = [p for p in val_pairs if Path(p["mask"]).exists()]
    if len(val_pairs) > max_images:
        val_pairs = random.Random(SEED + 9).sample(val_pairs, max_images)

    model = YOLO(str(weights_path))
    sam2_predictor = init_sam2_predictor()
    variants = {
        "YOLO26": [],
        "SAHI_YOLO26": [],
    }
    if sam2_predictor is not None:
        variants["YOLO26_SAM2"] = []
        variants["SAHI_YOLO26_SAM2"] = []

    fps_rows = []
    panel_rows = []
    log(f"Stage 3 optional ablation: {len(val_pairs)} images, variants={list(variants)}")
    for idx, p in enumerate(tqdm(val_pairs, desc="SAHI/SAM2 ablation")):
        if elapsed_h() >= max_hours:
            log(f"Refinement ablation fallback stop at {idx} images, elapsed={elapsed_h():.2f}h.")
            break
        gt = read_gt_mask(p["mask"])

        t0 = time.time()
        raw_prob, raw_boxes, _ = yolo_raw_predict(model, p["image"], imgsz=768, conf=0.001)
        raw_prob = cv2.resize(raw_prob, (gt.shape[1], gt.shape[0]), interpolation=cv2.INTER_LINEAR)
        variants["YOLO26"].append((raw_prob, gt))
        fps_rows.append({"variant": "YOLO26", "seconds": time.time() - t0})

        if sam2_predictor is not None:
            t0 = time.time()
            boxes = raw_boxes or boxes_from_probability(raw_prob)
            sam_prob = sam2_refine_probability(sam2_predictor, p["image"], boxes, raw_prob)
            sam_prob = cv2.resize(sam_prob, (gt.shape[1], gt.shape[0]), interpolation=cv2.INTER_LINEAR)
            variants["YOLO26_SAM2"].append((sam_prob, gt))
            fps_rows.append({"variant": "YOLO26_SAM2", "seconds": time.time() - t0})

        if elapsed_h() >= max_hours:
            break

        t0 = time.time()
        sahi_prob, sahi_boxes, _ = sahi_style_yolo_predict(model, p["image"], tile=640, overlap=0.25, imgsz=640, conf=0.001, max_tiles=24)
        sahi_prob = cv2.resize(sahi_prob, (gt.shape[1], gt.shape[0]), interpolation=cv2.INTER_LINEAR)
        variants["SAHI_YOLO26"].append((sahi_prob, gt))
        fps_rows.append({"variant": "SAHI_YOLO26", "seconds": time.time() - t0})

        if sam2_predictor is not None:
            t0 = time.time()
            boxes = sahi_boxes or boxes_from_probability(sahi_prob)
            sahi_sam_prob = sam2_refine_probability(sam2_predictor, p["image"], boxes, sahi_prob)
            sahi_sam_prob = cv2.resize(sahi_sam_prob, (gt.shape[1], gt.shape[0]), interpolation=cv2.INTER_LINEAR)
            variants["SAHI_YOLO26_SAM2"].append((sahi_sam_prob, gt))
            fps_rows.append({"variant": "SAHI_YOLO26_SAM2", "seconds": time.time() - t0})

        if idx < 8:
            panel_path = out_dir / f"ablation_sample_{idx:03d}.png"
            mask_path = out_dir / f"ablation_sample_{idx:03d}_raw_mask.png"
            metrics = cod_metrics_single(raw_prob, gt)
            make_visual_panel(p["image"], p["mask"], raw_prob, metrics, panel_path, mask_path)
            panel_rows.append({"image": p["image"], "panel": str(panel_path), "mask": str(mask_path)})

    summary_rows = []
    fps_df = pd.DataFrame(fps_rows)
    for variant, rows in variants.items():
        if not rows:
            continue
        summary = standard_cod_summary(rows)
        seconds = fps_df.loc[fps_df["variant"].eq(variant), "seconds"] if len(fps_df) else pd.Series(dtype=float)
        summary.update({
            "variant": variant,
            "images": int(len(rows)),
            "avg_seconds_per_image": float(seconds.mean()) if len(seconds) else np.nan,
            "FPS": float(1.0 / seconds.mean()) if len(seconds) and seconds.mean() > 0 else np.nan,
        })
        summary_rows.append(summary)
        log(f"Refinement ablation {variant}: {summary}")

    summary_df = pd.DataFrame(summary_rows)
    csv_path = out_dir / "refinement_ablation_summary.csv"
    detail_path = out_dir / "refinement_ablation_speed_rows.csv"
    panels_path = out_dir / "refinement_ablation_panels.csv"
    summary_df.to_csv(csv_path, index=False)
    fps_df.to_csv(detail_path, index=False)
    pd.DataFrame(panel_rows).to_csv(panels_path, index=False)

    html_rows = "\n".join(
        "<tr>" + "".join(f"<td>{v:.5f}</td>" if isinstance(v, (int, float, np.floating)) else f"<td>{v}</td>" for v in row.values()) + "</tr>"
        for row in summary_df.to_dict("records")
    )
    headers = "".join(f"<th>{c}</th>" for c in summary_df.columns)
    html = f"""<!doctype html>
<html><head><meta charset="utf-8"><title>Stage 3 Refinement Ablation</title>
<style>body{{font-family:Arial,sans-serif;margin:28px}}table{{border-collapse:collapse}}td,th{{border:1px solid #ccc;padding:8px}}</style>
</head><body>
<h1>Stage 3 Optional SAHI/SAM2 Refinement Ablation</h1>
<p>YOLO26 is the deployable model. SAHI and SAM2 are optional post-processing for report ablation and boundary/recall analysis.</p>
<table><thead><tr>{headers}</tr></thead><tbody>{html_rows}</tbody></table>
</body></html>"""
    html_path = out_dir / "refinement_ablation_report.html"
    html_path.write_text(html, encoding="utf-8")
    log(f"Refinement ablation CSV: {csv_path}")
    log(f"Refinement ablation HTML: {html_path}")
    return summary_df, csv_path
'''


CHECKPOINT_UTILS = r'''
def find_previous_best(required=False):
    candidates = []
    for pattern in PREVIOUS_BEST_PATTERNS:
        candidates.extend(Path("/").glob(pattern.lstrip("/")))
    candidates = [p for p in candidates if p.exists() and p.is_file() and p.name.endswith(".pt")]
    # Prefer explicit stage artifact names over random train runs.
    candidates = sorted(candidates, key=lambda p: (("stage" not in p.name.lower()), len(str(p))))
    if candidates:
        src = candidates[0]
        dst = ARTIFACT_DIR / f"{STAGE_NAME}_init.pt"
        shutil.copy2(src, dst)
        log(f"Copied previous best: {src} -> {dst}")
        return dst
    if required:
        raise FileNotFoundError(
            "Không tìm thấy best.pt từ notebook trước. Trên Kaggle hãy Add Data output của stage trước, "
            "hoặc đặt file ở /kaggle/input/.../best.pt."
        )
    return None
'''


TRAIN_UTILS = CHECKPOINT_UTILS + r'''
class PlateauStopper:
    def __init__(self, max_hours=11.6, min_epochs=12, patience_epochs=12, min_delta=1e-4):
        self.max_hours = max_hours
        self.min_epochs = min_epochs
        self.patience_epochs = patience_epochs
        self.min_delta = min_delta
        self.best = -1
        self.bad_epochs = 0
        self.epoch_start = None
        self.epoch_times = []

    def on_train_epoch_start(self, trainer):
        self.epoch_start = time.time()

    def on_train_epoch_end(self, trainer):
        if self.epoch_start is not None:
            self.epoch_times.append(time.time() - self.epoch_start)
        epoch = int(getattr(trainer, "epoch", 0)) + 1
        avg_epoch_s = np.mean(self.epoch_times[-5:]) if self.epoch_times else 0
        remaining_h = max(0, self.max_hours - elapsed_h())
        eta_epochs = int((remaining_h * 3600) / avg_epoch_s) if avg_epoch_s > 0 else -1
        metrics = getattr(trainer, "metrics", {}) or {}
        fitness = None
        for key in ["metrics/mAP50-95(M)", "metrics/mAP50(M)", "fitness"]:
            if key in metrics:
                try:
                    fitness = float(metrics[key])
                    break
                except Exception:
                    pass
        if fitness is not None:
            if fitness > self.best + self.min_delta:
                self.best = fitness
                self.bad_epochs = 0
            else:
                self.bad_epochs += 1
        log(f"Epoch {epoch}: avg_epoch={avg_epoch_s/60:.1f}m | ETA_fit_epochs~{eta_epochs} | best_fitness={self.best:.5f} | bad_epochs={self.bad_epochs}")
        if elapsed_h() >= self.max_hours:
            log("Fallback stop: gần hết budget 12h, dừng train để còn thời gian export/eval.")
            trainer.stop = True
        if epoch >= self.min_epochs and self.bad_epochs >= self.patience_epochs:
            log("Fallback stop: metric plateau quá lâu, dừng sớm để tránh đốt GPU.")
            trainer.stop = True


def train_with_fallback(train_attempts, data_yaml, run_name):
    last_error = None
    for i, cfg in enumerate(train_attempts, start=1):
        clear_cuda()
        model_ref = cfg.pop("model_ref")
        log(f"Train attempt {i}/{len(train_attempts)} | model={model_ref} | imgsz={cfg.get('imgsz')} | batch={cfg.get('batch')} | epochs={cfg.get('epochs')}")
        try:
            model = YOLO(str(model_ref))
            stopper = PlateauStopper(
                max_hours=cfg.pop("max_hours", 11.6),
                min_epochs=cfg.pop("min_epochs", 12),
                patience_epochs=cfg.pop("plateau_patience", 12),
                min_delta=cfg.pop("plateau_min_delta", 1e-4),
            )
            model.add_callback("on_train_epoch_start", stopper.on_train_epoch_start)
            model.add_callback("on_train_epoch_end", stopper.on_train_epoch_end)
            result = model.train(
                data=str(data_yaml),
                project=str(PROJECT_DIR / "runs"),
                name=run_name,
                exist_ok=True,
                device=0 if torch is not None and torch.cuda.is_available() else "cpu",
                workers=2,
                cache=False,
                single_cls=True,
                amp=True,
                save=True,
                save_period=5,
                plots=True,
                verbose=True,
                **cfg,
            )
            save_dir = Path(result.save_dir)
            best = save_dir / "weights" / "best.pt"
            last = save_dir / "weights" / "last.pt"
            selected = best if best.exists() else last
            if not selected.exists():
                raise FileNotFoundError(f"Không thấy checkpoint trong {save_dir}")
            out_best = ARTIFACT_DIR / "best.pt"
            out_stage_best = ARTIFACT_DIR / f"{STAGE_NAME}_best.pt"
            shutil.copy2(selected, out_best)
            shutil.copy2(selected, out_stage_best)
            log(f"Exported best checkpoint: {out_best}")
            return out_best, save_dir
        except RuntimeError as e:
            last_error = e
            msg = str(e).lower()
            log(f"RuntimeError: {e}")
            if "out of memory" in msg or "cuda" in msg:
                log("Fallback: OOM/CUDA error, thử cấu hình nhỏ hơn.")
                clear_cuda()
                continue
            raise
        except Exception as e:
            last_error = e
            log(f"Train attempt failed: {type(e).__name__}: {e}")
            continue
    raise RuntimeError(f"Tất cả train attempts đều thất bại. Lỗi cuối: {last_error}")
'''


HARD_MINING = r'''
def _write_hard_mining_skip(reason, error=None):
    skip_path = ARTIFACT_DIR / "hard_mining_skipped.json"
    skip_path.write_text(json.dumps({
        "reason": reason,
        "error": str(error) if error is not None else None,
        "elapsed_hours": elapsed_h(),
    }, indent=2), encoding="utf-8")
    log(f"Hard mining skipped: {reason}. Details: {skip_path}")
    return []


def add_hard_examples(weights_path, pairs, imgsz=768, max_scan=900, max_extra_ratio=0.35, iou_threshold=0.55, max_hours=1.25, device_override=None):
    train_pairs = [p for p in pairs if p["split"] == "train"]
    if len(train_pairs) > max_scan:
        train_pairs = random.Random(SEED).sample(train_pairs, max_scan)
    hard = []
    images = [p["image"] for p in train_pairs]
    log(f"Hard mining scan: {len(images)} train images")
    if not images:
        return _write_hard_mining_skip("no_train_images")
    device = device_override
    if device is None:
        device = 0 if torch is not None and torch.cuda.is_available() else "cpu"
    try:
        model = YOLO(str(weights_path))
        generator = model.predict(
            source=images,
            imgsz=imgsz,
            conf=0.001,
            retina_masks=False,
            stream=True,
            batch=1,
            verbose=False,
            device=device,
        )
        for result, p in tqdm(zip(generator, train_pairs), total=len(images), desc="hard mining"):
            if max_hours is not None and elapsed_h() >= max_hours:
                log(f"Hard mining fallback stop: reached {elapsed_h():.2f}h, selected={len(hard)}.")
                break
            pred = prediction_probability(result)
            gt = read_gt_mask(p["mask"], pred.shape)
            metrics = cod_metrics_single(pred, gt)
            if metrics["IoU@0.5"] < iou_threshold or metrics["Dice@0.5"] < 0.65:
                hard.append({**p, **metrics})
    except Exception as e:
        log(f"Hard mining failed with {type(e).__name__}: {e}")
        clear_cuda()
        return _write_hard_mining_skip("predict_failed", e)
    max_extra = int(len([p for p in pairs if p["split"] == "train"]) * max_extra_ratio)
    hard = sorted(hard, key=lambda x: (x["IoU@0.5"], x["Dice@0.5"]))[:max_extra]
    log(f"Hard examples selected: {len(hard)}")

    rng = random.Random(SEED)
    for idx, p in enumerate(tqdm(hard, desc="duplicate hard samples")):
        src_img = Path(p["image"])
        src_lbl = Path(p["label"])
        stem = f"hard_{idx:05d}_{src_img.stem}"
        dst_img = DATASET_DIR / "images" / "train" / f"{stem}{src_img.suffix}"
        dst_lbl = DATASET_DIR / "labels" / "train" / f"{stem}.txt"

        # Half of hard samples are photometric corruptions. Geometry is unchanged, so labels stay valid.
        if rng.random() < 0.5:
            img = cv2.imread(str(src_img))
            if img is not None:
                mode = rng.choice(["blur", "noise", "jpeg", "dark", "bright"])
                if mode == "blur":
                    img = cv2.GaussianBlur(img, (5, 5), 0)
                elif mode == "noise":
                    noise = rng.normalvariate(0, 1)
                    img = np.clip(img.astype(np.float32) + np.random.normal(0, 8 + 6 * abs(noise), img.shape), 0, 255).astype(np.uint8)
                elif mode == "jpeg":
                    _, buf = cv2.imencode(".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), rng.randint(45, 75)])
                    img = cv2.imdecode(buf, cv2.IMREAD_COLOR)
                elif mode == "dark":
                    img = np.clip(img.astype(np.float32) * rng.uniform(0.65, 0.85), 0, 255).astype(np.uint8)
                elif mode == "bright":
                    img = np.clip(img.astype(np.float32) * rng.uniform(1.10, 1.30), 0, 255).astype(np.uint8)
                cv2.imwrite(str(dst_img), img)
            else:
                link_or_copy(src_img, dst_img)
        else:
            link_or_copy(src_img, dst_img)
        shutil.copy2(src_lbl, dst_lbl)

    hard_path = ARTIFACT_DIR / "hard_examples.json"
    hard_path.write_text(json.dumps(hard, indent=2), encoding="utf-8")
    return hard


def add_hard_examples_with_fallback(weights_path, pairs):
    attempts = [
        dict(imgsz=640, max_scan=450, max_extra_ratio=0.20, iou_threshold=0.58, max_hours=0.60, device_override=None),
        dict(imgsz=512, max_scan=220, max_extra_ratio=0.12, iou_threshold=0.55, max_hours=0.90, device_override=None),
    ]
    for i, kwargs in enumerate(attempts, start=1):
        log(f"Hard mining attempt {i}/{len(attempts)}: {kwargs}")
        hard = add_hard_examples(weights_path, pairs, **kwargs)
        if hard:
            return hard
        clear_cuda()
    return _write_hard_mining_skip("all_attempts_failed_or_no_hard_examples")
'''


STAGE1_TRAIN = r'''
PREVIOUS_BEST_PATTERNS = []

train_attempts = [
    dict(
        model_ref="yolo26m-seg.pt",
        epochs=90,
        imgsz=640,
        batch=8,
        patience=20,
        optimizer="auto",
        cos_lr=True,
        lr0=0.006,
        lrf=0.01,
        warmup_epochs=3,
        close_mosaic=12,
        mosaic=0.45,
        mixup=0.05,
        copy_paste=0.10,
        hsv_h=0.015,
        hsv_s=0.45,
        hsv_v=0.28,
        degrees=5,
        translate=0.08,
        scale=0.35,
        shear=1.0,
        fliplr=0.5,
        max_hours=10.8,
        min_epochs=15,
        plateau_patience=14,
    ),
    dict(
        model_ref="yolo26s-seg.pt",
        epochs=90,
        imgsz=640,
        batch=8,
        patience=20,
        optimizer="auto",
        cos_lr=True,
        lr0=0.007,
        close_mosaic=12,
        mosaic=0.45,
        mixup=0.05,
        copy_paste=0.08,
        max_hours=10.8,
        min_epochs=15,
        plateau_patience=14,
    ),
    dict(
        model_ref="yolo26n-seg.pt",
        epochs=80,
        imgsz=512,
        batch=16,
        patience=18,
        optimizer="auto",
        cos_lr=True,
        lr0=0.008,
        close_mosaic=10,
        mosaic=0.35,
        mixup=0.02,
        copy_paste=0.05,
        max_hours=10.8,
        min_epochs=12,
        plateau_patience=12,
    ),
]

best_path, save_dir = train_with_fallback(train_attempts, DATA_YAML, "stage1_baseline")
'''


STAGE2_TRAIN = r'''
PREVIOUS_BEST_PATTERNS = [
    "/kaggle/input/**/stage1_best.pt",
    "/kaggle/input/**/best.pt",
    "/kaggle/working/**/stage1_best.pt",
    "/kaggle/working/**/best.pt",
]

prev_best = find_previous_best(required=True)
log("Stage 2 mode: low-LR continued fine-tuning with limited empty-label background samples. Hard mining is intentionally skipped.")

train_attempts = [
    dict(
        model_ref=prev_best,
        epochs=90,
        imgsz=768,
        batch=4,
        patience=45,
        optimizer="AdamW",
        cos_lr=True,
        lr0=0.0020,
        lrf=0.030,
        weight_decay=0.0005,
        warmup_epochs=2,
        close_mosaic=0,
        mosaic=0.03,
        mixup=0.0,
        copy_paste=0.0,
        hsv_h=0.008,
        hsv_s=0.25,
        hsv_v=0.18,
        degrees=2,
        translate=0.04,
        scale=0.18,
        shear=0.0,
        fliplr=0.5,
        max_hours=10.6,
        min_epochs=50,
        plateau_patience=28,
        plateau_min_delta=5e-5,
    ),
    dict(
        model_ref=prev_best,
        epochs=85,
        imgsz=704,
        batch=4,
        patience=42,
        optimizer="AdamW",
        cos_lr=True,
        lr0=0.0022,
        lrf=0.030,
        weight_decay=0.0005,
        warmup_epochs=2,
        close_mosaic=0,
        mosaic=0.02,
        mixup=0.0,
        copy_paste=0.0,
        hsv_h=0.008,
        hsv_s=0.25,
        hsv_v=0.18,
        degrees=2,
        translate=0.04,
        scale=0.16,
        shear=0.0,
        fliplr=0.5,
        max_hours=10.6,
        min_epochs=50,
        plateau_patience=28,
        plateau_min_delta=5e-5,
    ),
    dict(
        model_ref=prev_best,
        epochs=75,
        imgsz=640,
        batch=4,
        patience=38,
        optimizer="AdamW",
        cos_lr=True,
        lr0=0.0022,
        lrf=0.030,
        weight_decay=0.0005,
        warmup_epochs=2,
        close_mosaic=0,
        mosaic=0.01,
        mixup=0.0,
        copy_paste=0.0,
        hsv_h=0.008,
        hsv_s=0.22,
        hsv_v=0.16,
        degrees=2,
        translate=0.04,
        scale=0.14,
        shear=0.0,
        fliplr=0.5,
        max_hours=10.6,
        min_epochs=45,
        plateau_patience=24,
        plateau_min_delta=5e-5,
    ),
]

best_path, save_dir = train_with_fallback(train_attempts, DATA_YAML, "stage2_context_refinement")
'''


STAGE3_LOAD_MODEL = r'''
PREVIOUS_BEST_PATTERNS = [
    "/kaggle/input/**/stage2_best.pt",
    "/kaggle/input/**/best.pt",
    "/kaggle/working/**/stage2_best.pt",
    "/kaggle/working/**/best.pt",
]

best_path = find_previous_best(required=True)
save_dir = None
out_best = ARTIFACT_DIR / "best.pt"
out_stage_best = ARTIFACT_DIR / "stage3_best.pt"
if Path(best_path) != out_best:
    shutil.copy2(best_path, out_best)
if Path(best_path) != out_stage_best:
    shutil.copy2(best_path, out_stage_best)
best_path = out_best
log(f"Stage 3 report-only mode. Loaded checkpoint: {best_path}")
'''


EVAL_STAGE1 = r'''
summary, per_image = evaluate_cod_metrics(best_path, PAIRS, imgsz=640, max_images=300, name="stage1_sample", max_hours=11.55, min_images=50)
log("Stage 1 hoàn tất. Upload notebook output này làm input cho Stage 2.")
'''


EVAL_STAGE2 = r'''
stage2_report = {
    "stage": STAGE_NAME,
    "mode": "low_lr_context_refinement",
    "best_pt": str(best_path),
    "save_dir": str(save_dir),
    "elapsed_hours": elapsed_h(),
    "note": "Stage 2 keeps limited empty-label background samples, uses low LR and low context-breaking augmentation. COD eval intentionally skipped; Stage 3 is the final reporting/evaluation stage.",
}
(ARTIFACT_DIR / "stage2_report.json").write_text(json.dumps(stage2_report, indent=2), encoding="utf-8")
log(f"Stage 2 hoàn tất, đã export checkpoint cho Stage 3: {stage2_report}")
'''


EVAL_STAGE3 = r'''
def empty_csv(path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame().to_csv(path, index=False)
    return path


def write_minimal_html(path, title, message):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        f"<!doctype html><html><body><h1>{title}</h1><p>{message}</p></body></html>",
        encoding="utf-8",
    )
    return path


def safe_cod_eval():
    attempts = [
        dict(imgsz=640, max_images=1200, name="stage3_report_eval_640", max_hours=10.20, min_images=100),
        dict(imgsz=512, max_images=500, name="stage3_report_eval_512", max_hours=10.60, min_images=50),
        dict(imgsz=384, max_images=200, name="stage3_report_eval_384", max_hours=10.90, min_images=25),
    ]
    for i, kwargs in enumerate(attempts, start=1):
        try:
            clear_cuda()
            log(f"Stage 3 COD eval attempt {i}/{len(attempts)}: {kwargs}")
            return evaluate_cod_metrics(best_path, PAIRS, **kwargs)
        except Exception as e:
            log(f"Stage 3 COD eval attempt failed: {type(e).__name__}: {e}")
            clear_cuda()
    skip_path = ARTIFACT_DIR / "stage3_cod_eval_skipped.json"
    skip_path.write_text(json.dumps({"reason": "all_eval_attempts_failed", "elapsed_hours": elapsed_h()}, indent=2), encoding="utf-8")
    return {}, pd.DataFrame()


def safe_visual_report(summary, per_image):
    try:
        return generate_visual_report(
            best_path,
            PAIRS,
            per_image,
            summary,
            imgsz=512,
            max_samples=18,
            name="stage3_demo_report",
            max_hours=11.20,
        )
    except Exception as e:
        log(f"Visual report failed, writing placeholder: {type(e).__name__}: {e}")
        clear_cuda()
        report_dir = ARTIFACT_DIR / "stage3_demo_report"
        return (
            write_minimal_html(report_dir / "visual_report.html", "Visual Report Skipped", str(e)),
            empty_csv(report_dir / "demo_manifest.csv"),
            report_dir,
        )


def safe_refinement_ablation():
    try:
        clear_cuda()
        return run_stage3_refinement_ablation(best_path, PAIRS, max_images=40, max_hours=11.70)
    except Exception as e:
        log(f"Refinement ablation failed, skipping: {type(e).__name__}: {e}")
        clear_cuda()
        csv_path = empty_csv(ARTIFACT_DIR / "stage3_refinement_ablation" / "refinement_ablation_summary.csv")
        return pd.DataFrame(), csv_path


def safe_robustness():
    try:
        clear_cuda()
        return evaluate_robustness_smoke(best_path, PAIRS, imgsz=384, max_images=30, max_hours=11.45)
    except Exception as e:
        log(f"Robustness smoke test failed, skipping: {type(e).__name__}: {e}")
        clear_cuda()
        empty_csv(ARTIFACT_DIR / "robustness_smoke_summary.csv")
        return pd.DataFrame()


summary, per_image = safe_cod_eval()
html_path, manifest_csv, visual_dir = safe_visual_report(summary, per_image)
refinement_df, refinement_csv = safe_refinement_ablation()
robustness_df = safe_robustness()
try:
    sota_md, sota_csv = build_sota_positioning_report(summary, per_image, robustness_df)
except Exception as e:
    log(f"SOTA positioning failed, writing placeholder: {type(e).__name__}: {e}")
    sota_md = ARTIFACT_DIR / "sota_positioning_report.md"
    sota_md.write_text(f"# SOTA Positioning Report\n\nSkipped due to: {e}\n", encoding="utf-8")
    sota_csv = empty_csv(ARTIFACT_DIR / "sota_comparison.csv")

final_report = {
    "stage": STAGE_NAME,
    "mode": "report_only",
    "best_pt": str(best_path),
    "elapsed_hours": elapsed_h(),
    "cod_metrics": summary,
    "cod_eval_images": int(len(per_image)),
    "cod_eval_is_adaptive_partial": bool(len(per_image) < len([p for p in PAIRS if p["split"] == "val"])),
    "visual_report_html": str(html_path),
    "demo_manifest_csv": str(manifest_csv),
    "visual_artifact_dir": str(visual_dir),
    "sota_positioning_report": str(sota_md),
    "sota_comparison_csv": str(sota_csv),
    "robustness_smoke_csv": str(ARTIFACT_DIR / "robustness_smoke_summary.csv"),
    "refinement_ablation_csv": str(refinement_csv),
    "refinement_ablation_images": int(refinement_df["images"].max()) if refinement_df is not None and len(refinement_df) and "images" in refinement_df else 0,
}
(ARTIFACT_DIR / "final_report.json").write_text(json.dumps(final_report, indent=2), encoding="utf-8")
log(f"Final report: {final_report}")
'''


def build_stage(stage_num, title, intro, artifact_subdir, extra_cells, include_train_utils=True):
    prefix = f'''
STAGE_NAME = "stage{stage_num}"
ARTIFACT_SUBDIR = "{artifact_subdir}"
'''
    cells = [
        md(title),
        md(intro),
        code(prefix + SETUP),
        md("## 1. Cài đặt và kiểm tra runtime\nNotebook ưu tiên Ultralytics YOLO26 pretrained segmentation. Nếu Kaggle image chưa có package mới, cell này sẽ cài/upgrade `ultralytics`."),
        code(INSTALL),
        md("## 2. Chuẩn bị COD10K-v3 thành YOLO segmentation\nCell này tự dò thư mục COD10K-v3 trong `/kaggle/input`, ghép image-mask, tạo polygon labels và `data.yaml`."),
        code(DATASET),
        md("## 3. COD metrics\nBáo cáo gồm MAE, IoU, Dice, maxF/meanF, S-measure, E-measure. Các metric này dùng mask xác suất từ YOLO-seg prediction."),
        code(METRICS),
        md("## 3.1 Visualization helpers\nTạo panel ảnh gốc, ground-truth, prediction, error map và HTML report cho demo báo cáo."),
        code(VISUALIZATION),
        md("## 3.2 SOTA positioning\nKhông reproduce các paper SOTA nặng trong notebook 12h/T4; thay vào đó tạo bảng reference, gap analysis và robustness smoke test để định vị kết quả."),
        code(SOTA_POSITIONING),
    ]
    if include_train_utils:
        cells.extend([
            md("## 4. Training utilities, ETA và fallback\nFallback gồm: dừng gần hết 12h, dừng khi plateau, giảm model/imgsz/batch khi OOM, và copy `best.pt` ra artifact chuẩn."),
            code(TRAIN_UTILS),
        ])
    else:
        cells.extend([
            md("## 4. Checkpoint utilities\nStage report-only chỉ cần tìm/copy checkpoint từ notebook trước; không chứa training loop."),
            code(CHECKPOINT_UTILS),
        ])
    cells.extend(extra_cells)
    return notebook(cells)


stage1 = build_stage(
    1,
    "# Stage 1 - YOLO26 baseline cho COD10K-v3\n",
    """Mục tiêu: tạo dữ liệu YOLO-seg từ COD10K-v3 và train baseline từ pretrained `yolo26*-seg.pt`.\n\nChiến lược: bắt đầu với `yolo26m-seg.pt` để tối đa hóa chất lượng trên T4, fallback sang `s/n` nếu OOM. Stage này dùng augmentation vừa phải và progressive stop trong giới hạn 12h. SOTA được dùng làm reference định vị, còn Stage 1 là baseline thực nghiệm của pipeline.""",
    "cod10k_yolo26_stage1",
    [md("## 5. Train Stage 1"), code(STAGE1_TRAIN), md("## 6. Đánh giá nhanh COD metrics và export"), code(EVAL_STAGE1)],
)

stage2 = build_stage(
    2,
    "# Stage 2 - Context refinement từ Stage 1\n",
    """Mục tiêu: copy `best.pt` từ Stage 1 và train tiếp theo hướng low-LR contextual refinement. Stage 2 giữ một phần ảnh background/NonCAM dưới dạng label rỗng để giảm false positive, đồng thời giảm mạnh mosaic/mixup/copy-paste vì COD phụ thuộc nhiều vào ngữ cảnh tự nhiên. Hard mining không chạy trong lần này để tránh OOM/CUDA fragmentation trên Kaggle T4.\n\nTrên Kaggle, hãy Add Data output của Stage 1 vào notebook này. Notebook sẽ tự tìm `/kaggle/input/**/stage1_best.pt` hoặc `/kaggle/input/**/best.pt`. Stage 2 chỉ export checkpoint cho Stage 3; COD eval được skip vì Stage 3 là báo cáo cuối.""",
    "cod10k_yolo26_stage2",
    [md("## 5. Train Stage 2\nHard mining intentionally skipped. This stage is low-LR contextual refinement with limited empty-label background samples."), code(STAGE2_TRAIN), md("## 6. Export report for Stage 3\nStage 2 COD eval is intentionally skipped to avoid post-train OOM; Stage 3 performs final evaluation."), code(EVAL_STAGE2)],
)

stage3 = build_stage(
    3,
    "# Stage 3 - Final report, demo và ablation\n",
    """Mục tiêu: copy `best.pt` từ Stage 2 và tạo báo cáo cuối, không train thêm. Stage này tập trung COD metrics, visualization, ground-truth comparison, SAHI/SAM2 ablation, robustness smoke test và SOTA positioning.\n\nTrên Kaggle, hãy Add Data output của Stage 2 vào notebook này. Notebook sẽ export `best.pt`, `stage3_best.pt`, `final_report.json`, CSV per-image metrics, PNG comparison panels, prediction masks, `visual_report.html`, `sota_positioning_report.md`, `sota_comparison.csv` và các artifact ablation.""",
    "cod10k_yolo26_stage3",
    [
        md("## 3.3 Optional SAHI + SAM2 refinement ablation\nYOLO26 vẫn là artifact chính. Cell này chỉ thêm ablation hậu xử lý ở Stage 3: YOLO26, SAHI-style tiling, YOLO26+SAM2 và SAHI+SAM2 nếu SAM2/checkpoint có sẵn. Có cutoff riêng để không làm timeout."),
        code(STAGE3_REFINEMENT_ABLATION),
        md("## 5. Load Stage 2 Checkpoint\nStage 3 report-only: không train thêm, chỉ copy checkpoint để đánh giá và demo."),
        code(STAGE3_LOAD_MODEL),
        md("## 6. COD metrics, visualization, refinement ablation và final report\nCác phần dễ OOM đều có fallback/placeholder để không làm hỏng báo cáo cuối."),
        code(EVAL_STAGE3),
    ],
    include_train_utils=False,
)


for name, nb in [
    ("01_stage1_yolo26_cod10k_baseline.ipynb", stage1),
    ("02_stage2_yolo26_cod10k_hard_mining.ipynb", stage2),
    ("03_stage3_yolo26_cod10k_final_report.ipynb", stage3),
]:
    path = OUT / name
    path.write_text(json.dumps(nb, ensure_ascii=False, indent=2), encoding="utf-8")
    print(path)
