from pathlib import Path
import os


APP_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = APP_DIR / "outputs"
HISTORY_DIR = OUTPUT_DIR / "history"
MODEL_CACHE_DIR = APP_DIR / "model_cache"

DEFAULT_MODEL_URL = "https://huggingface.co/datasets/vancevo/stage4_best_pt/resolve/main/stage4_1024_best.pt"

MODEL_URL = os.getenv("MODEL_URL", DEFAULT_MODEL_URL)
MODEL_PATH = Path(os.getenv("MODEL_PATH", MODEL_CACHE_DIR / "stage4_1024_best.pt"))

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
VIDEO_EXTENSIONS = {".mp4", ".mov", ".avi", ".mkv", ".webm"}

DEFAULT_IMGSZ = 1024
DEFAULT_CONF = 0.20
DEFAULT_IOU = 0.70

MAX_HISTORY_ITEMS = 30
