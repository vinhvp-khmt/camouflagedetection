from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
import json
import shutil
import uuid

from config import HISTORY_DIR, MAX_HISTORY_ITEMS


@dataclass
class HistoryItem:
    run_id: str
    created_at: str
    media_type: str
    input_name: str
    output_name: str
    item_dir: Path
    output_path: Path
    metadata_path: Path
    metadata: dict


def create_history_dir() -> Path:
    HISTORY_DIR.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_id = f"{stamp}_{uuid.uuid4().hex[:8]}"
    item_dir = HISTORY_DIR / run_id
    item_dir.mkdir(parents=True, exist_ok=True)
    return item_dir


def save_upload(uploaded_file, item_dir: Path) -> Path:
    suffix = Path(uploaded_file.name).suffix.lower()
    input_path = item_dir / f"input{suffix}"
    input_path.write_bytes(uploaded_file.getbuffer())
    return input_path


def save_metadata(item_dir: Path, metadata: dict) -> Path:
    path = item_dir / "metadata.json"
    path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    return path


def prune_history(max_items: int = MAX_HISTORY_ITEMS) -> None:
    HISTORY_DIR.mkdir(parents=True, exist_ok=True)
    dirs = sorted([p for p in HISTORY_DIR.iterdir() if p.is_dir()], reverse=True)
    for old_dir in dirs[max_items:]:
        shutil.rmtree(old_dir, ignore_errors=True)


def list_history() -> list[HistoryItem]:
    HISTORY_DIR.mkdir(parents=True, exist_ok=True)
    items: list[HistoryItem] = []
    for item_dir in sorted([p for p in HISTORY_DIR.iterdir() if p.is_dir()], reverse=True):
        metadata_path = item_dir / "metadata.json"
        if not metadata_path.exists():
            continue
        try:
            metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            continue

        output_path = item_dir / metadata.get("output_name", "")
        if not output_path.exists():
            continue

        items.append(
            HistoryItem(
                run_id=item_dir.name,
                created_at=metadata.get("created_at", item_dir.name),
                media_type=metadata.get("media_type", "unknown"),
                input_name=metadata.get("input_name", "input"),
                output_name=metadata.get("output_name", output_path.name),
                item_dir=item_dir,
                output_path=output_path,
                metadata_path=metadata_path,
                metadata=metadata,
            )
        )
    return items
