"""Structured JSON telemetry writer for the GitHub Pages interactive explainer."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


def write_json(path: str | Path, payload: Any) -> Path:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("w", encoding="utf-8") as f:
        json.dump(payload, f, separators=(",", ":"))
    return p


def read_json(path: str | Path, default: Any = None) -> Any:
    p = Path(path)
    if not p.exists():
        return default
    with p.open("r", encoding="utf-8") as f:
        return json.load(f)


def update_meta(output_dir: str | Path, updates: dict[str, Any]) -> Path:
    meta_path = Path(output_dir) / "meta.json"
    meta = read_json(meta_path, default={})
    meta.update(updates)
    meta["updatedAt"] = datetime.now(timezone.utc).isoformat()
    return write_json(meta_path, meta)
