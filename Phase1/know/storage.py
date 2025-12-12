from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Any


def ensure_directory(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    return path


def create_run_directory(base_dir: Path, timestamp: datetime | None = None) -> Path:
    ts = timestamp or datetime.utcnow()
    dir_name = ts.strftime("%Y%m%d_%H%M%S")
    return ensure_directory(base_dir / dir_name)


def read_json(path: Path) -> Any:
    with path.open("r", encoding="utf-8") as fp:
        return json.load(fp)


def write_json(path: Path, data: Any) -> None:
    ensure_directory(path.parent)
    with path.open("w", encoding="utf-8") as fp:
        json.dump(data, fp, ensure_ascii=False, indent=2)


def write_text(path: Path, content: str) -> None:
    ensure_directory(path.parent)
    with path.open("w", encoding="utf-8") as fp:
        fp.write(content)

