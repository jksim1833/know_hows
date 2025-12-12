from __future__ import annotations

from pathlib import Path
from typing import Iterable


ALLOWED_VIDEO_EXTENSIONS: tuple[str, ...] = ("mp4", "mpeg", "mov", "avi")


def is_allowed_video_file(path: Path) -> bool:
    return path.suffix.lower().lstrip(".") in ALLOWED_VIDEO_EXTENSIONS


def filter_allowed_videos(paths: Iterable[Path]) -> list[Path]:
    return [path for path in paths if is_allowed_video_file(path)]


def format_seconds(seconds: float) -> str:
    raise NotImplementedError("시간 포맷 변환 규칙은 아직 정의되지 않았습니다.")


def setup_logging(config_path: Path | None = None) -> None:
    raise NotImplementedError("로깅 설정 방식은 아직 확정되지 않았습니다.")