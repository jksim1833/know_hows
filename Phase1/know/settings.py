from __future__ import annotations

import argparse
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Optional

from dotenv import load_dotenv


PROJECT_ROOT = Path(__file__).resolve().parent.parent
ENV_FILE = PROJECT_ROOT / "secret.env"


# 다른 소스보다 먼저 .env를 로드하지만, 시스템 환경 변수가 이미 존재하면 덮어쓰지 않는다.
load_dotenv(ENV_FILE, override=False)


def _resolve_path(value: Any, *, default: Path) -> Path:
    if value is None:
        return default
    return Path(value).expanduser().resolve()


def _collect_environment() -> Dict[str, str]:
    # load_dotenv에 의해 .env 값이 os.environ에 병합되었으므로
    # 현재 os.environ이 시스템 환경 > .env 순서를 반영한다.
    return dict(os.environ)


def build_cli_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--gemini-api-key", dest="GEMINI_API_KEY", help="Google Gemini API 키")
    parser.add_argument(
        "--data-root",
        dest="DATA_ROOT",
        help="데이터 루트 디렉터리 경로",
    )
    parser.add_argument(
        "--output-dir",
        dest="OUTPUT_DIR",
        help="최종 산출물 출력 디렉터리 경로",
    )
    parser.add_argument(
        "--temp-dir",
        dest="TEMP_DIR",
        help="실행별 중간 산출물·로그 저장 디렉터리 경로",
    )
    return parser


@dataclass(frozen=True)
class Settings:
    gemini_api_key: str
    data_root: Path
    input_dir: Path
    output_dir: Path
    temp_dir: Path

    @classmethod
    def from_sources(
        cls,
        cli_overrides: Optional[Dict[str, Any]] = None,
    ) -> "Settings":
        cli_overrides = {k: v for k, v in (cli_overrides or {}).items() if v is not None}
        env_map = _collect_environment()

        merged: Dict[str, Any] = {**env_map, **cli_overrides}

        gemini_api_key = merged.get("GEMINI_API_KEY")
        if not gemini_api_key:
            raise RuntimeError("GEMINI_API_KEY가 설정되지 않았습니다. secret.env 혹은 CLI 인자를 확인하세요.")

        data_root = _resolve_path(
            merged.get("DATA_ROOT"),
            default=PROJECT_ROOT / "data",
        )
        input_dir = data_root / "input"
        output_dir = _resolve_path(
            merged.get("OUTPUT_DIR"),
            default=PROJECT_ROOT / "data" / "output",
        )
        temp_dir = _resolve_path(
            merged.get("TEMP_DIR"),
            default=PROJECT_ROOT / "data" / "temp",
        )

        return cls(
            gemini_api_key=gemini_api_key,
            data_root=data_root,
            input_dir=input_dir,
            output_dir=output_dir,
            temp_dir=temp_dir,
        )

    def to_dict(self) -> Dict[str, Any]:
        return {
            "GEMINI_API_KEY": self.gemini_api_key,
            "DATA_ROOT": str(self.data_root),
            "INPUT_DIR": str(self.input_dir),
            "OUTPUT_DIR": str(self.output_dir),
            "TEMP_DIR": str(self.temp_dir),
        }

