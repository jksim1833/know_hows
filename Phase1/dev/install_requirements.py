"""Install development dependencies for the standalone chain environment.

모든 의존성 목록을 이 스크립트 내부에 정의하여 별도 requirements 파일 없이도
`python install_dependencies.py` 명령만으로 설치할 수 있도록 구성했습니다.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from typing import Iterable, Sequence, Set

DEFAULT_PACKAGES: tuple[str, ...] = (
    "google-generativeai",
    "jinja2",
    "langchain-core",
    "pydantic",
    "python-dotenv",
)


def run_command(command: Sequence[str]) -> None:
    print(f"[deps] 실행 명령: {' '.join(command)}")
    completed = subprocess.run(command, check=False)
    if completed.returncode != 0:
        raise RuntimeError(
            f"명령 실행 실패 (returncode={completed.returncode}). "
            "상세 오류 메시지를 확인하세요."
        )


def normalize_packages(packages: Iterable[str]) -> list[str]:
    unique: Set[str] = {pkg.strip() for pkg in packages if pkg and pkg.strip()}
    return sorted(unique)


def install_packages(
    base_packages: Iterable[str],
    *,
    upgrade: bool = False,
    include: Iterable[str] = (),
    exclude: Iterable[str] = (),
) -> None:
    packages = normalize_packages(base_packages)

    for extra in include:
        if extra.strip():
            packages.append(extra.strip())

    if exclude:
        excluded = {pkg.strip().lower() for pkg in exclude if pkg.strip()}
        packages = [pkg for pkg in packages if pkg.lower() not in excluded]

    packages = normalize_packages(packages)

    if not packages:
        raise ValueError("설치할 패키지가 비어 있습니다. include 옵션을 확인하세요.")

    command = [sys.executable, "-m", "pip", "install"]
    if upgrade:
        command.append("--upgrade")
    command.extend(packages)

    print("[deps] 설치 대상 패키지:")
    for pkg in packages:
        print(f"  - {pkg}")

    run_command(command)
    print("[deps] 패키지 설치 완료")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="개발용 체인 의존성 설치 스크립트")
    parser.add_argument(
        "--upgrade",
        action="store_true",
        help="이미 설치된 패키지가 있어도 최신 버전으로 업그레이드합니다.",
    )
    parser.add_argument(
        "--include",
        nargs="*",
        default=(),
        help="기본 목록 외 추가로 설치할 패키지 이름",
    )
    parser.add_argument(
        "--exclude",
        nargs="*",
        default=(),
        help="기본 목록에서 제거할 패키지 이름",
    )
    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()

    install_packages(
        DEFAULT_PACKAGES,
        upgrade=args.upgrade,
        include=args.include,
        exclude=args.exclude,
    )


if __name__ == "__main__":
    main()

