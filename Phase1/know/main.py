from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any, Iterable, Optional

from settings import Settings, build_cli_parser
from utils import filter_allowed_videos, is_allowed_video_file
from chains.llm import create_gemini_model
from chains.timeline.timeline_chain import TimelineChain
from storage import create_run_directory, write_json, ensure_directory


def parse_cli_args(argv: Optional[Iterable[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Know 파이프라인 실행 엔트리 포인트",
        parents=[build_cli_parser()],
        add_help=True,
    )
    parser.add_argument(
        "--input-file",
        help="분석할 단일 영상 파일 경로",
    )
    parser.add_argument(
        "--process-label",
        help="영상에 해당하는 공정명 (예: '당구 큐대 제작')",
    )
    return parser.parse_args(argv)


def _validate_input_file(path_str: str) -> Path:
    path = Path(path_str).expanduser().resolve()
    if not path.exists():
        raise FileNotFoundError(f"입력 파일을 찾을 수 없습니다: {path}")
    if not path.is_file():
        raise ValueError(f"입력 경로가 파일이 아닙니다: {path}")
    if not is_allowed_video_file(path):
        raise ValueError(f"허용되지 않은 확장자입니다: {path.suffix}")
    return path


def run_pipeline(
    *,
    settings: Settings,
    input_file: Path,
    process_label: str,
) -> dict[str, Any]:
    model = create_gemini_model(settings.gemini_api_key)
    timeline_chain = TimelineChain(model=model)
    print("[진행] 타임라인 분석 파이프라인 실행 시작")
    timeline_output = timeline_chain.run(
        input_file=input_file,
        process_label=process_label,
    )
    print("[진행] 타임라인 분석 파이프라인 실행 완료")

    timeline_result = timeline_output["timeline"]
    raw_response = timeline_output["raw_response"]
    chain1_run_time = timeline_output.get("chain1_run_time", 0.0)
    chain2_run_time = timeline_output.get("chain2_run_time", 0.0)
    process_label = timeline_output.get("process_label") or process_label

    ensure_directory(settings.output_dir)
    timeline_path = settings.output_dir / f"{input_file.stem}_timeline.json"
    write_json(timeline_path, timeline_result.to_dict())

    run_dir = create_run_directory(settings.temp_dir)
    raw_log_path = run_dir / "timeline_raw_response.json"
    
    # raw_response는 이미 dict 형태이므로 그대로 저장
    log_data = {
        "model": timeline_output["model"],
        "chain1_run_time": chain1_run_time,
        "chain2_run_time": chain2_run_time,
        "total_run_time": chain1_run_time + chain2_run_time,
        "responses": raw_response,
        "process_label": process_label,
    }
    write_json(raw_log_path, log_data)
    print(f"[진행] 분석 결과 저장 완료: {timeline_path}")
    print(f"[진행] 원시 응답 로그 저장 완료: {raw_log_path}")

    return {
        "timeline": timeline_result,
        "timeline_path": timeline_path,
        "log_path": raw_log_path,
        "process_label": process_label,
    }


def _prompt_for_input_file(settings: Settings) -> Path:
    input_dir = settings.input_dir
    if not input_dir.exists():
        raise FileNotFoundError(f"입력 디렉터리를 찾을 수 없습니다: {input_dir}")

    candidates = []
    for path in input_dir.iterdir():
        if path.is_file():
            candidates.append(path)

    video_files = filter_allowed_videos(candidates)
    if not video_files:
        raise RuntimeError(f"입력 디렉터리에 지원하는 영상 파일이 없습니다: {input_dir}")

    print("\n분석할 영상을 선택하세요:")
    for idx, path in enumerate(video_files, 1):
        print(f"  {idx}. {path.name}")

    while True:
        choice = input("\n번호 입력: ").strip()
        if not choice.isdigit():
            print("숫자를 입력해주세요.")
            continue
        selected_index = int(choice)
        if selected_index < 1 or selected_index > len(video_files):
            print("목록에 있는 번호를 입력해주세요.")
            continue
        selected_path = video_files[selected_index - 1]
        print(f"\n선택된 파일: {selected_path.name}")
        return selected_path


def _prompt_for_process_label() -> str:
    while True:
        label = input("\n공정명을 입력하세요: ").strip()
        if label:
            return label
        print("공정명은 비어 있을 수 없습니다.")


def main(argv: Optional[Iterable[str]] = None) -> None:
    namespace = parse_cli_args(argv)
    cli_overrides: dict[str, Any] = vars(namespace)
    settings = Settings.from_sources(cli_overrides=cli_overrides)

    input_path_str = namespace.input_file
    if input_path_str:
        input_file = _validate_input_file(input_path_str)
    else:
        input_file = _validate_input_file(str(_prompt_for_input_file(settings)))
    
    process_label_cli = namespace.process_label.strip() if namespace.process_label else None
    if process_label_cli:
        process_label = process_label_cli
    else:
        process_label = _prompt_for_process_label()

    result = run_pipeline(
        settings=settings,
        input_file=input_file,
        process_label=process_label,
    )

    # TODO: 결과 저장 및 후속 체인 라우팅 로직 구현
    timeline = result["timeline"]
    resolved_process_label = result.get("process_label") or process_label
    print(f"\n✅ 타임라인 분석 완료")
    print(f"  - 공정: {resolved_process_label}")
    print(f"  - 파일: {timeline.source_file}")
    print(f"  - 길이: {timeline.meta.duration_label} ({timeline.meta.duration_seconds}초)")
    print(f"  - 분석 구간 수: {len(timeline.analyses)}개")
    print(f"  - 결과 저장: {result['timeline_path']}")
    print(f"  - 로그 저장: {result['log_path']}")


if __name__ == "__main__":
    main(sys.argv[1:])

