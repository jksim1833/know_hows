"""Standalone development chain mirroring the production timeline chain."""

from __future__ import annotations

import argparse
import json
import os
import re
import time
from dataclasses import dataclass, field
from pathlib import Path
from time import perf_counter
from typing import Any, Dict, Iterable, List, Optional

import google.generativeai as genai
from jinja2 import Environment, FileSystemLoader, TemplateNotFound
from langchain_core.runnables import Runnable, RunnableLambda, RunnablePassthrough

META_TEMPLATE_FILENAME = "meta_prompt.jinja"
ANALYSIS_TEMPLATE_FILENAME = "analysis_prompt.jinja"

DEV_ROOT = Path(__file__).resolve().parent
INPUT_DIR = DEV_ROOT / "input"
OUTPUT_DIR = DEV_ROOT / "output"
SECRETS_FILE = DEV_ROOT / "secrets.env"

INPUT_DIR.mkdir(parents=True, exist_ok=True)
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

ALLOWED_VIDEO_EXTENSIONS = {
    ".mp4",
    ".mov",
    ".avi",
    ".mkv",
    ".webm",
    ".m4v",
}


def _load_gemini_api_key() -> str:
    api_key = os.environ.get("GEMINI_API_KEY")
    if api_key:
        return api_key.strip()

    if not SECRETS_FILE.exists():
        raise RuntimeError(
            "GEMINI_API_KEY is not configured. Set GEMINI_API_KEY env var or create dev/secrets.env."
        )

    for line in SECRETS_FILE.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        if "=" not in line:
            continue
        key, value = line.split("=", 1)
        if key.strip() == "GEMINI_API_KEY":
            value = value.strip()
            if not value:
                break
            return value

    raise RuntimeError("GEMINI_API_KEY not found in dev/secrets.env")


GEMINI_API_KEY = _load_gemini_api_key()
genai.configure(api_key=GEMINI_API_KEY)


@dataclass
class VideoMetadata:
    """Lightweight representation of video metadata."""

    duration_seconds: int
    duration_label: str
    resolution: Optional[str] = None
    codec: Optional[str] = None
    file_size: Optional[int] = None
    extra: Dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_payload(cls, payload: Dict[str, Any]) -> "VideoMetadata":
        known_keys = {"duration_seconds", "duration_label", "resolution", "codec", "file_size"}
        extra = {k: v for k, v in payload.items() if k not in known_keys}
        return cls(
            duration_seconds=int(payload["duration_seconds"]),
            duration_label=str(payload["duration_label"]),
            resolution=payload.get("resolution"),
            codec=payload.get("codec"),
            file_size=payload.get("file_size"),
            extra=extra,
        )

    def to_dict(self) -> Dict[str, Any]:
        payload = {
            "duration_seconds": self.duration_seconds,
            "duration_label": self.duration_label,
            "resolution": self.resolution,
            "codec": self.codec,
            "file_size": self.file_size,
        }
        payload.update(self.extra)
        return payload


@dataclass
class TimelineAnalysis:
    """Segment-level analysis details."""

    segment_id: str
    time_range: Dict[str, Any]
    operation: str
    details: Dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_payload(cls, payload: Dict[str, Any]) -> "TimelineAnalysis":
        base_keys = {"segment_id", "time_range", "operation"}
        return cls(
            segment_id=str(payload.get("segment_id") or payload.get("id") or "SEG"),
            time_range=payload.get("time_range") or {},
            operation=str(payload.get("operation") or payload.get("summary") or ""),
            details={k: v for k, v in payload.items() if k not in base_keys},
        )

    def to_dict(self) -> Dict[str, Any]:
        payload = {
            "segment_id": self.segment_id,
            "time_range": self.time_range,
            "operation": self.operation,
        }
        payload.update(self.details)
        return payload


@dataclass
class CycleSummary:
    """Optional summary of repeated cycles."""

    summary: str
    details: Dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_payload(cls, payload: Dict[str, Any]) -> "CycleSummary":
        summary = str(payload.get("summary") or payload.get("description") or "")
        details = {k: v for k, v in payload.items() if k != "summary"}
        return cls(summary=summary, details=details)

    def to_dict(self) -> Dict[str, Any]:
        payload = {"summary": self.summary}
        payload.update(self.details)
        return payload


@dataclass
class TimelineResult:
    """Container for the final timeline result."""

    source_file: str
    meta: VideoMetadata
    analyses: List[TimelineAnalysis]
    cycle_summary: Optional[CycleSummary] = None
    model: Optional[str] = None
    process_label: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "source_file": self.source_file,
            "meta": self.meta.to_dict(),
            "analyses": [analysis.to_dict() for analysis in self.analyses],
            "cycle_summary": self.cycle_summary.to_dict() if self.cycle_summary else None,
            "model": self.model,
            "process_label": self.process_label,
        }


class TimelineChain:
    """Standalone clone of the production timeline chain for development."""

    def __init__(
        self,
        *,
        model: Optional[genai.GenerativeModel] = None,
        template_dir: Optional[Path] = None,
        model_name: Optional[str] = None,
    ) -> None:
        self._model = model or genai.GenerativeModel("gemini-3-pro-preview")
        self._model_name = model_name or getattr(self._model, "model_name", "gemini-3-pro-preview")
        default_template_dir = Path(__file__).resolve().parent / "timeline"
        self._template_dir = template_dir or default_template_dir

        self._meta_template = self._load_template(self._template_dir / META_TEMPLATE_FILENAME)
        self._analysis_template = self._load_template(self._template_dir / ANALYSIS_TEMPLATE_FILENAME)

        self._pipeline: Runnable = (
            RunnablePassthrough()
            .assign(_t1_start=RunnableLambda(lambda _: perf_counter()))
            .assign(uploaded_file=RunnableLambda(self._upload_file))
            .assign(meta_response_raw=RunnableLambda(self._extract_metadata))
            .assign(meta_data=RunnableLambda(self._parse_metadata))
            .assign(chain1_run_time=RunnableLambda(lambda d: perf_counter() - d["_t1_start"]))
            .assign(_save1=RunnableLambda(self._tap_save_chain1))
            .assign(_t2_start=RunnableLambda(lambda _: perf_counter()))
            .assign(analysis_prompt=RunnableLambda(self._build_analysis_prompt))
            .assign(analysis_response_raw=RunnableLambda(self._analyze_segments))
            .assign(analyses=RunnableLambda(self._parse_analyses))
            .assign(chain2_run_time=RunnableLambda(lambda d: perf_counter() - d["_t2_start"]))
            .assign(_save2=RunnableLambda(self._tap_save_chain2))
            .assign(timeline=RunnableLambda(self._build_timeline_result))
            .assign(output=RunnableLambda(self._select_outputs))
        )

    def run(self, *, input_file: Path, process_label: Optional[str] = None) -> Dict[str, Any]:
        if not process_label:
            raise ValueError("process_label is required for timeline analysis.")
        print("[DEV] 타임라인 체인 실행 시작")
        output = self._pipeline.invoke(
            {
                "file_path": input_file,
                "file_name": input_file.name,
                "process_label": process_label,
            }
        )["output"]
        print("[DEV] 타임라인 체인 실행 완료")
        return output

    def run_from_input(
        self,
        input_name: str,
        *,
        process_label: Optional[str] = None,
        output_name: Optional[str] = None,
    ) -> Dict[str, Any]:
        input_path = _validate_input_file(input_name)
        label = process_label or input_path.stem
        result = run_pipeline(self, input_file=input_path, process_label=label, output_name=output_name)
        print(f"[DEV] 결과가 저장되었습니다: {result['timeline_path']}")
        print(f"[DEV] 원시 응답 로그가 저장되었습니다: {result['raw_path']}")
        return result

    def _load_template(self, template_path: Path):
        if not template_path.exists():
            raise FileNotFoundError(f"프롬프트 템플릿을 찾을 수 없습니다: {template_path}")

        env = Environment(
            loader=FileSystemLoader(str(template_path.parent)),
            autoescape=False,
            trim_blocks=True,
            lstrip_blocks=True,
        )
        try:
            return env.get_template(template_path.name)
        except TemplateNotFound as exc:
            raise FileNotFoundError(f"프롬프트 템플릿을 불러올 수 없습니다: {template_path}") from exc

    def _upload_file(self, params: Dict[str, Any]) -> genai.types.File:
        file_path: Path = params["file_path"]
        print(f"[DEV] 영상 업로드 시작: {file_path.name}")
        uploaded_file = genai.upload_file(path=str(file_path))
        ready_file = self._wait_for_file_ready(uploaded_file)
        print(f"[DEV] 영상 업로드 완료: {file_path.name}")
        return ready_file

    def _wait_for_file_ready(
        self,
        uploaded_file: genai.types.File,
        *,
        timeout: float = 300.0,
        poll_interval: float = 1.0,
    ) -> genai.types.File:
        start = perf_counter()
        current = uploaded_file

        def _state_name(file_obj: genai.types.File) -> Optional[str]:
            state = getattr(file_obj, "state", None)
            if state is None:
                return None
            return getattr(state, "name", str(state))

        while _state_name(current) == "PROCESSING":
            if perf_counter() - start > timeout:
                raise TimeoutError("파일 업로드 처리 시간이 초과되었습니다.")
            time.sleep(poll_interval)
            current = genai.get_file(current.name)

        state_name = _state_name(current)
        if state_name not in (None, "ACTIVE"):
            raise RuntimeError(f"파일 업로드 실패: 상태={state_name}")

        return current

    def _extract_metadata(self, params: Dict[str, Any]) -> str:
        uploaded_file = params["uploaded_file"]
        process_label = params.get("process_label")
        if not process_label:
            raise ValueError("process_label이 설정되어야 메타데이터를 추출할 수 있습니다.")

        prompt = self._meta_template.render(process_label=process_label).strip()
        if not prompt:
            raise ValueError("meta_prompt.jinja에서 생성된 프롬프트가 비어 있습니다.")

        print("[DEV] 메타데이터 분석 요청 전송")
        response = self._model.generate_content([uploaded_file, prompt])
        print("[DEV] 메타데이터 분석 응답 수신")

        response_text = getattr(response, "text", None)
        if response_text is None:
            raise ValueError("Gemini 응답에서 text를 찾을 수 없습니다.")

        return response_text

    def _parse_metadata(self, params: Dict[str, Any]) -> Dict[str, Any]:
        response_text = params["meta_response_raw"]
        file_path: Path = params["file_path"]

        json_payload = self._extract_json_block(response_text)
        parsed = json.loads(json_payload)

        if "duration_seconds" not in parsed:
            raise ValueError("메타데이터에 duration_seconds가 없습니다.")

        duration_seconds = int(parsed["duration_seconds"])
        parsed["duration_seconds"] = duration_seconds

        if not parsed.get("duration_label"):
            parsed["duration_label"] = self._format_duration(duration_seconds)

        if parsed.get("file_size") in (None, 0):
            parsed["file_size"] = file_path.stat().st_size

        meta = VideoMetadata.from_payload(parsed)

        print("[DEV] 메타데이터 분석 결과 파싱 완료")

        return meta.to_dict()

    @staticmethod
    def _format_duration(seconds: int) -> str:
        minutes = seconds // 60
        secs = seconds % 60
        return f"{minutes:02d}:{secs:02d}"

    def _tap_save_chain1(self, params: Dict[str, Any]) -> str:
        meta_data = params.get("meta_data", {})
        run_time = params.get("chain1_run_time", 0.0)
        process_label = params.get("process_label")

        print("\n===================== Chain 1: 메타데이터 추출 =====================")
        if process_label:
            print(f"Process: {process_label}")
        print(f"Duration: {meta_data.get('duration_label', 'N/A')} ({meta_data.get('duration_seconds', 0)}초)")
        if meta_data.get("resolution"):
            print(f"Resolution: {meta_data.get('resolution')}")
        if meta_data.get("codec"):
            print(f"Codec: {meta_data.get('codec')}")
        print(f"\n[시간] chain1_run_time: {run_time:.3f}s")

        return ""

    def _build_analysis_prompt(self, params: Dict[str, Any]) -> str:
        file_name = params["file_name"]
        meta_data = params["meta_data"]
        process_label = params.get("process_label")
        if not process_label:
            raise ValueError("process_label이 설정되어야 구간 분석 프롬프트를 생성할 수 있습니다.")

        meta_context = json.dumps(meta_data, ensure_ascii=False, indent=2)

        template_context = {
            "file_name": file_name,
            "duration_label": meta_data["duration_label"],
            "duration_seconds": meta_data["duration_seconds"],
            "resolution": meta_data.get("resolution"),
            "codec": meta_data.get("codec"),
            "process_label": process_label,
            "meta_context": meta_context,
        }

        prompt = self._analysis_template.render(**template_context).strip()
        if not prompt:
            raise ValueError("analysis_prompt.jinja에서 생성된 프롬프트가 비어 있습니다.")

        print("[DEV] 구간 분석 프롬프트 생성 완료")
        return prompt

    def _analyze_segments(self, params: Dict[str, Any]) -> str:
        uploaded_file = params["uploaded_file"]
        prompt = params["analysis_prompt"]

        print("[DEV] 구간 분석 요청 전송")
        response = self._model.generate_content([uploaded_file, prompt])
        print("[DEV] 구간 분석 응답 수신")

        response_text = getattr(response, "text", None)
        if response_text is None:
            raise ValueError("Gemini 응답에서 text를 찾을 수 없습니다.")

        return response_text

    def _parse_analyses(self, params: Dict[str, Any]) -> Dict[str, Any]:
        response_text = params["analysis_response_raw"]

        json_payload = self._extract_json_block(response_text)
        parsed = json.loads(json_payload)

        if "segments" not in parsed:
            raise ValueError("구간 분석 응답에 segments 필드가 없습니다.")

        segments_list = parsed["segments"]
        if not isinstance(segments_list, Iterable) or len(segments_list) == 0:
            raise ValueError("segments가 비어있거나 배열이 아닙니다.")

        validated_segments = []
        for segment in segments_list:
            try:
                validated_segments.append(TimelineAnalysis.from_payload(segment).to_dict())
            except Exception as exc:
                print(f"[경고] 분석 항목 검증 실패: {exc}, 항목: {segment}")
                continue

        if len(validated_segments) == 0:
            raise ValueError("유효한 분석 구간이 없습니다.")

        cycle_summary_data = parsed.get("cycle_summary")
        cycle_summary = None
        if cycle_summary_data is not None:
            try:
                cycle_summary = CycleSummary.from_payload(cycle_summary_data).to_dict()
            except Exception as exc:
                print(f"[경고] cycle_summary 검증 실패: {exc}")

        print("[DEV] 구간 분석 결과 파싱 완료")

        return {
            "segments": validated_segments,
            "cycle_summary": cycle_summary,
        }

    def _tap_save_chain2(self, params: Dict[str, Any]) -> str:
        analyses_payload = params.get("analyses", {})
        segments = analyses_payload.get("segments", [])
        run_time = params.get("chain2_run_time", 0.0)
        process_label = params.get("process_label")

        print("\n===================== Chain 2: 구간 분석 =====================")
        if process_label:
            print(f"Process: {process_label}")
        print(f"총 {len(segments)}개의 구간이 분석되었습니다:")
        for i, analysis in enumerate(segments, 1):
            segment_id = analysis.get("segment_id", f"SEG{i:02d}")
            time_range = analysis.get("time_range", {})
            start = time_range.get("start")
            end = time_range.get("end")
            operation = analysis.get("operation")
            print(f"  {i}. [{segment_id}] {start} ~ {end}: {operation}")
        print(f"\n[시간] chain2_run_time: {run_time:.3f}s")

        return ""

    def _build_timeline_result(self, params: Dict[str, Any]) -> TimelineResult:
        file_name = params["file_name"]
        meta_data = params["meta_data"]
        analyses_data = params["analyses"]
        segments_data = analyses_data.get("segments", [])
        cycle_summary_data = analyses_data.get("cycle_summary")

        meta = VideoMetadata.from_payload(meta_data)

        analysis_objects = [TimelineAnalysis.from_payload(a) for a in segments_data]

        cycle_summary = (
            CycleSummary.from_payload(cycle_summary_data)
            if cycle_summary_data
            else None
        )

        timeline = TimelineResult(
            source_file=file_name,
            meta=meta,
            analyses=analysis_objects,
            cycle_summary=cycle_summary,
            model=self._model_name,
            process_label=params.get("process_label"),
        )

        print("[DEV] 타임라인 결과 객체 구성 완료")

        return timeline

    def _select_outputs(self, params: Dict[str, Any]) -> Dict[str, Any]:
        timeline: TimelineResult = params["timeline"]
        meta_response_raw = params.get("meta_response_raw", "")
        analysis_response_raw = params.get("analysis_response_raw", "")

        raw_response = {
            "meta_response": meta_response_raw,
            "analysis_response": analysis_response_raw,
        }

        return {
            "timeline": timeline.to_dict(),
            "raw_response": raw_response,
            "model": self._model_name,
            "chain1_run_time": params.get("chain1_run_time", 0.0),
            "chain2_run_time": params.get("chain2_run_time", 0.0),
            "process_label": params.get("process_label"),
        }

    @staticmethod
    def _extract_json_block(text: str) -> str:
        stripped = text.strip()
        fence_pattern = re.compile(r"```(?:json)?\s*(.*?)```", re.DOTALL | re.IGNORECASE)
        match = fence_pattern.search(stripped)
        if match:
            return match.group(1).strip()

        if stripped.startswith("{") and stripped.endswith("}"):
            return stripped

        first = stripped.find("{")
        last = stripped.rfind("}")
        if first != -1 and last != -1 and first < last:
            return stripped[first : last + 1]

        return stripped


__all__ = [
    "CycleSummary",
    "TimelineAnalysis",
    "TimelineChain",
    "TimelineResult",
    "VideoMetadata",
]


def _is_allowed_video_file(path: Path) -> bool:
    return path.suffix.lower() in ALLOWED_VIDEO_EXTENSIONS


def _filter_allowed_videos(paths: Iterable[Path]) -> List[Path]:
    return [path for path in paths if _is_allowed_video_file(path)]


def _resolve_input_file(path_str: str) -> Path:
    candidate = Path(path_str).expanduser()
    if not candidate.is_absolute():
        potential = INPUT_DIR / candidate
        if potential.exists():
            candidate = potential
    candidate = candidate.resolve()
    return candidate


def _validate_input_file(path_str: str) -> Path:
    path = _resolve_input_file(path_str)
    if not path.exists():
        raise FileNotFoundError(f"입력 파일을 찾을 수 없습니다: {path}")
    if not path.is_file():
        raise ValueError(f"입력 경로가 파일이 아닙니다: {path}")
    if not _is_allowed_video_file(path):
        raise ValueError(f"지원하지 않는 영상 확장자입니다: {path.suffix}")
    return path


def _prompt_for_input_file() -> Path:
    if not INPUT_DIR.exists():
        raise FileNotFoundError(f"입력 디렉터리를 찾을 수 없습니다: {INPUT_DIR}")

    candidates = [path for path in INPUT_DIR.iterdir() if path.is_file()]
    video_files = _filter_allowed_videos(candidates)
    if not video_files:
        raise RuntimeError(f"입력 디렉터리에 지원하는 영상 파일이 없습니다: {INPUT_DIR}")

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
        return selected_path.resolve()


def _prompt_for_process_label() -> str:
    while True:
        label = input("\n공정명을 입력하세요: ").strip()
        if label:
            return label
        print("공정명은 비어 있을 수 없습니다.")


def _write_json(path: Path, data: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fp:
        json.dump(data, fp, ensure_ascii=False, indent=2)


def run_pipeline(
    chain: TimelineChain,
    *,
    input_file: Path,
    process_label: str,
    output_name: Optional[str] = None,
) -> Dict[str, Any]:
    print("[DEV] 타임라인 분석 파이프라인 실행 시작")
    output = chain.run(input_file=input_file, process_label=process_label)
    print("[DEV] 타임라인 분석 파이프라인 실행 완료")

    timeline_result = output["timeline"]
    raw_response = output.get("raw_response", {})
    chain1_run_time = output.get("chain1_run_time", 0.0)
    chain2_run_time = output.get("chain2_run_time", 0.0)
    resolved_process_label = output.get("process_label") or process_label

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    if output_name:
        timeline_path = OUTPUT_DIR / output_name
    else:
        timeline_path = OUTPUT_DIR / f"{input_file.stem}_timeline.json"

    raw_log_path = OUTPUT_DIR / f"{input_file.stem}_raw_response.json"

    _write_json(timeline_path, timeline_result)
    log_data = {
        "model": output.get("model"),
        "chain1_run_time": chain1_run_time,
        "chain2_run_time": chain2_run_time,
        "total_run_time": chain1_run_time + chain2_run_time,
        "responses": raw_response,
        "process_label": resolved_process_label,
        "source_file": str(input_file),
    }
    _write_json(raw_log_path, log_data)

    return {
        "timeline": timeline_result,
        "timeline_path": timeline_path,
        "raw_path": raw_log_path,
        "process_label": resolved_process_label,
        "chain1_run_time": chain1_run_time,
        "chain2_run_time": chain2_run_time,
    }


def _build_cli_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run development timeline chain.")
    parser.add_argument(
        "--input-file",
        help="분석할 단일 영상 파일 경로 (미지정 시 입력 목록에서 선택)",
    )
    parser.add_argument(
        "--process-label",
        dest="process_label",
        help="영상에 해당하는 공정명 (예: '당구 큐대 제작')",
    )
    parser.add_argument(
        "--output",
        dest="output_name",
        help=f"결과 JSON 파일명 (기본값: <input>_timeline.json, 저장 위치: {OUTPUT_DIR.relative_to(DEV_ROOT)})",
    )
    return parser


def main() -> None:
    parser = _build_cli_parser()
    args = parser.parse_args()

    chain = TimelineChain()
    input_path_str = args.input_file
    if input_path_str:
        input_file = _validate_input_file(input_path_str)
    else:
        input_file = _prompt_for_input_file()

    process_label_cli = args.process_label.strip() if args.process_label else None
    if process_label_cli:
        process_label = process_label_cli
    else:
        process_label = _prompt_for_process_label()

    result = run_pipeline(
        chain,
        input_file=input_file,
        process_label=process_label,
        output_name=args.output_name,
    )

    timeline = result["timeline"]
    resolved_process_label = result["process_label"]
    meta = timeline.get("meta", {})
    duration_label = meta.get("duration_label", "알 수 없음")
    duration_seconds = meta.get("duration_seconds", 0)

    print("\n✅ 타임라인 분석 완료 (DEV)")
    print(f"  - 공정: {resolved_process_label}")
    print(f"  - 파일: {timeline.get('source_file', input_file.name)}")
    print(f"  - 길이: {duration_label} ({duration_seconds}초)")
    print(f"  - 분석 구간 수: {len(timeline.get('analyses', []))}개")
    print(f"  - 결과 저장: {result['timeline_path']}")
    print(f"  - 로그 저장: {result['raw_path']}")


if __name__ == "__main__":
    main()


