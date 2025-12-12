from __future__ import annotations

import json
import re
import time
from pathlib import Path
from time import perf_counter
from typing import Any, Dict

import google.generativeai as genai
from jinja2 import Environment, FileSystemLoader, TemplateNotFound
from langchain_core.runnables import Runnable, RunnableLambda, RunnablePassthrough

from schemas import CycleSummary, TimelineAnalysis, TimelineResult, VideoMetadata

META_TEMPLATE_FILENAME = "meta_prompt.jinja"
ANALYSIS_TEMPLATE_FILENAME = "analysis_prompt.jinja"


class TimelineChain:
    def __init__(
        self,
        *,
        model: genai.GenerativeModel,
        template_dir: Path | None = None,
        model_name: str | None = None,
    ) -> None:
        self._model = model
        self._model_name = model_name or getattr(model, "model_name", "unknown")
        self._template_dir = template_dir or Path(__file__).resolve().parent
        
        # 템플릿 로드
        self._meta_template = self._load_template(self._template_dir / META_TEMPLATE_FILENAME)
        self._analysis_template = self._load_template(self._template_dir / ANALYSIS_TEMPLATE_FILENAME)

        # 파이프라인 구성
        self._pipeline: Runnable = (
            RunnablePassthrough()
            
            # Chain 1: 메타데이터 추출
            .assign(_t1_start=RunnableLambda(lambda _: perf_counter()))
            .assign(uploaded_file=RunnableLambda(self._upload_file))
            .assign(meta_response_raw=RunnableLambda(self._extract_metadata))
            .assign(meta_data=RunnableLambda(self._parse_metadata))
            .assign(chain1_run_time=RunnableLambda(lambda d: perf_counter() - d["_t1_start"]))
            .assign(_save1=RunnableLambda(self._tap_save_chain1))
            
            # Chain 2: 구간 분석
            .assign(_t2_start=RunnableLambda(lambda _: perf_counter()))
            .assign(analysis_prompt=RunnableLambda(self._build_analysis_prompt))
            .assign(analysis_response_raw=RunnableLambda(self._analyze_segments))
            .assign(analyses=RunnableLambda(self._parse_analyses))
            .assign(chain2_run_time=RunnableLambda(lambda d: perf_counter() - d["_t2_start"]))
            .assign(_save2=RunnableLambda(self._tap_save_chain2))
            
            # 최종 결과 생성
            .assign(timeline=RunnableLambda(self._build_timeline_result))
            .assign(output=RunnableLambda(self._select_outputs))
        )

    def run(self, *, input_file: Path, process_label: str | None = None) -> Dict[str, Any]:
        if not process_label:
            raise ValueError("process_label is required for timeline analysis.")
        print("[진행] 타임라인 체인 실행 시작")
        output = self._pipeline.invoke(
            {
                "file_path": input_file,
                "file_name": input_file.name,
                "process_label": process_label,
            }
        )["output"]
        print("[진행] 타임라인 체인 실행 완료")
        return output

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

    # Chain 1: 메타데이터 추출 관련 함수들

    def _upload_file(self, params: Dict[str, Any]) -> genai.types.File:
        """파일 업로드"""
        file_path: Path = params["file_path"]
        print(f"[진행] 영상 업로드 시작: {file_path.name}")
        uploaded_file = genai.upload_file(path=str(file_path))
        ready_file = self._wait_for_file_ready(uploaded_file)
        print(f"[진행] 영상 업로드 완료: {file_path.name}")
        return ready_file

    def _wait_for_file_ready(
        self,
        uploaded_file: genai.types.File,
        *,
        timeout: float = 300.0,
        poll_interval: float = 1.0,
    ) -> genai.types.File:
        """업로드된 파일이 ACTIVE 상태가 될 때까지 대기"""
        start = perf_counter()
        current = uploaded_file

        def _state_name(file_obj: genai.types.File) -> str | None:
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
        """메타데이터 추출 API 호출"""
        uploaded_file = params["uploaded_file"]
        process_label = params.get("process_label")
        if not process_label:
            raise ValueError("process_label이 설정되어야 메타데이터를 추출할 수 있습니다.")
        
        # 메타데이터 프롬프트 생성
        prompt = self._meta_template.render(process_label=process_label).strip()
        if not prompt:
            raise ValueError("meta_prompt.jinja에서 생성된 프롬프트가 비어 있습니다.")

        # API 호출
        print("[진행] 메타데이터 분석 요청 전송")
        response = self._model.generate_content([uploaded_file, prompt])
        print("[진행] 메타데이터 분석 응답 수신")
        
        response_text = getattr(response, "text", None)
        if response_text is None:
            raise ValueError("Gemini 응답에서 text를 찾을 수 없습니다.")
        
        return response_text

    def _parse_metadata(self, params: Dict[str, Any]) -> Dict[str, Any]:
        """메타데이터 파싱 및 포맷팅"""
        response_text = params["meta_response_raw"]
        file_path: Path = params["file_path"]
        
        # JSON 추출
        json_payload = self._extract_json_block(response_text)
        try:
            parsed = json.loads(json_payload)
        except json.JSONDecodeError as exc:
            raise ValueError("메타데이터 응답이 올바른 JSON이 아닙니다.") from exc

        if "duration_seconds" not in parsed:
            raise ValueError("메타데이터에 duration_seconds가 없습니다.")

        duration_seconds = int(parsed["duration_seconds"])
        parsed["duration_seconds"] = duration_seconds

        if not parsed.get("duration_label"):
            parsed["duration_label"] = self._format_duration(duration_seconds)

        if parsed.get("file_size") in (None, 0):
            parsed["file_size"] = file_path.stat().st_size

        meta = VideoMetadata.parse_obj(parsed)

        print("[진행] 메타데이터 분석 결과 파싱 완료")

        return meta.dict()

    @staticmethod
    def _format_duration(seconds: int) -> str:
        """초를 mm:ss 형식으로 변환"""
        minutes = seconds // 60
        secs = seconds % 60
        return f"{minutes:02d}:{secs:02d}"

    def _tap_save_chain1(self, params: Dict[str, Any]) -> str:
        """Chain 1 결과 저장 및 로깅"""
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

    # Chain 2: 구간 분석 관련 함수들

    def _build_analysis_prompt(self, params: Dict[str, Any]) -> str:
        """구간 분석 프롬프트 생성"""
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
        
        print("[진행] 구간 분석 프롬프트 생성 완료")
        return prompt

    def _analyze_segments(self, params: Dict[str, Any]) -> str:
        """구간 분석 API 호출"""
        uploaded_file = params["uploaded_file"]
        prompt = params["analysis_prompt"]
        
        print("[진행] 구간 분석 요청 전송")
        response = self._model.generate_content([uploaded_file, prompt])
        print("[진행] 구간 분석 응답 수신")
        
        response_text = getattr(response, "text", None)
        if response_text is None:
            raise ValueError("Gemini 응답에서 text를 찾을 수 없습니다.")
        
        return response_text

    def _parse_analyses(self, params: Dict[str, Any]) -> Dict[str, Any]:
        """구간 분석 결과 파싱"""
        response_text = params["analysis_response_raw"]
        
        # JSON 추출
        json_payload = self._extract_json_block(response_text)
        try:
            parsed = json.loads(json_payload)
        except json.JSONDecodeError as exc:
            raise ValueError("구간 분석 응답이 올바른 JSON이 아닙니다.") from exc

        if "segments" not in parsed:
            raise ValueError("구간 분석 응답에 segments 필드가 없습니다.")

        segments_list = parsed["segments"]
        if not isinstance(segments_list, list) or len(segments_list) == 0:
            raise ValueError("segments가 비어있거나 배열이 아닙니다.")

        validated_segments = []
        for segment in segments_list:
            try:
                validated = TimelineAnalysis.parse_obj(segment)
                validated_segments.append(validated.dict())
            except Exception as e:
                print(f"[경고] 분석 항목 검증 실패: {e}, 항목: {segment}")
                continue

        if len(validated_segments) == 0:
            raise ValueError("유효한 분석 구간이 없습니다.")

        cycle_summary_data = parsed.get("cycle_summary")
        cycle_summary = None
        if cycle_summary_data is not None:
            try:
                cycle_summary = CycleSummary.parse_obj(cycle_summary_data).dict()
            except Exception as e:
                print(f"[경고] cycle_summary 검증 실패: {e}")

        print("[진행] 구간 분석 결과 파싱 완료")

        return {
            "segments": validated_segments,
            "cycle_summary": cycle_summary,
        }


    def _tap_save_chain2(self, params: Dict[str, Any]) -> str:
        """Chain 2 결과 저장 및 로깅"""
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

    # 최종 결과 생성

    def _build_timeline_result(self, params: Dict[str, Any]) -> TimelineResult:
        """최종 TimelineResult 생성"""
        file_name = params["file_name"]
        meta_data = params["meta_data"]
        analyses_data = params["analyses"]
        segments_data = analyses_data.get("segments", [])
        cycle_summary_data = analyses_data.get("cycle_summary")

        # VideoMetadata 객체 생성
        meta = VideoMetadata.parse_obj(meta_data)
        
        # TimelineAnalysis 객체 리스트 생성
        analysis_objects = [TimelineAnalysis.parse_obj(a) for a in segments_data]

        cycle_summary = (
            CycleSummary.parse_obj(cycle_summary_data)
            if cycle_summary_data
            else None
        )

        # TimelineResult 생성
        timeline = TimelineResult(
            source_file=file_name,
            meta=meta,
            analyses=analysis_objects,
            cycle_summary=cycle_summary,
        )
        
        print("[진행] 타임라인 결과 객체 구성 완료")

        return timeline

    def _select_outputs(self, params: Dict[str, Any]) -> Dict[str, Any]:
        """최종 출력 선택"""
        timeline = params["timeline"]
        meta_response_raw = params.get("meta_response_raw", "")
        analysis_response_raw = params.get("analysis_response_raw", "")
        
        # raw_response 구성
        raw_response = {
            "meta_response": meta_response_raw,
            "analysis_response": analysis_response_raw,
        }
        
        return {
            "timeline": timeline,
            "raw_response": raw_response,
            "model": self._model_name,
            "chain1_run_time": params.get("chain1_run_time", 0.0),
            "chain2_run_time": params.get("chain2_run_time", 0.0),
            "process_label": params.get("process_label"),
        }

    # 유틸리티 함수

    @staticmethod
    def _extract_json_block(text: str) -> str:
        """텍스트에서 JSON 블록 추출"""
        stripped = text.strip()
        fence_pattern = re.compile(r"```(?:json)?\s*(.*?)```", re.DOTALL | re.IGNORECASE)
        match = fence_pattern.search(stripped)
        if match:
            return match.group(1).strip()
        
        # JSON 블록이 없으면 전체 텍스트에서 JSON 추출 시도
        if stripped.startswith("{") and stripped.endswith("}"):
            return stripped
        
        # 중괄호로 감싸진 부분 찾기
        first = stripped.find("{")
        last = stripped.rfind("}")
        if first != -1 and last != -1 and first < last:
            return stripped[first:last+1]
        
        return stripped
