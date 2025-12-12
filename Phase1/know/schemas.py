from __future__ import annotations

from typing import List, Optional

from pydantic import BaseModel, Field, validator


def _validate_mmss(value: str) -> str:
    if not value:
        raise ValueError("시간 값은 비어 있을 수 없습니다.")
    parts = value.split(":")
    if len(parts) != 2:
        raise ValueError("시간은 mm:ss 형식이어야 합니다.")
    try:
        minutes = int(parts[0])
        seconds = int(parts[1])
    except ValueError as exc:
        raise ValueError("시간은 숫자로 구성되어야 합니다.") from exc
    if minutes < 0 or seconds < 0 or seconds >= 60:
        raise ValueError("시간 값이 유효하지 않습니다.")
    return value


class TimelineEvent(BaseModel):
    """레거시: 단일 시점 이벤트 모델 (하위 호환성 유지)"""
    timestamp: str = Field(..., description="HH:MM:SS 또는 MM:SS 형태의 타임스탬프")
    description: str = Field(..., description="해당 시점의 주요 내용 요약")
    audio_details: Optional[str] = Field(
        default=None, description="필요 시 오디오 관련 세부 내용"
    )
    visual_details: Optional[str] = Field(
        default=None, description="필요 시 비주얼 관련 세부 내용"
    )
    intent: Optional[str] = Field(
        default=None, description="예시나 데모가 전달하려는 의도"
    )

    @validator("timestamp")
    def validate_timestamp(cls, value: str) -> str:
        if not value:
            raise ValueError("timestamp는 비어 있을 수 없습니다.")
        return value


class StageTimeSpan(BaseModel):
    """공정 단계 시간 범위"""
    start: str = Field(..., description="단계 시작 시간 (mm:ss)")
    end: str = Field(..., description="단계 종료 시간 (mm:ss)")

    _validate_start = validator("start", allow_reuse=True)(_validate_mmss)
    _validate_end = validator("end", allow_reuse=True)(_validate_mmss)


class ProcessStage(BaseModel):
    """주요 공정 단계 정보"""
    stage_id: str = Field(..., description="단계 식별자 (예: S1)")
    stage_name: str = Field(..., description="단계 명칭")
    time_span: StageTimeSpan = Field(..., description="단계 시간 범위")
    objective: Optional[str] = Field(default=None, description="단계 목적 또는 기대 결과")
    key_actions: List[str] = Field(default_factory=list, description="핵심 행동 목록")
    primary_resources: List[str] = Field(default_factory=list, description="주요 투입 자원")
    notes: Optional[str] = Field(default=None, description="특이사항 또는 위험 요인")


class ParticipantInfo(BaseModel):
    """영상에 등장하는 참여자 정보"""
    role: str = Field(..., description="참여자 역할")
    count: Optional[int] = Field(default=None, description="인원 수 (파악 가능한 경우)")
    visibility: Optional[str] = Field(default=None, description="가시성 (명확/부분/불명확 등)")


class EnvironmentContext(BaseModel):
    """작업 환경 정보"""
    work_area: Optional[str] = Field(default=None, description="작업 공간 특성")
    constraints: List[str] = Field(default_factory=list, description="공간/안전/장비 제약")
    ambient_conditions: Optional[str] = Field(default=None, description="주변 환경 (조도, 소음 등)")


class ObservedEvent(BaseModel):
    """특별 이벤트 기록"""
    timestamp: str = Field(..., description="이벤트 발생 시각 (mm:ss)")
    event: str = Field(..., description="이벤트 내용")
    impact: Optional[str] = Field(default=None, description="공정에 미친 영향")

    _validate_timestamp = validator("timestamp", allow_reuse=True)(_validate_mmss)


class VideoOverview(BaseModel):
    """영상 전체 요약 정보"""
    title: Optional[str] = Field(default=None, description="영상 제목 또는 파일명")
    primary_process: Optional[str] = Field(default=None, description="대표 공정")
    summary: Optional[str] = Field(default=None, description="영상 핵심 요약")


class VideoMetadata(BaseModel):
    """영상 메타데이터 모델"""
    duration_seconds: int = Field(..., description="영상 길이 (초 단위)")
    duration_label: str = Field(..., description="영상 길이 (mm:ss 형식)")
    resolution: Optional[str] = Field(default=None, description="해상도 (예: 1920x1080)")
    codec: Optional[str] = Field(default=None, description="비디오 코덱")
    file_size: Optional[int] = Field(default=None, description="파일 크기 (바이트)")
    fps: Optional[float] = Field(default=None, description="초당 프레임 수")
    video_overview: Optional[VideoOverview] = Field(
        default=None, description="영상 전반 요약 정보"
    )
    process_breakdown: List[ProcessStage] = Field(
        default_factory=list, description="공정 단계 목록"
    )
    participants: List[ParticipantInfo] = Field(
        default_factory=list, description="참여자(인력) 정보"
    )
    environment: Optional[EnvironmentContext] = Field(
        default=None, description="작업 환경 정보"
    )
    observed_events: List[ObservedEvent] = Field(
        default_factory=list, description="특이 이벤트 기록"
    )

    @validator("duration_label")
    def validate_duration_label(cls, value: str) -> str:
        """mm:ss 형식 검증"""
        if not value:
            raise ValueError("duration_label은 비어 있을 수 없습니다.")
        parts = value.split(":")
        if len(parts) != 2:
            raise ValueError("duration_label은 mm:ss 형식이어야 합니다.")
        try:
            int(parts[0])
            int(parts[1])
        except ValueError:
            raise ValueError("duration_label은 숫자로 구성되어야 합니다.")
        return value


class SegmentTimeRange(BaseModel):
    """구간 시간 범위"""
    start: str = Field(..., description="구간 시작 시간 (mm:ss)")
    end: str = Field(..., description="구간 종료 시간 (mm:ss)")
    duration_seconds: Optional[int] = Field(
        default=None, description="구간 길이 (초 단위)"
    )

    _validate_start = validator("start", allow_reuse=True)(_validate_mmss)
    _validate_end = validator("end", allow_reuse=True)(_validate_mmss)


class SegmentResources(BaseModel):
    """구간별 자원 투입 정보"""
    operators: List[str] = Field(default_factory=list, description="인력/역할 목록")
    equipment: List[str] = Field(default_factory=list, description="장비/공구 목록")
    materials: List[str] = Field(default_factory=list, description="자재/소모품 목록")


class TimelineAnalysis(BaseModel):
    """구간별 작업 분석 모델"""
    segment_id: str = Field(..., description="구간 식별자 (예: OP01)")
    time_range: SegmentTimeRange = Field(..., description="구간 시간 범위")
    process_stage_ref: Optional[str] = Field(
        default=None, description="참조하는 공정 단계 ID"
    )
    operation: str = Field(..., description="단위 작업명")
    work_element: Optional[str] = Field(default=None, description="세부 동작")
    motion_category: Optional[str] = Field(
        default=None, description="VA/NVA/NNVA 등 동작 분류"
    )
    method_type: Optional[str] = Field(
        default=None, description="작업 방식 (수작업, 기계작업 등)"
    )
    resources: SegmentResources = Field(
        default_factory=SegmentResources, description="투입 자원 정보"
    )
    observed_posture: Optional[str] = Field(
        default=None, description="관찰된 작업 자세/움직임"
    )
    description: str = Field(..., description="구간 상세 설명")
    bottleneck_flag: bool = Field(
        default=False, description="병목 여부 표시"
    )
    issues: List[str] = Field(
        default_factory=list, description="비효율 또는 리스크 요인"
    )
    improvement_hint: Optional[str] = Field(
        default=None, description="개선 아이디어"
    )
    confidence: str = Field(
        ..., description="판단 확신도 (High/Medium/Low)"
    )

    @validator("confidence")
    def validate_confidence(cls, value: str) -> str:
        allowed = {"High", "Medium", "Low"}
        if value not in allowed:
            raise ValueError(f"confidence는 {allowed} 중 하나여야 합니다.")
        return value


class CycleSummary(BaseModel):
    """사이클 요약 정보"""
    total_segments: int = Field(..., description="총 구간 수")
    total_duration_seconds: int = Field(..., description="전체 소요 시간 (초)")
    value_added_ratio: Optional[str] = Field(
        default=None, description="가치/비가치 비율"
    )
    primary_bottlenecks: List[str] = Field(
        default_factory=list, description="주요 병목 구간 ID"
    )
    notable_downtimes: List[str] = Field(
        default_factory=list, description="주요 비가동 구간 ID"
    )
    overall_notes: Optional[str] = Field(
        default=None, description="총평 또는 추가 관찰"
    )


class TimelineResult(BaseModel):
    """타임라인 분석 결과 모델"""
    source_file: str = Field(..., description="분석한 원본 파일 이름")
    meta: VideoMetadata = Field(..., description="영상 메타데이터")
    analyses: List[TimelineAnalysis] = Field(
        ..., min_items=1, description="구간별 작업 분석 목록"
    )
    cycle_summary: Optional[CycleSummary] = Field(
        default=None, description="사이클 요약 정보"
    )

    def to_dict(self) -> dict:
        return self.dict()

