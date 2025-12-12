## 프로젝트 개요

- Python 기반 LangChain 파이프라인.
- 입력 영상으로부터 타임라인 분석 후, 선택한 후속 체인(SOP, Training, Robotics)으로 산출물 생성.

## 디렉터리 구조

- `requirment.toml`: Python 의존성 및 빌드 설정 — **구현 완료** (langchain, google-generativeai, jinja2 등).
- `secret.env`: 환경 변수 파일 (GEMINI_API_KEY) — **구현 완료**.
- `README.md`: 프로젝트 소개 및 실행 방법 — 현재 비어 있음.
- `configs/`
  - `chains.yaml`: 체인 설정(모델 옵션, 프롬프트 경로 등) — 내용 미작성.
  - `logging.yaml`: 로깅 포맷 및 레벨 설정 — 내용 미작성.
- `data/`
  - `input/`: 원본 영상 등 입력 파일.
  - `output/`: 최종 산출물(SOP, Robotics, Training) — 타임라인 결과 저장 구현 완료.
  - `temp/`: 실행별 중간 산출물·로그 — 타임라인 원시 응답 로그 저장 구현 완료.
- `know/`
  - `main.py`: CLI 인자 파서, 입력 파일 검증, 타임라인 체인 호출 및 결과 저장 — **구현 완료**.
  - `settings.py`: CLI/환경 변수/`.env` 우선순위 병합 로직 — **구현 완료**.
  - `schemas.py`: Pydantic 데이터 모델 (TimelineEvent, TimelineResult, VideoMetadata, TimelineAnalysis) — **구현 완료**.
  - `storage.py`: 디렉터리 생성·파일 입출력 유틸 (JSON, 텍스트, 실행 디렉터리 생성) — **구현 완료**.
  - `utils.py`: 영상 확장자 필터링 유틸 — **구현 완료**. 로깅/시간 포맷 함수는 TODO.
  - `preprocessing/`
    - `video.py`: 영상 프레임 추출, 씬 분할 — 미구현 (현재 단계에서 진행하지 않음).
    - `audio.py`: 오디오 추출 및 STT — 미구현 (현재 단계에서 진행하지 않음).
  - `chains/`
    - 공통: `base.py` — 미구현, `llm.py` (Gemini 클라이언트 생성 헬퍼) — **구현 완료**, `router.py` — 미구현.
    - `timeline/`: 
      - `timeline_chain.py` (LCEL 기반 2단계 Runnable 체인) — **구현 완료**
      - `meta_prompt.jinja` (메타데이터 추출 프롬프트) — **구현 완료**
      - `analysis_prompt.jinja` (구간 분석 프롬프트) — **구현 완료**
      - `timeline_prompt.jinja` (레거시 프롬프트, 현재 미사용)
    - `sop/`: `sop_chain.py`, `sop_prompt.jinja` — 미구현.
    - `robotics/`: `robotics_chain.py`, `robotics_prompt.jinja` — 미구현.
    - `training/`: `training_chain.py`, `training_prompt.jinja` — 미구현.

## 파이프라인 흐름

1. **입력 수집** (구현 완료): 
   - CLI `--input-file` 인자를 제공하면 기존 검증 로직으로 바로 실행.
   - 인자가 없으면 `main.py`가 `data/input` 디렉터리의 허용 확장자(`mp4`, `mpeg`, `mov`, `avi`) 파일을 열거하고 터미널에서 번호를 받아 선택하도록 안내.
2. **타임라인 체인 실행** (구현 완료): 
   - `TimelineChain`이 LCEL 기반 2단계 Runnable 체인으로 구성됨 (`RunnablePassthrough().assign()` 구조).
   - **Chain 1: 메타데이터 추출**
     - 영상 파일을 Gemini Files API로 업로드
     - `meta_prompt.jinja` 템플릿을 사용하여 메타데이터 추출 프롬프트 생성
     - 영상 길이(duration), 해상도, 코덱 등 메타데이터 추출
     - duration을 mm:ss 형식으로 변환 (`_format_duration`)
   - **Chain 2: 구간 분석**
     - Chain 1에서 추출한 메타데이터를 기반으로 `analysis_prompt.jinja` 템플릿 생성
     - 영상 전체를 초단위로 분석하여 작업 구간 식별 (예: 00:01~00:05, 00:05~00:07)
     - 각 구간의 시작/종료 시간(mm:ss), 작업명, 상세 설명 추출
   - 각 단계별 실행 시간 측정 (`perf_counter`)
   - 응답을 JSON으로 파싱하여 Pydantic 모델(`VideoMetadata`, `TimelineAnalysis`, `TimelineResult`)로 검증.
3. **결과 저장** (구현 완료):
   - 타임라인 분석 결과는 `data/output/{파일명}_timeline.json`에 저장.
   - 원시 응답 로그는 `data/temp/{타임스탬프}/timeline_raw_response.json`에 분리 저장.
4. **후속 체인 라우팅** (미구현): 라우터가 요청에 맞는 후속 체인(`sop`, `training`, `robotics`)을 선택하여 실행.

## 구현 완료 사항

### 환경 설정
- ✅ `secret.env` 파일 생성 (GEMINI_API_KEY)
- ✅ `requirment.toml` 의존성 설정 (langchain, google-generativeai, jinja2, pydantic 등)

### 공통 모듈
- ✅ `settings.py`: CLI 인자 > 시스템 환경 변수 > `.env` 파일 우선순위로 설정 병합
- ✅ `storage.py`: 디렉터리 생성, JSON/텍스트 파일 입출력, 실행별 타임스탬프 디렉터리 생성
- ✅ `utils.py`: 영상 확장자 필터링 (`is_allowed_video_file`, `filter_allowed_videos`)

### 데이터 모델
- ✅ `schemas.py`: 
  - `TimelineEvent`: 단일 시점 이벤트 모델 (레거시, 하위 호환성 유지)
  - `VideoMetadata`: 영상 메타데이터 모델 (duration_seconds, duration_label, resolution, codec, file_size, fps)
    - `duration_label`: mm:ss 형식 검증 포함
  - `TimelineAnalysis`: 구간별 작업 분석 모델 (start, end, action, details)
    - `start`, `end`: mm:ss 형식 검증 포함
  - `TimelineResult`: 타임라인 분석 결과 통합 모델
    - `meta`: VideoMetadata 필드
    - `analyses`: List[TimelineAnalysis] 필드 (기존 `events`에서 변경)
    - `summary`: 선택적 전체 요약

### 메인 파이프라인
- ✅ `main.py`: 
  - CLI 인자 파서 (`--input-file` 옵션 인자)
  - CLI 미제공 시 터미널 인터페이스로 입력 영상 선택 지원
  - 입력 파일 검증 (존재 여부, 파일 타입, 확장자)
  - 타임라인 체인 호출 및 결과 저장
  - 실행 시간 정보 포함 로깅 (chain1_run_time, chain2_run_time, total_run_time)
  - 결과 출력 형식 개선 (파일명, 길이, 분석 구간 수 등)

### 체인 구현
- ✅ `chains/llm.py`: Gemini 클라이언트 생성 헬퍼 (`create_gemini_client`)
- ✅ `chains/timeline/timeline_chain.py`: 
  - LCEL 기반 2단계 Runnable 체인 구성 (`RunnablePassthrough().assign()` 구조)
  - **Chain 1: 메타데이터 추출**
    - `_upload_file()`: Files API로 파일 업로드
    - `_extract_metadata()`: 메타데이터 추출 API 호출
    - `_parse_metadata()`: 메타데이터 파싱 및 `VideoMetadata` 검증
    - `_format_duration()`: 초를 mm:ss 형식으로 변환
    - `_tap_save_chain1()`: Chain 1 결과 저장 및 로깅
  - **Chain 2: 구간 분석**
    - `_build_analysis_prompt()`: 메타데이터 기반 분석 프롬프트 생성
    - `_analyze_segments()`: 구간 분석 API 호출
    - `_parse_analyses()`: 분석 결과 파싱 및 `TimelineAnalysis` 검증
    - `_tap_save_chain2()`: Chain 2 결과 저장 및 로깅
  - `_build_timeline_result()`: 최종 `TimelineResult` 객체 생성
  - `_select_outputs()`: 최종 출력 선택 (timeline, raw_response, 실행 시간 등)
  - `_extract_json_block()`: JSON 블록 추출 유틸리티
- ✅ `chains/timeline/meta_prompt.jinja`: 메타데이터 추출용 프롬프트 템플릿
- ✅ `chains/timeline/analysis_prompt.jinja`: 구간 분석용 프롬프트 템플릿 (메타데이터 기반)

## 추가로 필요한 작업

### 로깅 및 유틸리티
- ⏳ `utils.py`의 `setup_logging()` 함수 구현 (로깅 설정 방식 결정 필요)
- ⏳ `utils.py`의 `format_seconds()` 함수 구현 (시간 포맷 규칙 결정 필요)

### 설정 파일
- ⏳ `configs/chains.yaml`: 체인 설정(모델 옵션, 프롬프트 경로 등) 구체화
- ⏳ `configs/logging.yaml`: 로깅 포맷 및 레벨 설정 구체화

### 후속 체인
- ⏳ `chains/router.py`: 후속 체인 라우팅 로직 구현
- ⏳ `chains/sop/`: SOP 체인 및 프롬프트 구현
- ⏳ `chains/training/`: Training 체인 및 프롬프트 구현
- ⏳ `chains/robotics/`: Robotics 체인 및 프롬프트 구현

### 전처리 (선택 사항)
- ⏳ `preprocessing/video.py`: 영상 프레임 추출, 씬 분할 (현재 단계에서 진행하지 않음)
- ⏳ `preprocessing/audio.py`: 오디오 추출 및 STT (현재 단계에서 진행하지 않음)

### 문서화
- ⏳ `README.md`: 프로젝트 소개, 설치/실행 가이드 작성

## 최근 업데이트 (2024)

### 타임라인 체인 재구성 (2단계 파이프라인)
- ✅ **구조 변경**: 단일 파이프라인 → 2단계 파이프라인 (Chain 1: 메타데이터, Chain 2: 구간 분석)
- ✅ **프롬프트 분리**: `meta_prompt.jinja`, `analysis_prompt.jinja` 생성
- ✅ **데이터 모델 확장**: `VideoMetadata`, `TimelineAnalysis` 스키마 추가
- ✅ **시간 포맷 통일**: 모든 시간을 mm:ss 형식으로 통일
- ✅ **구간 기반 분석**: 초단위 작업 구간 분석 (예: 00:01~00:05, 00:05~00:07)
- ✅ **실행 시간 측정**: 각 chain별 실행 시간 측정 및 로깅
- ✅ **에러 처리 강화**: 각 단계별 검증 및 에러 처리 개선
- ✅ **CLI 개선**: 인자 없이도 터미널에서 입력 영상을 선택할 수 있는 인터랙티브 로직 추가

