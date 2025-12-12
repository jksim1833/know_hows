import os
import json
from pathlib import Path
from typing import List, Dict, Any
import google.generativeai as genai

# [추가] LLMOps 모듈 가져오기 (이전 단계에서 설정한 모듈 활용)
try:
    from llmops_manager import get_client
except ImportError:
    # llmops_manager가 없는 경우를 대비한 Mock Client (단독 실행 테스트용)
    class MockClient:
        def run_analysis(self, video_prompt, ground_truth=None):
            print("[Mock] Gemini 호출 시뮬레이션")
            return "생성된 매뉴얼 내용입니다."
        def finish(self):
            print("[Mock] 전송 완료")
        class langfuse:
            def start_span(self, **kwargs):
                class MockSpan:
                    def update(self, **kwargs): pass
                    def end(self, **kwargs): pass
                return MockSpan()
    
    def get_client(user_id):
        return MockClient()

# ─────────────────────────────────────────────────────────────
# 1. 설정 (Configuration) - pathlib 활용
# ─────────────────────────────────────────────────────────────
BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data" / "inputs"
OUTPUT_FILE = BASE_DIR / "data" / "outputs" / "master_manual.md"
PROMPTY_PATH = BASE_DIR / "prompts" / "master_manual_OG.prompty"

# API 키 설정 (환경변수 권장)
API_KEY = os.environ.get("GEMINI_API_KEY")
MODEL_NAME = "gemini-2.5-flash" # 최신 모델명으로 업데이트 권장

# ─────────────────────────────────────────────────────────────
# 2. 데이터 로드 및 병합 (Data Merging Logic)
# ─────────────────────────────────────────────────────────────
def load_json(filepath: Path) -> Any:
    """JSON 파일을 로드하며, 파일이 없거나 에러 발생 시 빈 값을 반환합니다."""
    try:
        if not filepath.exists():
            print(f"[Warn] 파일을 찾을 수 없음: {filepath}")
            return [] # 빈 리스트 반환
        
        with open(filepath, 'r', encoding='utf-8') as f:
            return json.load(f)
    except Exception as e:
        print(f"[Warn] 데이터 로드 실패 ({filepath.name}): {e}")
        return []

def merge_analysis_data(rom_data, hoi_data, voice_data):
    """
    ROM(Body), HOI(Hand), Voice 데이터를 Step ID 기준으로 병합합니다.
    """
    merged_steps = {}

    # [수정] HOI 데이터 타입 확인 (List vs Dict 대응)
    if isinstance(hoi_data, list):
        task_name = "용접 작업"  # 기본값
        hoi_steps = hoi_data
    elif isinstance(hoi_data, dict):
        task_name = hoi_data.get("task_name", "용접 작업")
        hoi_steps = hoi_data.get("steps", [])
    else:
        # 데이터가 아예 없거나 잘못된 형식인 경우
        print("[Warn] HOI 데이터 형식이 올바르지 않습니다. 빈 프로세스로 시작합니다.")
        task_name = "작업 공정"
        hoi_steps = []

    # 1. HOI 데이터 기준 초기화
    for step in hoi_steps:
        sid = str(step.get("step_id", "Unknown"))
        # ID 포맷 통일 (예: 1 -> OP01)
        if "OP" not in sid and sid.isdigit() and int(sid) < 10: 
            sid = f"OP0{sid}" 
        elif "OP" not in sid:
             sid = f"OP{sid}"
        
        merged_steps[sid] = {
            "step_id": sid,
            "time_range": step.get("time_range"),
            "phase": step.get("phase"),
            "hand_data": step,  # 손 데이터 전체
            "body_data": {},    # 추후 병합
            "voice_data": ""    # 추후 병합
        }

    # 2. ROM 데이터 병합
    # rom_data가 None일 경우 빈 리스트로 처리
    if rom_data:
        rom_steps = rom_data if isinstance(rom_data, list) else rom_data.get("steps", [])
        
        for step in rom_steps:
            sid = str(step.get("step_id", ""))
            # ID 매칭 로직 (단순화)
            if "OP" not in sid and sid.isdigit() and int(sid) < 10: 
                sid = f"OP0{sid}"
            elif "OP" not in sid:
                sid = f"OP{sid}"
            
            if sid in merged_steps:
                merged_steps[sid]["body_data"] = step

    # 3. Voice 데이터 병합 (파일이 없어도 안전하게 처리)
    if voice_data and isinstance(voice_data, list):
        for step in voice_data:
            sid = str(step.get("step_id", ""))
            # ID 매칭 로직
            if "OP" not in sid and sid.isdigit() and int(sid) < 10: 
                sid = f"OP0{sid}"
            elif "OP" not in sid:
                sid = f"OP{sid}"

            if sid in merged_steps:
                # script 키가 없으면 content 등 다른 키를 찾아보거나 빈 문자열
                script = step.get("script") or step.get("content") or ""
                merged_steps[sid]["voice_data"] = script
    else:
        print("[Info] Voice 데이터가 없거나 형식이 맞지 않아 병합하지 않습니다.")

    return {
        "task_name": task_name,
        "steps": list(merged_steps.values())
    }

# ─────────────────────────────────────────────────────────────
# [핵심] LLMOps를 통한 매뉴얼 생성 (System Prompt 외부 로드)
# ─────────────────────────────────────────────────────────────
def generate_manual_with_llmops(ops_client, merged_data):
    print(f"[LLMOps] 매뉴얼 생성 요청 중...")
    
    # 1. Prompty 파일 로드 (없을 경우 하드코딩된 기본값 사용)
    try:
        if PROMPTY_PATH.exists():
            with open(PROMPTY_PATH, "r", encoding="utf-8") as f:
                prompty_content = f.read()
            
            # 간단 파싱: 'system:' 이후와 'user:' 이후를 분리
            if "user:" in prompty_content:
                parts = prompty_content.split("user:")
                system_part = parts[0].split("system:")[-1].strip()
                user_template = parts[1].strip()
            else:
                # user 섹션이 명시되지 않은 경우
                system_part = prompty_content
                user_template = "다음 데이터를 바탕으로 매뉴얼을 작성해줘:\n{{merged_data}}"
            
            user_prompt = user_template.replace("{{merged_data}}", json.dumps(merged_data, ensure_ascii=False, indent=2))
            full_prompt = f"{system_part}\n\n[USER REQUEST]\n{user_prompt}"
        else:
            raise FileNotFoundError(f"Prompty file not found: {PROMPTY_PATH}")

    except Exception as e:
        print(f"[Warn] Prompty 로드 실패 ({e}). 기본 프롬프트를 사용합니다.")
        # 기본 프롬프트 (Safety Net)
        full_prompt = f"""
        당신은 숙련된 기술 명장입니다. 다음 분석 데이터를 바탕으로 초보자도 쉽게 따라할 수 있는 현장 작업 매뉴얼을 작성해주세요.
        톤앤매너: 친절하고 전문적인 구어체 (해요체)
        
        [데이터]
        {json.dumps(merged_data, ensure_ascii=False)}
        """

    # 2. LLMOpsClient를 통한 실행 (자동 Tracing & Evaluation 준비)
    response = ops_client.run_analysis(
        video_prompt=full_prompt,
        ground_truth="N/A (Creative Task)" # 창작 과업이므로 정답지 없음
    )
    
    return response

# ─────────────────────────────────────────────────────────────
# 메인 실행
# ─────────────────────────────────────────────────────────────
def main():
    # 1. LLMOps 클라이언트 초기화
    client = get_client(user_id="manual_generator_bot")
    
    # Root Trace 시작
    # (llmops_manager가 없다면 이 부분은 무시되거나 Mock으로 처리됨)
    root_span = None
    if hasattr(client, 'langfuse'):
        root_span = client.langfuse.start_span(
            name="manual-generation-pipeline",
            metadata={"tags": ["production", "manual-gen"]}
        )

    try:
        # 2. 데이터 로드 (pathlib 사용)
        print("[Info] 데이터 로딩 중...")
        # 파일이 없어도 load_json이 []를 반환하므로 안전함
        rom = load_json(DATA_DIR / "rom_analysis_result.json")
        hoi = load_json(DATA_DIR / "hoi_analysis_result.json")
        voice = load_json(DATA_DIR / "voice_knowhow.json") 

        # 3. 데이터 병합
        print("[Info] 데이터 병합 중...")
        merged_data = merge_analysis_data(rom, hoi, voice)
        
        # 데이터가 너무 적으면 경고 (하지만 진행은 함)
        if not merged_data["steps"]:
            print("[Warn] 병합된 단계 데이터가 없습니다. 빈 매뉴얼이 생성될 수 있습니다.")

        # 4. 매뉴얼 생성
        manual_content = generate_manual_with_llmops(client, merged_data)

        # 5. 파일 저장
        if manual_content:
            OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)
            with open(OUTPUT_FILE, "w", encoding="utf-8") as f:
                f.write(manual_content)
            print(f"[Success] 매뉴얼 저장 완료: {OUTPUT_FILE}")
            print("-" * 30)
            # 미리보기 출력 (너무 길면 자름)
            preview = manual_content[:500].replace("\n", " ") + "..."
            print(f"Preview: {preview}")
            
            # Trace 결과 업데이트
            if root_span:
                root_span.update(output={"file_path": str(OUTPUT_FILE), "preview": manual_content[:100]})
        
        if root_span:
            root_span.end()

    except Exception as e:
        print(f"[Error] 파이프라인 실패: {e}")
        if root_span:
            root_span.update(level="ERROR", statusMessage=str(e))
            root_span.end()
    
    finally:
        # 6. 전송 완료 대기
        client.finish()

if __name__ == "__main__":
    main()