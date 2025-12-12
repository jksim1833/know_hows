import os
import json
import time
import numpy as np
import nltk
from pathlib import Path
from dotenv import load_dotenv
import google.generativeai as genai
os.environ["DEEPEVAL_PER_ATTEMPT_TIMEOUT_SECONDS_OVERRIDE"] = "1000"
# DeepEval Imports
from deepeval.metrics import GEval
from deepeval.test_case import LLMTestCase, LLMTestCaseParams
from deepeval.models import GeminiModel 

# [핵심] Mock이 아닌 실제 모듈 Import
from llmops_manager import get_client  # ★ 실제 LLMOpsClient 사용
from generate_manual import (
    load_json, 
    merge_analysis_data, 
    generate_manual_with_llmops,
    DATA_DIR, 
    PROMPTY_PATH
)

load_dotenv()

# NLTK 설정
try:
    nltk.data.find('corpora/wordnet')
except LookupError:
    print("[Info] NLTK 데이터 다운로드 중...")
    nltk.download('wordnet')
    nltk.download('omw-1.4')
    nltk.download('punkt')

# API Key 확인
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
if not GEMINI_API_KEY:
    raise ValueError("GEMINI_API_KEY 환경변수가 설정되지 않았습니다.")

# ─────────────────────────────────────────────────────────────
# 1. Golden Reference (정답 데이터)
# ─────────────────────────────────────────────────────────────
GOLDEN_MANUAL = """
# [장인의 마스터 가이드] 스테인리스 난간 프레임 용접 실전 매뉴얼

용접은 단순히 쇠붙이를 붙이는 기술이 아니라, 안전과 품질을 담보하는 중요한 작업입니다. 30년 제 경험을 바탕으로, 스테인리스 난간 프레임 용접 작업을 처음 접하는 분들도 쉽게 따라 할 수 있도록 핵심만 담았습니다. 이 매뉴얼만 잘 숙지하면 현장에서 바로 적용 가능할 겁니다.

## 1단계: 용접 준비 및 부품 정렬

> 💡 **장인의 꿀팁:**  용접의 시작은 준비입니다. 삐뚤어진 재료는 아무리 용접을 잘해도 결과가 좋지 않습니다.

1.  **자세 잡기:**
    *   무릎을 충분히 굽혀 (약 135도) 몸의 중심을 낮추세요. 투명 의자에 앉은 듯한 느낌으로 자세를 잡으면 안정적입니다.
    *   허리와 목도 시야 확보를 위해 자연스럽게 굽히세요 (약 135~140도). 책을 읽을 때처럼 편안한 각도를 유지하는 게 중요합니다.
    *   양팔은 자연스럽게 뻗어 (약 140~155도) 프레임의 위치를 파악합니다.

``

2.  **프레임 정렬:**
    *   처음에는 다섯 손가락 전체로 부품을 단단히 잡고 위치를 잡습니다.
    *   그 다음, 검지 손가락 끝으로 살짝 눌러 (1~3초) 세밀하게 정렬 상태를 확인하세요. 마치 고급 만년필로 글씨를 쓰기 전에 펜촉을 확인하는 것처럼 집중해야 합니다.
    *   필요하다면 손 전체로 다시 잡고 위치를 조정합니다.
    *   검지 하나만 사용하여 도구를 좌우, 상하로 부드럽게 움직여 용접 포인트를 꼼꼼히 점검합니다 (5~13초).
    *   마지막으로, 엄지와 검지, 혹은 중지까지 사용하여 (14~20초) 아주 작은 부분까지 정밀하게 조정하며 준비를 마칩니다.

``

3.  **안전 확인:**
    *   작업 공간에 동료가 있는지 항상 확인하세요. 주변을 살피는 것은 용접 실력만큼 중요한 습관입니다.

## 2단계: 난간 구성품 용접

> 💡 **장인의 꿀팁:** 용접봉의 각도와 속도가 용접 품질을 좌우합니다. 일정한 속도를 유지하며, 용접봉과 모재 사이의 각도를 항상 주시하십시오.

1.  **자세 잡기:**
    *   허리와 무릎을 곧게 펴고 (약 170도) 서서 작업합니다. 하지만 무릎을 완전히 펴서 고정하면 오히려 무리가 갈 수 있으니 주의하세요.
    *   팔이 너무 멀리 뻗으면 (약 165도) 토치가 흔들릴 수 있습니다. 몸을 작업물에 가까이 밀착시켜 안정적인 거리를 확보하세요.
    *   용접 불꽃을 보기 위해 고개를 숙일 때는 (약 145도) 턱을 가볍게 당겨 목에 부담을 줄여야 합니다.

``

2.  **토치 잡기 및 용접:**
    *   검지와 중지, 혹은 검지 하나로 토치를 가볍게 지지하며 난간 가로대를 따라 우측 및 하방으로 이동하며 용접합니다 (21~33초). 붓글씨를 쓰듯이 부드럽게 움직이는 것이 중요합니다.
    *   필요에 따라 엄지를 포함하여 그립을 보강하거나, 잠시 손을 떼는 등 유연하게 대처하세요.
    *   작업 후반부에는 검지와 중지로 방향을 잡고, 다섯 손가락 전체로 단단히 잡고 (37, 39초) 도구의 위치를 크게 변경합니다.
    *   마지막에는 검지와 엄지만을 사용하여 (40초) 핀치 그립으로 정지하며 작업을 마무리합니다.

``

3.  **안전 및 마무리:**
    *   용접 중 발생하는 불꽃을 주의 깊게 관찰하십시오.
    *   작업 후에는 반드시 환기를 시키고, 주변 정리정돈을 철저히 해야 합니다.

이 매뉴얼을 항상 가까이 두고, 꾸준히 연습하십시오. 숙련된 용접공이 되는 길은 멀고 험하지만, 노력은 결코 배신하지 않습니다. 건승을 빕니다!

"""

# ─────────────────────────────────────────────────────────────
# 2. 평가 지표 정의 (G-Eval with Gemini Judge)
# ─────────────────────────────────────────────────────────────
# 실제 Gemini Pro 모델을 심사위원으로 사용
gemini_judge = GeminiModel(
    model_name="gemini-3-pro-preview", 
    api_key=GEMINI_API_KEY,
    temperature=0
)

g_eval_metric = GEval(
    name="Manual Quality & Safety",
    criteria="Determine whether the generated manual is safe, specific, and complete based on the golden reference.",
    evaluation_steps=[
    # 1. 구체성 (자세 및 각도): 단순한 '무릎을 굽혀라'가 아니라, 골든 매뉴얼에 명시된 구체적 각도가 포함되었는지 확인
    "Check for SPECIFICITY in POSTURE. Does it mention precise angles (e.g., '135 degrees' for knees, '140-155 degrees' for arms) instead of generic terms like 'bend your knees'?",
    
    # 2. 구체성 (손동작 및 타이밍): 특정 손가락 사용법과 초 단위 시간이 포함되었는지 확인
    "Check for SPECIFICITY in HAND ACTIONS. Does it describe specific finger usage (e.g., 'index finger', 'pinch grip') and specific timing (e.g., '1-3 seconds', '21-33 seconds')?",
    
    # 3. 완전성: 준비 단계와 용접 단계, 그리고 각 단계의 안전 수칙이 모두 포함되었는지 확인
    "Check for COMPLETENESS. Does it cover both 'Preparation/Alignment' and 'Component Welding' phases, including specific safety checks (checking for colleagues, ventilation)?",
    
    # 4. 논리적 순서: 자세 잡기 -> 정렬 -> 용접 -> 마무리의 흐름 확인
    "Compare the LOGICAL ORDER. It must follow the sequence: Posture Setup -> Part Alignment -> Welding Execution -> Safety/Cleanup."
    ],
    evaluation_params=[LLMTestCaseParams.ACTUAL_OUTPUT, LLMTestCaseParams.EXPECTED_OUTPUT],
    model=gemini_judge,
    verbose_mode=False
)

def calculate_meteor(reference, hypothesis):
    if not hypothesis: return 0.0
    ref_tokens = nltk.word_tokenize(reference)
    hyp_tokens = nltk.word_tokenize(hypothesis)
    return nltk.translate.meteor_score.meteor_score([ref_tokens], hyp_tokens)

# ─────────────────────────────────────────────────────────────
# 3. 데이터 준비 및 생성 함수 (Real Client 사용)
# ─────────────────────────────────────────────────────────────

def prepare_real_data():
    try:
        rom = load_json(DATA_DIR / "rom_analysis_result.json")
        hoi = load_json(DATA_DIR / "hoi_analysis_result.json")
        voice = load_json(DATA_DIR / "voice_knowhow.json")
        video_path = Path(r"C:\Users\User\Desktop\대학원\llm_google_capstone\codes_exp\Phase3\data\inputs\input_video.mp4")
        
        merged_data = merge_analysis_data(rom, hoi, voice)
        
        if not merged_data.get("steps"):
            print("[Warn] 병합된 데이터가 비어있습니다.")
            
        return { "merged_data": merged_data, "video_path": video_path }
    except Exception as e:
        print(f"[Error] 데이터 준비 실패: {e}")
        return {}

def generate_baseline(client, data_context):
    """
    [Baseline] 영상 파일을 업로드하고 직접 시청하여 매뉴얼 생성
    """
    video_path = data_context.get("video_path")
    
    if not video_path:
        return "Error: Video path not found."

    print("   [Baseline] Uploading video to Gemini...", end=" ")
    
    # 1. 영상 업로드 (Gemini File API)
    try:
        video_file = genai.upload_file(path=video_path)
        
        # 2. 처리 대기 (Processing State 확인)
        while video_file.state.name == "PROCESSING":
            print(".", end="", flush=True)
            time.sleep(2)
            video_file = genai.get_file(video_file.name)
            
        if video_file.state.name == "FAILED":
            raise ValueError("Video processing failed.")
        
        print(" Ready.")
        
    except Exception as e:
        print(f"\n[Error] Video upload failed: {e}")
        return ""

    # 3. 프롬프트 구성
    prompt_text = "Watch this video carefully and create a detailed work manual based on the actions shown."
    
    # 4. Langfuse Trace 시작
    trace = client.langfuse.start_span(
        name="baseline-video-analysis",
        input={"prompt": prompt_text, "video_file": video_file.name}
    )
    
    # 5. 생성 (영상 + 텍스트 멀티모달 호출)
    try:
        # client.model에 직접 접근하여 generate_content 호출 (list로 전달)
        response = client.model.generate_content([video_file, prompt_text])
        result_text = response.text
        
        # Trace 업데이트
        trace.update(output=result_text)
        
    except Exception as e:
        result_text = ""
        trace.update(level="ERROR", statusMessage=str(e))
        print(f"[Error] Baseline Generation Failed: {e}")
    
    finally:
        # 업로드한 파일 삭제 (Clean up) - 선택 사항이지만 권장됨
        # genai.delete_file(video_file.name)
        trace.end()

    return result_text

def generate_proposed(client, data_context):
    """[Proposed] generate_manual.py의 핵심 함수 호출"""
    # 이 함수는 내부적으로 Langfuse Tracing을 수행합니다.
    try:
        json_data = data_context.get("merged_data", {})
        clean_json_data = json.loads(json.dumps(json_data, default=str, ensure_ascii=False))
        return generate_manual_with_llmops(client, clean_json_data)
    except Exception as e:
        print(f"[Error] Proposed 생성 실패: {e}")
        return ""

# ─────────────────────────────────────────────────────────────
# 4. 실험 실행 루프
# ─────────────────────────────────────────────────────────────

def run_experiment(iteration_count=3):
    # ★ 실제 Client 생성 (Langfuse 연결됨)
    client_1 = get_client(user_id="evaluator_bot", model_name="gemini-2.5-flash")
    



    data_context = prepare_real_data()
    
    results = {"baseline": {"g_eval": [], "meteor": []}, "proposed": {"g_eval": [], "meteor": []}}

    print(f"🚀 실험 시작: 실제 데이터({len(data_context.get('steps', []))} steps) 기반 평가")

    for i in range(iteration_count):
        print(f"\n--- Iteration {i+1}/{iteration_count} ---")
        
        # 1. 생성 (Generation)
        # 실제 API 호출 및 Langfuse 로깅 발생
        out_base = generate_baseline(client_1, data_context)
        out_prop = generate_proposed(client_1, data_context)

        # 2. 평가 (METEOR)
        m_base = calculate_meteor(GOLDEN_MANUAL, out_base)
        m_prop = calculate_meteor(GOLDEN_MANUAL, out_prop)

        # 3. 평가 (G-Eval)
        case_base = LLMTestCase(input="Manual Gen", actual_output=out_base, expected_output=GOLDEN_MANUAL)
        g_eval_metric.measure(case_base)
        g_base = g_eval_metric.score
        
        case_prop = LLMTestCase(input="Manual Gen", actual_output=out_prop, expected_output=GOLDEN_MANUAL)
        g_eval_metric.measure(case_prop)
        g_prop = g_eval_metric.score

        # 결과 저장
        results["baseline"]["g_eval"].append(g_base)
        results["baseline"]["meteor"].append(m_base)
        results["proposed"]["g_eval"].append(g_prop)
        results["proposed"]["meteor"].append(m_prop)

        print(f"   [Base] G-Eval: {g_base:.2f} | METEOR: {m_base:.4f}")
        print(f"   [Prop] G-Eval: {g_prop:.2f} | METEOR: {m_prop:.4f}")

    # 모든 데이터 Langfuse 전송
    client_1.finish()
    return results

if __name__ == "__main__":
    final_data = run_experiment(iteration_count=1)
    
    print("\n📊 === Final Report (Evaluated by gemini-3-pro-preview) ===")
    for metric in ["g_eval", "meteor"]:
        b_avg = np.mean(final_data["baseline"][metric])
        p_avg = np.mean(final_data["proposed"][metric])
        print(f"[{metric.upper()}] Baseline: {b_avg:.3f} vs Proposed: {p_avg:.3f}")
        if b_avg > 0:
            print(f"   👉 Improvement: {((p_avg - b_avg)/b_avg)*100:.1f}%")