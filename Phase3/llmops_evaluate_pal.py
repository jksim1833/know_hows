import os
import json
import time
import csv
import numpy as np
import nltk
import threading  # <--- [추가 1] Lock을 위해 필요
from pathlib import Path
from dotenv import load_dotenv
import google.generativeai as genai
from concurrent.futures import ThreadPoolExecutor, as_completed
from nltk.corpus import wordnet

# [설정] 동시 실행 개수 (API Rate Limit 고려하여 100개는 많을 수 있음. 에러 지속 시 20 정도로 조절 권장)
MAX_WORKERS = 10 

# [중요] DeepEval 타임아웃 해결
os.environ["DEEPEVAL_PER_ATTEMPT_TIMEOUT_SECONDS_OVERRIDE"] = "1000"

# DeepEval Imports
from deepeval.metrics import GEval
from deepeval.test_case import LLMTestCase, LLMTestCaseParams
from deepeval.models import GeminiModel 

# 기존 모듈 Imports
from llmops_manager import get_client
from generate_manual import (
    load_json, 
    merge_analysis_data, 
    generate_manual_with_llmops,
    DATA_DIR, 
    PROMPTY_PATH
)

load_dotenv()

# NLTK 설정
def initialize_nltk():
    print("[Info] NLTK 데이터 확인 및 초기화 중...", end=" ")
    resources = ['wordnet', 'omw-1.4', 'punkt']
    for res in resources:
        try:
            nltk.data.find(f'corpora/{res}' if res != 'punkt' else f'tokenizers/{res}')
        except LookupError:
            nltk.download(res, quiet=True)
    
    try:
        wordnet.ensure_loaded()
        # [핵심] 실제 함수를 한번 돌려서 Lazy Loader를 전부 깨워야 함
        nltk.translate.meteor_score.meteor_score([['hello']], ['hello'])
        print("완료! (METEOR 준비됨)")
    except Exception as e:
        print(f"\n[Warning] NLTK 초기화 중 오류: {e}")

# API Key 확인
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
if not GEMINI_API_KEY:
    raise ValueError("GEMINI_API_KEY 환경변수가 설정되지 않았습니다.")

genai.configure(api_key=GEMINI_API_KEY)

# ─────────────────────────────────────────────────────────────
# 1. Golden Reference (정답 데이터)
# ─────────────────────────────────────────────────────────────
GOLDEN_MANUAL = """
# [장인의 마스터 가이드] 스테인리스 난간 프레임 용접 실전 매뉴얼

용접은 단순히 쇠붙이를 붙이는 기술이 아니라, 안전과 품질을 담보하는 중요한 작업입니다. 30년 제 경험을 바탕으로, 스테인리스 난간 프레임 용접 작업을 처음 접하는 분들도 쉽게 따라 할 수 있도록 핵심만 담았습니다. 이 매뉴얼만 잘 숙지하면 현장에서 바로 적용 가능할 겁니다.

## 1단계: 용접 준비 및 부품 정렬

> 💡 **장인의 꿀팁:** 용접의 시작은 준비입니다. 삐뚤어진 재료는 아무리 용접을 잘해도 결과가 좋지 않습니다.

1.  **자세 잡기:**
    * 무릎을 충분히 굽혀 (약 135도) 몸의 중심을 낮추세요. 투명 의자에 앉은 듯한 느낌으로 자세를 잡으면 안정적입니다.
    * 허리와 목도 시야 확보를 위해 자연스럽게 굽히세요 (약 135~140도). 책을 읽을 때처럼 편안한 각도를 유지하는 게 중요합니다.
    * 양팔은 자연스럽게 뻗어 (약 140~155도) 프레임의 위치를 파악합니다.

``

2.  **프레임 정렬:**
    * 처음에는 다섯 손가락 전체로 부품을 단단히 잡고 위치를 잡습니다.
    * 그 다음, 검지 손가락 끝으로 살짝 눌러 (1~3초) 세밀하게 정렬 상태를 확인하세요. 마치 고급 만년필로 글씨를 쓰기 전에 펜촉을 확인하는 것처럼 집중해야 합니다.
    * 필요하다면 손 전체로 다시 잡고 위치를 조정합니다.
    * 검지 하나만 사용하여 도구를 좌우, 상하로 부드럽게 움직여 용접 포인트를 꼼꼼히 점검합니다 (5~13초).
    * 마지막으로, 엄지와 검지, 혹은 중지까지 사용하여 (14~20초) 아주 작은 부분까지 정밀하게 조정하며 준비를 마칩니다.

``

3.  **안전 확인:**
    * 작업 공간에 동료가 있는지 항상 확인하세요. 주변을 살피는 것은 용접 실력만큼 중요한 습관입니다.

## 2단계: 난간 구성품 용접

> 💡 **장인의 꿀팁:** 용접봉의 각도와 속도가 용접 품질을 좌우합니다. 일정한 속도를 유지하며, 용접봉과 모재 사이의 각도를 항상 주시하십시오.

1.  **자세 잡기:**
    * 허리와 무릎을 곧게 펴고 (약 170도) 서서 작업합니다. 하지만 무릎을 완전히 펴서 고정하면 오히려 무리가 갈 수 있으니 주의하세요.
    * 팔이 너무 멀리 뻗으면 (약 165도) 토치가 흔들릴 수 있습니다. 몸을 작업물에 가까이 밀착시켜 안정적인 거리를 확보하세요.
    * 용접 불꽃을 보기 위해 고개를 숙일 때는 (약 145도) 턱을 가볍게 당겨 목에 부담을 줄여야 합니다.

``

2.  **토치 잡기 및 용접:**
    * 검지와 중지, 혹은 검지 하나로 토치를 가볍게 지지하며 난간 가로대를 따라 우측 및 하방으로 이동하며 용접합니다 (21~33초). 붓글씨를 쓰듯이 부드럽게 움직이는 것이 중요합니다.
    * 필요에 따라 엄지를 포함하여 그립을 보강하거나, 잠시 손을 떼는 등 유연하게 대처하세요.
    * 작업 후반부에는 검지와 중지로 방향을 잡고, 다섯 손가락 전체로 단단히 잡고 (37, 39초) 도구의 위치를 크게 변경합니다.
    * 마지막에는 검지와 엄지만을 사용하여 (40초) 핀치 그립으로 정지하며 작업을 마무리합니다.

``

3.  **안전 및 마무리:**
    * 용접 중 발생하는 불꽃을 주의 깊게 관찰하십시오.
    * 작업 후에는 반드시 환기를 시키고, 주변 정리정돈을 철저히 해야 합니다.

이 매뉴얼을 항상 가까이 두고, 꾸준히 연습하십시오. 숙련된 용접공이 되는 길은 멀고 험하지만, 노력은 결코 배신하지 않습니다. 건승을 빕니다!
"""

# ─────────────────────────────────────────────────────────────
# 2. 평가 지표 정의
# ─────────────────────────────────────────────────────────────
gemini_judge = GeminiModel(
    model_name="gemini-2.5-pro", 
    api_key=GEMINI_API_KEY,
    temperature=0
)

g_eval_metric = GEval(
    name="Expert Know-how & Precision", # 이름을 '전문가 노하우 및 정밀도'로 변경
    # 기준을 "전문가의 뉘앙스와 디테일이 얼마나 포함되었는지"로 변경
    criteria="Evaluate how well the generated manual captures the expert's specific know-hows (posture angles, finger details, timing) and safety mindset compared to the golden reference. Focus on information density and instructional clarity.",
    
    evaluation_steps=[
            # 1. 자세의 구체성 (숫자가 없어도 상세한 묘사가 있으면 점수 부여)
            "Analyze the POSTURE description. Does it describe body angles (e.g., 135 degrees) OR provide detailed descriptive cues (e.g., 'lower body center', 'bend knees sufficiently')? Rate high if specific angles or clear body alignments are present.",
            
            # 2. 손동작의 디테일 (손가락 사용법 여부)
            "Analyze the HAND/FINGER actions. Does it mention which specific fingers (index, thumb, etc.) to use for gripping or guiding? Does it describe the 'feel' of the action (e.g., 'lightly press', 'like a fountain pen')?",
            
            # 3. 정량적 정보 포함 여부 (시간, 각도 등)
            "Check for QUANTITATIVE DETAILS. Does the manual attempt to provide specific timings (seconds) or angles? Even if not identical to the reference, the presence of specific metrics should be rewarded over vague terms.",
            
            # 4. 안전 및 전문가 팁 (Context)
            "Check for SAFETY & EXPERT TIPS. Does it include safety warnings (checking surroundings, ventilation) and expert advice (posture importance)?",
            
            # 5. 전체적인 흐름 (Logical Flow)
            "Assess the LOGICAL FLOW. Does it follow the sequence: Preparation -> Alignment -> Welding -> Finishing? Is it easy for a beginner to follow?"
        ],
    evaluation_params=[LLMTestCaseParams.ACTUAL_OUTPUT, LLMTestCaseParams.EXPECTED_OUTPUT],
    model=gemini_judge,
    verbose_mode=False,
    async_mode=False
)

def calculate_meteor(reference, hypothesis):
    if not hypothesis: return 0.0
    # 토큰화 예외 처리
    try:
        ref_tokens = nltk.word_tokenize(reference)
        hyp_tokens = nltk.word_tokenize(hypothesis)
        return nltk.translate.meteor_score.meteor_score([ref_tokens], hyp_tokens)
    except Exception as e:
        print(f"[METEOR Error] {e}")
        return 0.0

# ─────────────────────────────────────────────────────────────
# 3. 데이터 준비 및 생성 함수 (최적화됨)
# ─────────────────────────────────────────────────────────────

def upload_video_once():
    """실험 시작 전 영상을 딱 한 번만 업로드하고 객체를 재사용"""
    # 경로 확인 (r string 사용 권장)
    video_path = Path(r"C:\Users\User\Desktop\대학원\llm_google_capstone\codes_exp\Phase3\data\inputs\input_video.mp4")
    
    if not video_path.exists():
        print(f"\n[Error] ❌ 영상 파일이 존재하지 않습니다: {video_path}")
        print("경로를 다시 확인해주세요.")
        return None

    # flush=True를 추가하여 "업로드 중..." 메시지가 즉시 보이게 함
    print(f"🎥 [Setup] 영상 업로드 시작: {video_path.name} ...", end=" ", flush=True)
    
    try:
        # 파일 업로드 (네트워크 상태에 따라 시간 소요)
        video_file = genai.upload_file(path=str(video_path))
        
        # 처리 대기
        wait_count = 0
        while video_file.state.name == "PROCESSING":
            print(".", end="", flush=True) # 진행상황 표시
            time.sleep(2)
            video_file = genai.get_file(video_file.name)
            wait_count += 1
            if wait_count > 60: # 2분(120초) 이상 걸리면 타임아웃 경고
                print("\n[Warning] 영상 처리 시간이 너무 오래 걸립니다. 파일 크기를 확인하세요.")
            
        if video_file.state.name == "FAILED":
            raise ValueError(f"Video processing failed. State: {video_file.state.name}")
        
        print(" ✅ 완료! (객체 재사용)")
        return video_file

    except Exception as e:
        print(f"\n[Error] ❌ Upload Failed: {e}")
        return None

def prepare_data_context(video_file_obj):
    try:
        rom = load_json(DATA_DIR / "rom_analysis_result.json")
        hoi = load_json(DATA_DIR / "hoi_analysis_result.json")
        voice = load_json(DATA_DIR / "voice_knowhow.json")
        merged_data = merge_analysis_data(rom, hoi, voice)
        
        return {
            "merged_data": merged_data,
            "video_file_obj": video_file_obj # 업로드된 객체 전달
        }
    except Exception as e:
        return {}

def generate_baseline(client, data_context):
    """[Baseline] 미리 업로드된 영상 객체를 사용하여 생성"""
    video_file = data_context.get("video_file_obj")
    if not video_file: return "Error: No video file."

    prompt_text = "Watch this video carefully and create a detailed work manual based on the actions shown."
    
    trace = client.langfuse.start_span(
        name="baseline-video-analysis",
        input={"prompt": prompt_text, "video_uri": video_file.uri}
    )
    
    try:
        # 업로드 과정 생략하고 바로 생성 -> 속도 대폭 향상
        response = client.model.generate_content([video_file, prompt_text])
        result_text = response.text
        trace.update(output=result_text)
    except Exception as e:
        result_text = ""
        trace.update(level="ERROR", statusMessage=str(e))
    finally:
        trace.end()

    return result_text

def generate_proposed(client, data_context):
    """[Proposed] JSON 데이터 사용"""
    try:
        json_data = data_context.get("merged_data", {})
        clean_json_data = json.loads(json.dumps(json_data, default=str, ensure_ascii=False))
        return generate_manual_with_llmops(client, clean_json_data)
    except Exception:
        return ""

# ─────────────────────────────────────────────────────────────
# 4. 병렬 실험 실행기 (CSV 저장 기능 추가)
# ─────────────────────────────────────────────────────────────
csv_lock = threading.Lock()
def process_single_iteration(idx, data_context):
    """하나의 실험(Iter)을 수행하는 작업자 함수"""
    try:
        client = get_client(user_id=f"evaluator_bot_{idx}", model_name="gemini-2.5-flash")
        
        # 1. 생성 시간 측정
        gen_start = time.time()
        out_base = generate_baseline(client, data_context)
        out_prop = generate_proposed(client, data_context)
        gen_time = time.time() - gen_start
        
        # 2. 평가 시간 측정
        eval_start = time.time()
        m_base = calculate_meteor(GOLDEN_MANUAL, out_base)
        m_prop = calculate_meteor(GOLDEN_MANUAL, out_prop)

        # 3. 평가 (G-Eval) 및 근거 캡처
        g_base, g_prop = 0.0, 0.0
        r_base, r_prop = "", "" # Reasoning 변수 추가
        
        try:
            case_base = LLMTestCase(input="Gen", actual_output=out_base, expected_output=GOLDEN_MANUAL)
            g_eval_metric.measure(case_base)
            g_base = g_eval_metric.score
            r_base = g_eval_metric.reason # LLM Judge의 근거 캡처
        except Exception: 
            g_base = 0.0
        
        try:
            case_prop = LLMTestCase(input="Gen", actual_output=out_prop, expected_output=GOLDEN_MANUAL)
            g_eval_metric.measure(case_prop)
            g_prop = g_eval_metric.score
            r_prop = g_eval_metric.reason # LLM Judge의 근거 캡처
        except Exception:
            g_prop = 0.0
        
        eval_time = time.time() - eval_start
        
        client.finish()
        
        return {
            "idx": idx,
            "base": {"g": g_base, "m": m_base},
            "prop": {"g": g_prop, "m": m_prop},
            "generation_time": gen_time, 
            "evaluation_time": eval_time,
            "g_base_reasoning": r_base, # 반환 값에 추가
            "g_prop_reasoning": r_prop, # 반환 값에 추가
            "status": "success"
        }
    except Exception as e:
        return {
            "idx": idx,
            "error": str(e),
            "generation_time": 0.0,
            "evaluation_time": 0.0,
            "g_base_reasoning": "",
            "g_prop_reasoning": "",
            "status": "fail"
        }

def run_parallel_experiment(total_iterations=3000):
    # 1. 공통 자원 준비
    video_file = upload_video_once()
    if not video_file: return {}
    
    data_context = prepare_data_context(video_file)
    
    timestamp = time.strftime("%Y%m%d_%H%M%S")
    csv_filename = f"experiment_results_{timestamp}.csv"
    
    results = {"baseline": {"g_eval": [], "meteor": []}, "proposed": {"g_eval": [], "meteor": []}}
    
    print(f"\n🚀 병렬 실험 시작: {total_iterations}회 (Max Workers: {MAX_WORKERS})")
    print(f"💾 결과는 '{csv_filename}'에 실시간 저장됩니다.\n")
    
    with open(csv_filename, mode='w', newline='', encoding='utf-8') as csv_file:
        writer = csv.writer(csv_file)
        # ✅ CSV 헤더 수정: 시간 및 Reasoning 항목 포함
        writer.writerow([
            "Iteration", "Baseline_G_Eval", "Baseline_METEOR", "Proposed_G_Eval", "Proposed_METEOR", 
            "Gen_Time_Sec", "Eval_Time_Sec", "Status", "G_Base_Reasoning", "G_Prop_Reasoning"
        ])
        
        with ThreadPoolExecutor(max_workers=MAX_WORKERS) as executor:
            futures = [executor.submit(process_single_iteration, i+1, data_context) for i in range(total_iterations)]
            
            for future in as_completed(futures):
                res = future.result()
                idx = res['idx']
                
                # ✅ FIX: 'row' 변수를 조건문 전에 초기화
                row = [idx] 
                
                if res['status'] == 'success':
                    # 메모리에 결과 수집 (기존 로직 유지)
                    results["baseline"]["g_eval"].append(res['base']['g'])
                    results["baseline"]["meteor"].append(res['base']['m'])
                    results["proposed"]["g_eval"].append(res['prop']['g'])
                    results["proposed"]["meteor"].append(res['prop']['m'])
                    
                    # 성공 데이터 행 구성
                    row.extend([
                        f"{res['base']['g']:.4f}", 
                        f"{res['base']['m']:.4f}", 
                        f"{res['prop']['g']:.4f}", 
                        f"{res['prop']['m']:.4f}",
                        f"{res['generation_time']:.3f}",
                        f"{res['evaluation_time']:.3f}",
                        "Success",
                        res['g_base_reasoning'], 
                        res['g_prop_reasoning'] 
                    ])
                    print(f"   ✅ Iter {idx} 완료 | Base(G:{res['base']['g']:.2f}) vs Prop(G:{res['prop']['g']:.2f})")
                
                else:
                    # 실패 데이터 행 구성 (헤더에 맞게 10개 항목 모두 채움)
                    row.extend([
                        0, 0, 0, 0,  # Scores 
                        f"{res.get('generation_time', 0.0):.3f}", 
                        f"{res.get('evaluation_time', 0.0):.3f}", # Times
                        f"Fail: {res.get('error', 'Unknown')}", # Status
                        "", "" # Reasoning
                    ])
                    print(f"   ❌ Iter {idx} 실패: {res.get('error')}")

                # [수정 4] Thread-safe CSV 쓰기
                with csv_lock:
                    writer.writerow(row)
                    csv_file.flush()

    return results

if __name__ == "__main__":
    start_time = time.time()
    
    # 여기서 NLTK Warm-up이 확실히 되었는지 확인하고 시작
    initialize_nltk() 
    
    final_data = run_parallel_experiment(total_iterations=3000)
    
    elapsed = time.time() - start_time
    print(f"\n⏱️ 총 소요 시간: {elapsed:.2f}초")
    
    # 결과 출력 로직 (동일)
    if final_data and final_data["baseline"]["g_eval"]:
        print("\n📊 === Final Report ===")
        for metric in ["g_eval", "meteor"]:
            b_avg = np.mean(final_data["baseline"][metric])
            p_avg = np.mean(final_data["proposed"][metric])
            b_std = np.std(final_data["baseline"][metric])
            p_std = np.std(final_data["proposed"][metric])
            
            print(f"[{metric.upper()}] Base: {b_avg:.3f}(±{b_std:.3f}) vs Prop: {p_avg:.3f}(±{p_std:.3f})")