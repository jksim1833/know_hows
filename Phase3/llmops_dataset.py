import os
import json
import time
import glob
from pathlib import Path
from langfuse import Langfuse
from llmops_manager import get_client
import google.generativeai as genai
from dotenv import load_dotenv

load_dotenv()

# 평가용 심판 모델 설정 (성능 좋은 모델 권장)
JUDGE_MODEL_NAME = "gemini-3-pro-preview"
genai.configure(api_key=os.getenv("GEMINI_API_KEY"))

# ─────────────────────────────────────────────────────────────
# 1. 헬퍼 함수: 프롬프트 로드 및 평가 로직
# ─────────────────────────────────────────────────────────────

def load_new_prompt_template(prompty_path: str) -> dict:
    """
    .prompty 파일에서 시스템 프롬프트와 유저 템플릿을 분리하여 로드합니다.
    """
    try:
        with open(prompty_path, "r", encoding="utf-8") as f:
            content = f.read()
        
        if "user:" in content:
            parts = content.split("user:")
            system_part = parts[0].split("system:")[-1].strip()
            user_part = parts[1].strip()
            return {"system": system_part, "user": user_part}
        else:
            return {"system": "", "user": content}
    except Exception as e:
        print(f"[Error] 프롬프트 파일 로드 실패 ({prompty_path}): {e}")
        return None

def eval_structure_compliance(output_text: str, expected_sections: list) -> float:
    """[정량 평가] 출력물에 기대하는 섹션 헤더 포함 여부 검사 (0.00 ~ 1.00)"""
    if not output_text or not expected_sections:
        return 0.0
    
    hits = 0
    for sec in expected_sections:
        if f"# {sec}" in output_text or sec in output_text:
            hits += 1
            
    return hits / len(expected_sections)

def eval_llm_judge(input_text: str, output_text: str, ground_truth: str) -> tuple[float, str]:
    """[정성 평가] LLM-as-a-Judge: 정답지와 비교하여 정확도 평가"""
    judge_prompt = f"""
    You are an expert evaluator for industrial manuals.
    Compare the GENERATED OUTPUT with the GROUND TRUTH based on the INPUT context.

    [Input Data Context]: 
    {input_text[:1000]}... (truncated)

    [Ground Truth (Reference)]: 
    {ground_truth}

    [Generated Output]: 
    {output_text}

    Criteria:
    1. Accuracy: Does it cover all key steps mentioned in the ground truth?
    2. Tone: Is the tone consistent with the persona (friendly expert)?
    3. Clarity: Is it easy to understand for beginners?

    Output JSON only: {{"score": 0.00-1.00, "reason": "short explanation"}}
    """
    
    try:
        model = genai.GenerativeModel(JUDGE_MODEL_NAME)
        response = model.generate_content(judge_prompt)
        
        text = response.text.replace("```json", "").replace("```", "").strip()
        result = json.loads(text)
        return float(result.get("score", 0.0)), result.get("reason", "No reason provided")
    except Exception as e:
        print(f"[Judge Error] {e}")
        return 0.0, f"Error: {str(e)}"

# ─────────────────────────────────────────────────────────────
# 2. 데이터셋 실험 실행기 (Experiment Runner)
# ─────────────────────────────────────────────────────────────

def run_dataset_experiment(
    dataset_name: str,
    run_name: str,
    prompty_path: str = None,
    user_id: str = "experiment_bot"
):
    """
    Langfuse Dataset을 불러와 특정 프롬프트로 실험을 수행합니다.
    """
    langfuse = Langfuse()
    ops_client = get_client(user_id=user_id, model_name="gemini-2.5-flash") 

    try:
        dataset = langfuse.get_dataset(dataset_name)
    except Exception:
        print(f"[Error] 데이터셋 '{dataset_name}'을 찾을 수 없습니다.")
        return

    prompt_template = None
    if prompty_path:
        prompt_template = load_new_prompt_template(prompty_path)
        if not prompt_template:
            return # 파일 로드 실패 시 중단

    print(f"🚀 실험 '{run_name}' 시작 (Dataset: {dataset_name}, Items: {len(dataset.items)})")
    print(f"   📄 적용 프롬프트: {prompty_path}")

    for item in dataset.items:
        with item.run(run_name=run_name) as trace:
            # 메타데이터 업데이트
            trace.update(metadata={
                "model": ops_client.model_name, 
                "prompt_source": os.path.basename(prompty_path) if prompty_path else "default"
            })
            
            # --- A. 프롬프트 구성 ---
            input_data = item.input
            if isinstance(input_data, str):
                try:
                    input_data_json = json.loads(input_data)
                except:
                    input_data_json = input_data
            else:
                input_data_json = input_data

            final_prompt = ""
            if prompt_template:
                system_text = prompt_template["system"]
                user_text = prompt_template["user"].replace(
                    "{{merged_data}}", 
                    json.dumps(input_data_json, ensure_ascii=False, indent=2)
                )
                final_prompt = f"{system_text}\n\n[USER]\n{user_text}"
            else:
                final_prompt = str(item.input)

            # --- B. 생성 실행 ---
            start_time = time.time()
            output = ops_client._call_gemini(final_prompt, parent_trace=trace)
            trace.update(output=output)
            
            # --- C. 평가 ---
            # 1. 정량 평가
            expected_sections = []
            if isinstance(item.expected_output, dict):
                expected_sections = item.expected_output.get("sections", [])
            
            if expected_sections:
                struct_score = eval_structure_compliance(output, expected_sections)
                trace.score(
                    name="structure_compliance",
                    value=struct_score,
                    comment=f"Checked sections: {expected_sections}"
                )
            else:
                struct_score = 0.0

            # 2. 정성 평가
            ground_truth_text = str(item.expected_output)
            judge_score, judge_reason = eval_llm_judge(
                json.dumps(input_data_json, ensure_ascii=False), 
                output, 
                ground_truth_text
            )
            
            trace.score(
                name="factuality",
                value=judge_score,
                comment=f"Judge: {judge_reason}"
            )
            
            print(f"  - Item Finished: Struct={struct_score:.2f}, Judge={judge_score:.2f}")

    langfuse.flush()
    print(f"✅ 실험 '{run_name}' 완료.\n")

# ─────────────────────────────────────────────────────────────
# [수정됨] 실행부: 모든 Prompty 파일에 대해 반복 실행
# ─────────────────────────────────────────────────────────────
if __name__ == "__main__":
    # 1. 설정
    BASE_DIR = Path(__file__).resolve().parent
    DATASET_NAME = "know-hows" 
    PROMPTS_DIR = BASE_DIR / "prompts" # prompty 파일들이 있는 폴더
    
    # 2. 프롬프트 파일 목록 가져오기
    # prompts 폴더 내의 모든 .prompty 파일 검색
    prompty_files = glob.glob(os.path.join(PROMPTS_DIR, "*.prompty"))
    
    if not prompty_files:
        print(f"[Warn] '{PROMPTS_DIR}' 폴더에 .prompty 파일이 없습니다.")
    else:
        print(f"🔎 발견된 프롬프트 파일: {len(prompty_files)}개")
        
        # 3. 각 프롬프트 파일별로 실험 실행
        for p_path in prompty_files:
            # 실험 이름 생성 (파일명 + 타임스탬프)
            file_name = Path(p_path).stem # 확장자 제외한 파일명 (예: manual_v2_safety)
            run_name = f"exp-{file_name}-{int(time.time())}"
            
            print(f"==================================================")
            print(f"▶️  실험 시작: {file_name}")
            print(f"==================================================")
            
            run_dataset_experiment(DATASET_NAME, run_name, p_path)
            
            # API Rate Limit 방지용 딜레이 (선택사항)
            time.sleep(2)