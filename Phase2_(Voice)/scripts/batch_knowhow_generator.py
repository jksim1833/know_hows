import os
import json
import glob
from typing import Dict, Any, Optional
import google.generativeai as genai

# ─────────────────────────────────────────────────────────────
# 1. 설정 (Configuration)
# ─────────────────────────────────────────────────────────────
API_KEY = os.environ.get("GEMINI_API_KEY")
MODEL_NAME = "gemini-2.5-flash"
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))

# [경로 설정]
INPUT_DIR = os.path.join(PROJECT_ROOT, '..', 'data', 'input_raw_analysis')
OUTPUT_DIR = os.path.join(PROJECT_ROOT, '..', 'data', 'output_voice_manuals')

# ─────────────────────────────────────────────────────────────
# 2. 핵심 로직: Gemini 호출 (음성 노하우 생성)
# ─────────────────────────────────────────────────────────────
def refine_json_for_file(input_data: Dict[str, Any], model_name: str) -> Optional[Dict[str, Any]]:
    if not API_KEY:
        print("[Error] API Key가 설정되지 않았습니다.")
        return None

    genai.configure(api_key=API_KEY)
    
    # 💡 [프롬프트 수정] : 분석 텍스트를 보고 -> 장인의 육성(Voice)으로 변환
    system_prompt = """
    당신은 40년 경력 장인의 작업 과정을 기록하는 '구술 노하우 기록가'입니다.
    제공된 JSON 데이터는 영상 분석 결과입니다. 당신의 임무는 각 `segment_id` 별로 **장인이 현장에서 직접 말했을 법한 '음성 노하우'**를 복원하여 채워 넣는 것입니다.

    **[작성 원칙]**
    1. **Voice Log (transcript):** - `description`(상황 설명)을 보고, 그 순간 장인이 제자에게 건네는 조언을 상상하여 적으십시오.
       - 말투는 현장감 있게 구어체/하오체를 사용하십시오. (예: "이때 손목을 너무 꺾으면 안 돼.", "소리를 잘 들어보게.")
       - 단순히 동작을 설명하는 게 아니라, **"왜 그렇게 해야 하는지"** 노하우를 담으십시오.
    
    2. **Know-how Extraction:**
       - 장인의 말 속에 담긴 핵심 기술 2~3가지를 단어 형태로 요약하십시오.
       - 초보자가 주의해야 할 안전/품질 포인트(`caution`)를 추가하십시오.

    **[출력 형식]**
    - 입력된 JSON 구조를 그대로 유지하십시오.
    - 오직 **순수한 JSON 문자열**만 출력하십시오. (Markdown ```json 태그 포함 가능)
    """

    user_prompt = f"""
    다음 분석 데이터의 빈 칸(`voice_log`, `knowhow_extraction`)을 `segment_id`에 맞춰 채워주세요:

    {json.dumps(input_data, ensure_ascii=False, indent=2)}
    """
    
    print(f"  -> 장인의 음성 복원 중... ({model_name})")
    try:
        model = genai.GenerativeModel(model_name)
        response = model.generate_content([system_prompt, user_prompt])
        
        # 텍스트 전처리: Markdown 코드 블록 제거
        text = response.text.strip()
        if text.startswith("```"):
            text = text.split("\n", 1)[1]
            if text.endswith("```"):
                text = text.rsplit("\n", 1)[0]
        
        return json.loads(text) 
        
    except Exception as e:
        print(f"[Gemini Error] 처리 실패: {e}")
        return None

# ─────────────────────────────────────────────────────────────
# 3. 배치 처리 메인 함수
# ─────────────────────────────────────────────────────────────
def main():
    os.makedirs(INPUT_DIR, exist_ok=True)
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    analysis_files = glob.glob(os.path.join(INPUT_DIR, '*.json'))

    if not analysis_files:
        print(f"[Warn] 입력 폴더({INPUT_DIR})에 JSON 파일이 없습니다.")
        return

    print(f"\n[START] 총 {len(analysis_files)}개의 파일을 처리합니다.")
    print("-" * 50)

    for input_filepath in analysis_files:
        filename = os.path.basename(input_filepath)
        
        # 출력 파일명: 원본_voice_refined.json
        base_name = filename.rsplit('.', 1)[0].replace('_analysis', '')
        output_filename = base_name + '_voice_refined.json'
        output_filepath = os.path.join(OUTPUT_DIR, output_filename)
        
        print(f"| 파일 처리: {filename}")

        try:
            with open(input_filepath, 'r', encoding='utf-8') as f:
                input_data = json.load(f)
            
            refined_data = refine_json_for_file(input_data, MODEL_NAME)

            if refined_data:
                with open(output_filepath, 'w', encoding='utf-8') as f:
                    json.dump(refined_data, f, indent=2, ensure_ascii=False)
                print(f"| -> 저장 완료: {output_filename}")
            else:
                print(f"| [FAIL] 결과 없음: {filename}")
            
        except json.JSONDecodeError:
            print(f"| [ERROR] JSON 형식이 잘못되었습니다: {filename}")
        except Exception as e:
            print(f"| [FATAL] 알 수 없는 오류: {str(e)}")

    print("-" * 50)
    print("[END] 모든 작업이 완료되었습니다.")

if __name__ == "__main__":
    main()