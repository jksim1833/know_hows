# check_models.py
import google.generativeai as genai
import os

api_key = os.environ.get("GEMINI_API_KEY")
if not api_key:
    print("API 키가 없습니다! 터미널에 $env:GEMINI_API_KEY 설정을 먼저 해주세요.")
else:
    genai.configure(api_key=api_key)
    print("--- 사용 가능한 모델 목록 ---")
    try:
        for m in genai.list_models():
            if 'generateContent' in m.supported_generation_methods:
                print(m.name)
    except Exception as e:
        print(f"에러 발생: {e}")
        print("해결책: pip install --upgrade google-generativeai 명령어로 라이브러리를 업데이트하세요.")