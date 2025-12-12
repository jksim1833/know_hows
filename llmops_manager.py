import os
import google.generativeai as genai
from dotenv import load_dotenv

# [중요] Langfuse 클래스 가져오기
from langfuse import Langfuse

load_dotenv()

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
if not GEMINI_API_KEY:
    raise ValueError("GEMINI_API_KEY가 설정되지 않았습니다.")

genai.configure(api_key=GEMINI_API_KEY)

class LLMOpsClient:
    def __init__(self, user_id: str = "anonymous", model_name: str = "gemini-1.5-flash"):
        self.user_id = user_id
        self.model_name = model_name
        self.model = genai.GenerativeModel(model_name)
        
        # Langfuse 클라이언트 생성 (환경변수 사용)
        self.langfuse = Langfuse()

    def _call_gemini(self, prompt: str, parent_trace=None) -> str:
        """
        Gemini 호출 및 Generation 기록
        """
        # generation() -> start_generation()
        generation = parent_trace.start_generation(
            name="gemini-generation",
            model=self.model_name,
            modelParameters={"temperature": 0.2},
            input=prompt
        )
        
        try:
            response = self.model.generate_content(prompt)
            result_text = response.text
            
            # 결과 기록 및 종료
            generation.end(output=result_text)
            return result_text
            
        except Exception as e:
            # 에러 기록
            generation.end(level="ERROR", statusMessage=str(e))
            raise e

    def run_analysis(self, video_prompt: str, ground_truth: str = None) -> str:
        """
        [팀원 호출용 함수]
        Trace 생성 -> Gemini 실행 -> 결과 반환
        """
        # [수정됨] start_span에서 user_id 인자를 제거하고 metadata로 이동시켰습니다.
        trace = self.langfuse.start_span(
            name="industrial-video-analysis",
            metadata={
                "user_id": self.user_id, # <--- user_id 위치 변경
                "tags": ["production", "video-v1"], 
                "ground_truth": ground_truth
            },
            input={
                "video_prompt": video_prompt
            }
        )

        try:
            # Gemini 호출 (Trace 객체를 넘겨줘서 하위로 묶음)
            result = self._call_gemini(video_prompt, parent_trace=trace)
            
            # Trace 출력값 업데이트 및 종료
            trace.end(output=result)
            return result
            
        except Exception as e:
            trace.end(level="ERROR", statusMessage=str(e))
            raise e

    def finish(self):
        """
        [필수] 프로그램 종료 전 호출
        """
        print("[LLMOps] Langfuse 데이터 전송 중...")
        self.langfuse.flush()
        print("[LLMOps] 전송 완료.")

def get_client(user_id: str):
    return LLMOpsClient(user_id=user_id)