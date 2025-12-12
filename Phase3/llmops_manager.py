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
    def __init__(self, user_id: str = "anonymous", model_name: str = "gemini-2.0-flash-001"):
        self.user_id = user_id
        self.model_name = model_name
        self.model = genai.GenerativeModel(model_name)
        
        # Langfuse 클라이언트 생성
        self.langfuse = Langfuse()

    def _call_gemini(self, prompt: str, parent_trace=None) -> str:
        """
        Gemini 호출 및 Generation 기록 (Token Usage 포함)
        """
        # 1. Generation 시작
        generation = parent_trace.start_generation(
            name="gemini-generation",
            model=self.model_name,
            model_parameters={"temperature": 0.7}, 
            input=prompt
        )
        
        try:
            # 2. Gemini API 호출
            response = self.model.generate_content(prompt)
            result_text = response.text
            
            # 3. [핵심] 토큰 사용량 추출 (이 부분이 있어야 Usage가 뜹니다!)
            usage = None
            if hasattr(response, 'usage_metadata') and response.usage_metadata:
                usage = {
                    "input": response.usage_metadata.prompt_token_count,
                    "output": response.usage_metadata.candidates_token_count,
                    "total": response.usage_metadata.total_token_count,
                    "unit": "TOKENS"
                }

            # 4. 결과 기록 (usage 정보 포함)
            generation.update(
                output=result_text,
                usage_details={
                    "input": response.usage_metadata.prompt_token_count,
                    "output": response.usage_metadata.candidates_token_count,
                    "cache_read_input_tokens":  response.usage_metadata.total_token_count,
                    # "total": int,  # if not set, it is derived from input + cache_read_input_tokens + output
                },
            )
            generation.end()
            
            return result_text
            
        except Exception as e:
            # 에러 기록
            generation.update(level="ERROR", statusMessage=str(e))
            generation.end()
            raise e

    def run_analysis(self, video_prompt: str, ground_truth: str = None) -> str:
        """
        [팀원 호출용 함수]
        Trace 생성 -> Gemini 실행 -> 결과 반환
        """
        # Root Span 생성
        trace = self.langfuse.start_span(
            name="industrial-video-analysis",
            metadata={
                "user_id": self.user_id,
                "tags": ["production", "video-v1"], 
                "ground_truth": ground_truth
            },
            input={
                "video_prompt": video_prompt
            }
        )

        try:
            # Gemini 호출
            result = self._call_gemini(video_prompt, parent_trace=trace)
            
            # Trace 종료 처리
            trace.update(output=result)
            trace.end()
            return result
            
        except Exception as e:
            # 에러 처리
            trace.update(level="ERROR", statusMessage=str(e))
            trace.end()
            raise e

    def finish(self):
        """
        [필수] 프로그램 종료 전 호출
        """
        print("[LLMOps] Langfuse 데이터 전송 중...")
        self.langfuse.flush()
        print("[LLMOps] 전송 완료.")

# 클라이언트 생성 함수
def get_client(user_id: str, model_name: str = "gemini-2.0-flash-001"):
    return LLMOpsClient(user_id=user_id, model_name=model_name)