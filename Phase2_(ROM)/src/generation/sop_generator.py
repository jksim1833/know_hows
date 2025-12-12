import os
import sys
import google.generativeai as genai
from dotenv import load_dotenv

# 환경 변수 로드 (.env 파일에서 API KEY 가져오기)
current_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.dirname(os.path.dirname(current_dir))
load_dotenv(os.path.join(project_root, '.env'))

class SOPGenerator:
    def __init__(self):
        api_key = os.getenv("GEMINI_API_KEY")
        if not api_key:
            raise ValueError("GEMINI_API_KEY not found in .env file")
        
        genai.configure(api_key=api_key)
        # 비용 효율적이고 빠른 처리를 위해 flash 모델 권장
        self.model = genai.GenerativeModel('gemini-3-pro-preview')

    def generate_description(self, phase_name, time_range, phase1_description, avg_angles):
        """
        Phase 1의 작업 정보와 Phase 2의 각도 데이터를 결합하여 SOP 문장을 생성합니다.
        """
        
        # 프롬프트 엔지니어링: (수정됨) 더 자연스럽고 지시적인 어조, 숫자 반올림 요청
        prompt = f"""
        당신은 산업 현장의 안전 및 품질 관리자이자 숙련된 SOP(표준작업절차) 작성 전문가입니다.
        제공된 '작업 상황(Context)'과 '신체 각도 데이터(Data)'를 종합하여, 작업자가 따라야 할 **구체적이고 행동 중심적인 작업 가이드**를 작성하세요.

        [분석 대상 작업]
        - 공정명: {phase_name}
        - 상황 설명: "{phase1_description}"
        - 작업 시간: {time_range}초

        [측정된 신체 데이터 (평균 각도)]
        *참고: 180도는 완전히 펴진 상태(Straight), 각도가 작을수록 굽혀진 상태(Bent)입니다.*
        - 목(Neck): {avg_angles.get('neck_angle', 'N/A'):.1f}도
        - 허리(Waist): {avg_angles.get('waist_angle', 'N/A'):.1f}도
        - 왼쪽 팔꿈치: {avg_angles.get('left_elbow_angle', 'N/A'):.1f}도
        - 오른쪽 팔꿈치: {avg_angles.get('right_elbow_angle', 'N/A'):.1f}도
        - 무릎(Knee): 약 {avg_angles.get('left_knee_angle', 'N/A'):.1f}도 (130도 미만이면 쪼그려 앉음, 150도 전후면 엉거주춤, 170도 이상이면 서서 작업)

        [작성 가이드라인 (매우 중요)]
        1. **어조:** "~합니다" 식의 관찰 보고가 아니라, **"~하십시오", "~유지하십시오", "~하는 것이 좋습니다"**와 같은 **작업 지시형(Instructional)** 어조를 사용하세요.
        2. **숫자 표현:** 소수점 단위의 기계적인 수치는 절대 쓰지 마세요. 
           - 나쁜 예: "무릎을 128.4도로 굽히고"
           - 좋은 예: "무릎을 충분히 굽혀(약 130도) 낮은 자세를 취하고"
           - 5도 단위로 반올림하여 대략적인 범위를 괄호 안에 참고용으로만 적으세요.
        3. **동작의 이유:** 왜 그런 자세를 취해야 하는지 안전이나 품질 관점에서 덧붙이세요. (예: 허리 부상 방지, 정밀한 용접 시야 확보 등)
        4. **분량:** 핵심만 간결하게 3문장 이내로 작성하세요.

        [출력 예시]
        용접 부위의 정밀한 확인을 위해 무릎을 충분히 굽혀(약 130도) 무게 중심을 낮추십시오. 허리는 무리하게 숙이지 말고 자연스러운 각도를 유지하며, 토치를 쥔 팔은 몸통에 밀착시켜 흔들림을 최소화해야 합니다. 장시간 작업 시 허리 부담을 줄이기 위해 주기적으로 스트레칭을 하는 것이 좋습니다.

        [SOP 가이드 작성]:
        """

        try:
            response = self.model.generate_content(prompt)
            return response.text.strip()
        except Exception as e:
            return f"SOP 생성 실패: {str(e)}"

# --- 테스트용 메인 블록 ---
if __name__ == "__main__":
    try:
        generator = SOPGenerator()
        
        # 가상의 테스트 데이터
        test_phase = "난간 구성품 용접"
        test_time = "21.0 ~ 40.0"
        
        # Phase 1에서 온 설명 데이터 추가
        test_phase1_desc = "작업자가 용접 안면 보호구를 착용하고 토치를 사용하여 스테인리스 난간 접합부를 용접한다."
        
        test_angles = {
            "neck_angle": 135.5,
            "waist_angle": 170.2,
            "left_elbow_angle": 95.0,
            "right_elbow_angle": 110.5,
            "left_knee_angle": 178.0
        }
        
        print("Gemini에게 요청 중...")
        # 인자 추가됨: test_phase1_desc
        result = generator.generate_description(test_phase, test_time, test_phase1_desc, test_angles)
        print("\n[생성된 SOP]:")
        print(result)
        
    except Exception as e:
        print(f"\n[Error]: {e}")