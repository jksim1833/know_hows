import json
import os
import sys

# ─────────────────────────────
# 1. 경로 및 설정
# ─────────────────────────────
CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(CURRENT_DIR)

# 입력 파일 경로 (사용자님의 원본 JSON 위치)
INPUT_FILE = os.path.join(PROJECT_ROOT, 'data', 'input', 'video_analysis_v1.json')
# 출력 파일 경로 (생성될 노하우집 위치)
OUTPUT_FILE = os.path.join(PROJECT_ROOT, 'data', 'output', 'voice_knowhow_manual.json')

# ─────────────────────────────
# 2. 헬퍼 함수: 텍스트에서 노하우 키워드 추출 (규칙 기반)
# ─────────────────────────────
def extract_keywords_simple(text):
    """
    설명(Description) 텍스트에서 노하우로 보일만한 단어를 추출합니다.
    (추후 Gemini API로 고도화 가능)
    """
    keywords = []
    if "속도" in text or "압력" in text: keywords.append("속도/압력 조절")
    if "자세" in text: keywords.append("작업 자세")
    if "확인" in text or "점검" in text: keywords.append("품질 확인")
    if "고정" in text: keywords.append("대상물 고정")
    if "중앙부" in text or "모서리" in text: keywords.append("작업 위치 선정")
    
    return list(set(keywords)) # 중복 제거

# ─────────────────────────────
# 3. 메인 로직: 데이터 재구조화
# ─────────────────────────────
def main():
    print(f"[Info] 데이터 로드 중: {INPUT_FILE}")
    
    # (1) 파일 읽기
    if not os.path.exists(INPUT_FILE):
        print(f"[Error] 입력 파일을 찾을 수 없습니다: {INPUT_FILE}")
        print("data/input 폴더에 video_analysis_v1.json 파일을 넣어주세요.")
        return

    with open(INPUT_FILE, 'r', encoding='utf-8') as f:
        raw_data = json.load(f)

    # (2) 메타데이터 구성
    manual_structure = {
        "manual_title": f"{raw_data['meta']['video_overview']['title']} - 음성 노하우 가이드",
        "source_file": raw_data['source_file'],
        "total_duration": raw_data['meta']['duration_label'],
        "segments": []
    }

    # (3) 세그먼트별 데이터 변환
    print("[Info] 세그먼트 구조화 및 노하우 추출 중...")
    
    for analysis in raw_data.get('analyses', []):
        # 설명 텍스트 가져오기
        desc_text = analysis.get('description', '')
        
        # 키워드 추출
        extracted_points = extract_keywords_simple(desc_text)
        
        # 구조 만들기
        segment_block = {
            "segment_id": analysis['segment_id'],   # OP01, OP02...
            "phase_name": analysis['operation'],    # 공정명
            "time_range": {
                "start": analysis['time_range']['start'],
                "end": analysis['time_range']['end']
            },
            "context_summary": desc_text,           # 상황 설명 (맥락)
            
            # [Voice Data]: 실제 음성 STT 데이터가 들어갈 자리
            "voice_log": {
                "transcript": "",                   # 장인의 말 (비워둠)
                "is_instruction": False,            # 교육적 내용인가?
                "key_terms": []                     # 언급된 전문용어
            },
            
            # [Technical Know-how]: 분석된 노하우 포인트
            "knowhow_extraction": {
                "action_points": extracted_points,  # 위에서 추출한 키워드
                "caution": []                       # 주의사항 (비워둠)
            }
        }
        manual_structure['segments'].append(segment_block)

    # (4) 파일 저장
    os.makedirs(os.path.dirname(OUTPUT_FILE), exist_ok=True)
    with open(OUTPUT_FILE, 'w', encoding='utf-8') as f:
        json.dump(manual_structure, f, indent=2, ensure_ascii=False)

    print(f"[Success] 음성 노하우집 생성 완료!")
    print(f"└─ 경로: {OUTPUT_FILE}")

if __name__ == "__main__":
    main()