import os
import sys
import numpy as np
import argparse  # <--- 명령줄 인자 처리를 위한 라이브러리

# 모듈 경로 설정
current_dir = os.path.dirname(os.path.abspath(__file__))
sys.path.append(os.path.join(current_dir, 'src'))

from analysis.pose_detector import PoseDetector
from analysis.visualizer import Visualizer
from generation.sop_generator import SOPGenerator
from utils.file_io import load_json, save_json

def parse_time_str(time_str):
    try:
        minutes, seconds = map(int, time_str.split(':'))
        return minutes * 60 + float(seconds)
    except ValueError:
        return 0.0

def calculate_average_angles(frames):
    if not frames:
        return {}
    avg_angles = {}
    keys = frames[0]['angles'].keys()
    for key in keys:
        values = [f['angles'][key] for f in frames if key in f['angles']]
        if values:
            avg_angles[key] = float(np.mean(values))
    return avg_angles

def main():
    # --- 0. 명령줄 인자 파싱 (CLI Setup) ---
    parser = argparse.ArgumentParser(description="Phase 2 ROM Analysis & SOP Generation")
    
    # 첫 번째 인자: 비디오 파일명 (기본값 설정)
    parser.add_argument("video_file", nargs='?', default="test2.mp4", 
                        help="Input video filename (must be in data/0_input_video/)")
    
    # 두 번째 인자: JSON 파일명 (기본값 설정)
    parser.add_argument("json_file", nargs='?', default="test2_timeline.json", 
                        help="Phase 1 output filename (must be in data/1_phase1_output/)")
    
    args = parser.parse_args()

    # --- 1. 경로 설정 ---
    base_dir = os.path.dirname(os.path.abspath(__file__))
    
    # 입력받은 파일명 사용
    video_path = os.path.join(base_dir, 'data', '0_input_video', args.video_file)
    phase1_path = os.path.join(base_dir, 'data', '1_phase1_output', args.json_file)
    
    # 출력 경로 (입력 파일명에 따라 폴더 구분해주면 더 좋음)
    output_base = os.path.join(base_dir, 'data', '2_phase2_output')
    if not os.path.exists(output_base):
        os.makedirs(output_base)
        
    output_json_path = os.path.join(output_base, f'phase2_result_{args.video_file}.json')
    output_video_path = os.path.join(output_base, f'skeleton_{args.video_file}') 

    print("=== [Phase 2: ROM Analysis & SOP Generation] Start ===")
    print(f"Target Video: {args.video_file}")
    print(f"Target JSON : {args.json_file}")

    # --- 2. 데이터 로드 ---
    print(f"\n1. Loading Phase 1 Data from: {phase1_path}")
    if not os.path.exists(phase1_path):
        print(f"Error: Phase 1 JSON file '{args.json_file}' not found in 'data/1_phase1_output/'.")
        return
    phase1_data = load_json(phase1_path)
    segments = phase1_data.get('analyses', [])

    # --- 3. 비디오 분석 (비디오 파일 체크) ---
    if not os.path.exists(video_path):
        print(f"Error: Video file '{args.video_file}' not found in 'data/0_input_video/'.")
        return

    print(f"2. Analyzing Video (MediaPipe Data): {video_path}")
    detector = PoseDetector()
    try:
        all_frames_data = detector.process_video(video_path)
    except Exception as e:
        print(f"Error processing video: {e}")
        return

    # --- 4. 시각화 (그래프 & 영상) ---
    print("3. Visualizing Results...")
    visualizer = Visualizer()
    visualizer.save_angle_graphs(all_frames_data, output_base)
    visualizer.create_skeleton_video(video_path, output_video_path)

    # --- 5. 매핑 및 SOP 생성 ---
    print("4. Generating SOP with Gemini...")
    sop_gen = SOPGenerator()
    final_results = []

    for seg in segments:
        seg_id = seg.get('segment_id')
        operation = seg.get('operation')
        phase1_desc = seg.get('description')
        
        time_range = seg.get('time_range', {})
        start_str = time_range.get('start', "00:00")
        end_str = time_range.get('end', "00:00")
        start_sec = parse_time_str(start_str)
        end_sec = parse_time_str(end_str)

        print(f"   Processing {seg_id} ({operation})...", end=" ")

        relevant_frames = [
            f for f in all_frames_data 
            if start_sec <= f['time_seconds'] <= end_sec
        ]
        avg_angles = calculate_average_angles(relevant_frames)
        
        if not avg_angles:
            sop_text = "데이터 없음"
        else:
            sop_text = sop_gen.generate_description(
                phase_name=operation,
                time_range=f"{start_sec}~{end_sec}",
                phase1_description=phase1_desc,
                avg_angles=avg_angles
            )

        print("Done.")

        final_results.append({
            "step_id": seg_id,
            "phase": operation,
            "time_range": [start_sec, end_sec],
            "description_sop": sop_text,
            "measured_angles_avg": avg_angles,
            "original_phase1_desc": phase1_desc
        })

    # --- 6. 결과 저장 ---
    print(f"5. Saving Results to: {output_json_path}")
    save_json(final_results, output_json_path)
    print("=== All Processes Completed Successfully ===")

if __name__ == "__main__":
    main()