import cv2
import mediapipe as mp
import sys
import os

# 현재 파일의 부모 디렉토리를 path에 추가하여 모듈 import 문제 해결
current_dir = os.path.dirname(os.path.abspath(__file__))
parent_dir = os.path.dirname(current_dir)
sys.path.append(parent_dir)

# AngleCalculator import (같은 패키지 내 모듈)
try:
    from analysis.angle_calculator import AngleCalculator
except ImportError:
    # 단독 실행 시 경로 처리
    from angle_calculator import AngleCalculator

class PoseDetector:
    def __init__(self, static_image_mode=False, model_complexity=1, min_detection_confidence=0.5, min_tracking_confidence=0.5):
        """
        MediaPipe Pose 초기화
        """
        self.mp_pose = mp.solutions.pose
        self.pose = self.mp_pose.Pose(
    static_image_mode=False,
    model_complexity=2,       # 0:빠름, 1:보통, 2:매우 정확 (이걸로 변경!)
    min_detection_confidence=0.6, # 기준을 조금 높여서 이상한 건 아예 감지 안 하도록
    min_tracking_confidence=0.6,
    enable_segmentation=True  # 배경과 사람 분리 기능 켜기 (정확도 향상 도움)
)
        self.angle_calculator = AngleCalculator()

    def process_video(self, video_path):
        """
        비디오 파일을 읽어 프레임별 각도 데이터를 추출합니다.
        반환값: list of dict (frame_index, time_seconds, angles)
        """
        if not os.path.exists(video_path):
            raise FileNotFoundError(f"Video file not found: {video_path}")

        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            raise IOError(f"Cannot open video file: {video_path}")

        fps = cap.get(cv2.CAP_PROP_FPS)
        frame_results = []
        frame_idx = 0

        print(f"Analyzing video: {video_path}...")

        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break

            # MediaPipe는 RGB 이미지를 사용하므로 변환
            image_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            image_rgb.flags.writeable = False
            
            # 포즈 추정 수행
            results = self.pose.process(image_rgb)

            # 랜드마크가 감지된 경우에만 각도 계산
            if results.pose_landmarks:
                angles = self.angle_calculator.get_body_angles(results.pose_landmarks.landmark)
                
                if angles:
                    timestamp = frame_idx / fps if fps > 0 else 0
                    frame_data = {
                        "frame_index": frame_idx,
                        "time_seconds": timestamp,
                        "angles": angles
                    }
                    frame_results.append(frame_data)

            frame_idx += 1
            
            # 진행상황 표시 (100 프레임마다)
            if frame_idx % 100 == 0:
                print(f"Processed {frame_idx} frames...", end='\r')

        cap.release()
        print(f"\nAnalysis complete. Total frames processed: {frame_idx}")
        return frame_results

# --- 테스트용 메인 블록 ---
if __name__ == "__main__":
    # 테스트를 위한 가상 경로 설정 (실제 실행 시 경로에 맞춰주세요)
    # 프로젝트 루트에서 실행한다고 가정: python src/analysis/pose_detector.py
    
    # 테스트용 비디오 경로 (없으면 경고만 출력하고 종료)
    test_video_path = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), 
                                   "data", "0_input_video", "test2.mp4")
    
    detector = PoseDetector()
    
    if os.path.exists(test_video_path):
        print(f"Testing with file: {test_video_path}")
        results = detector.process_video(test_video_path)
        if results:
            print(f"First frame result: {results[0]}")
    else:
        print(f"Test video not found at: {test_video_path}")
        print("Please place 'test2.mp4' in 'data/0_input_video/' to test.")