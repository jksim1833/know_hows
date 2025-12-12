import matplotlib.pyplot as plt
import cv2
import mediapipe as mp
import numpy as np
import os

class Visualizer:
    def __init__(self):
        self.mp_drawing = mp.solutions.drawing_utils
        self.mp_pose = mp.solutions.pose
        
        # 그래프 스타일 설정 (한글 폰트 문제 회피를 위해 영문 라벨 사용 권장)
        plt.style.use('bmh') 

    def create_skeleton_video(self, input_path, output_path):
        """
        원본 영상에 MediaPipe 스켈레톤(뼈대)을 덧입혀 새로운 영상으로 저장합니다.
        """
        print(f"   [Video] Rendering skeleton overlay...")
        
        cap = cv2.VideoCapture(input_path)
        if not cap.isOpened():
            print("Error: Could not open video.")
            return

        # 영상 속성 가져오기
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = cap.get(cv2.CAP_PROP_FPS)
        
        # 비디오 저장 설정 (mp4v 코덱)
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
        
        # Pose 모델 초기화
        with self.mp_pose.Pose(min_detection_confidence=0.5, min_tracking_confidence=0.5) as pose:
            frame_idx = 0
            while cap.isOpened():
                ret, frame = cap.read()
                if not ret:
                    break
                
                # BGR -> RGB 변환
                image = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                image.flags.writeable = False
                
                # 추론
                results = pose.process(image)
                
                # RGB -> BGR 변환 (그리기 위해)
                image.flags.writeable = True
                image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
                
                # 랜드마크 그리기
                if results.pose_landmarks:
                    self.mp_drawing.draw_landmarks(
                        image,
                        results.pose_landmarks,
                        self.mp_pose.POSE_CONNECTIONS,
                        self.mp_drawing.DrawingSpec(color=(245,117,66), thickness=2, circle_radius=2), # 관절 점
                        self.mp_drawing.DrawingSpec(color=(245,66,230), thickness=2, circle_radius=2)  # 뼈대 선
                    )
                
                out.write(image)
                frame_idx += 1
                if frame_idx % 100 == 0:
                    print(f"      Processed {frame_idx} frames for video...", end='\r')

        cap.release()
        out.release()
        print(f"\n   [Video] Saved to: {output_path}")

    def save_angle_graphs(self, all_frames_data, output_dir):
        """
        분석된 전체 프레임 데이터를 바탕으로 각도 변화 그래프를 그립니다.
        """
        print(f"   [Graph] Generating angle plots...")
        
        if not all_frames_data:
            print("No data to plot.")
            return

        # 데이터 구조 변환 (List of Dict -> Dict of Lists)
        timestamps = [d['time_seconds'] for d in all_frames_data]
        
        # 그릴 각도들 정의
        angle_keys = ['neck_angle', 'waist_angle', 'left_elbow_angle', 'right_elbow_angle', 'left_knee_angle']
        labels = ['Neck', 'Waist', 'L.Elbow', 'R.Elbow', 'L.Knee'] # 영문 라벨
        colors = ['red', 'blue', 'green', 'orange', 'purple']
        
        # 그래프 그리기
        plt.figure(figsize=(12, 8))
        
        for key, label, color in zip(angle_keys, labels, colors):
            # 해당 각도 데이터 추출 (없는 프레임은 None 처리하거나 건너뜀)
            values = [d['angles'].get(key, None) for d in all_frames_data]
            plt.plot(timestamps, values, label=label, color=color, alpha=0.7, linewidth=1.5)

        plt.title('Body Angles Over Time (Phase 2 Analysis)')
        plt.xlabel('Time (seconds)')
        plt.ylabel('Angle (degrees)')
        plt.legend(loc='lower right')
        plt.grid(True, linestyle='--', alpha=0.5)
        
        # 180도(완전 폄), 90도(직각) 기준선
        plt.axhline(y=180, color='gray', linestyle=':', alpha=0.5)
        plt.axhline(y=90, color='gray', linestyle=':', alpha=0.5)

        # 저장
        save_path = os.path.join(output_dir, 'angle_analysis_graph.png')
        plt.savefig(save_path, dpi=300) # 고해상도 저장
        plt.close() # 메모리 해제
        
        print(f"   [Graph] Saved to: {save_path}")