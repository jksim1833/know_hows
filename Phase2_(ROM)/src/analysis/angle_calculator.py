# src/analysis/angle_calculator.py

import numpy as np
import mediapipe as mp

class AngleCalculator:
    def __init__(self):
        # MediaPipe Pose Landmark 열거형 (가독성을 위해 사용)
        self.mp_pose = mp.solutions.pose

    def calculate_3point_angle(self, a, b, c):
        """
        세 점(a, b, c) 사이의 각도를 계산합니다. (b가 중심점)
        a, b, c는 각각 [x, y] 또는 [x, y, z] 형태의 리스트/배열입니다.
        """
        a = np.array(a) # 첫 번째 점 (예: 어깨)
        b = np.array(b) # 중심 점 (예: 팔꿈치)
        c = np.array(c) # 끝 점 (예: 손목)

        # 벡터 계산 (BA, BC)
        ba = a - b
        bc = c - b

        # 코사인 법칙을 이용한 각도 계산 (라디안 -> 도)
        cosine_angle = np.dot(ba, bc) / (np.linalg.norm(ba) * np.linalg.norm(bc))
        
        # 부동소수점 오차로 인해 -1 ~ 1 범위를 벗어나는 경우 클리핑
        angle = np.arccos(np.clip(cosine_angle, -1.0, 1.0))

        return np.degrees(angle)

    def get_body_angles(self, landmarks):
        """
        MediaPipe 랜드마크 객체를 받아 주요 신체 각도를 딕셔너리로 반환합니다.
        """
        # 랜드마크 좌표 추출 헬퍼 함수
        def get_coords(landmark_name):
            lm = landmarks[self.mp_pose.PoseLandmark[landmark_name].value]
            return [lm.x, lm.y] # 2D 분석이므로 x, y만 사용 (필요시 z 추가 가능)

        angles = {}

        try:
            # --- 1. 팔꿈치 각도 (어깨 - 팔꿈치 - 손목) ---
            # 왼쪽
            l_shoulder = get_coords("LEFT_SHOULDER")
            l_elbow = get_coords("LEFT_ELBOW")
            l_wrist = get_coords("LEFT_WRIST")
            angles['left_elbow_angle'] = self.calculate_3point_angle(l_shoulder, l_elbow, l_wrist)

            # 오른쪽
            r_shoulder = get_coords("RIGHT_SHOULDER")
            r_elbow = get_coords("RIGHT_ELBOW")
            r_wrist = get_coords("RIGHT_WRIST")
            angles['right_elbow_angle'] = self.calculate_3point_angle(r_shoulder, r_elbow, r_wrist)


            # --- 2. 허리 각도 (어깨 - 골반 - 무릎) ---
            # 서서 작업할 때 허리를 얼마나 숙였는지 판단
            # 왼쪽 기준
            l_shoulder = get_coords("LEFT_SHOULDER")
            l_hip = get_coords("LEFT_HIP")
            l_knee = get_coords("LEFT_KNEE")
            angles['waist_angle'] = self.calculate_3point_angle(l_shoulder, l_hip, l_knee)


            # --- 3. 무릎 각도 (골반 - 무릎 - 발목) ---
            # 쪼그려 앉았는지 서있는지 판단
            l_hip = get_coords("LEFT_HIP")
            l_knee = get_coords("LEFT_KNEE")
            l_ankle = get_coords("LEFT_ANKLE")
            angles['left_knee_angle'] = self.calculate_3point_angle(l_hip, l_knee, l_ankle)

            r_hip = get_coords("RIGHT_HIP")
            r_knee = get_coords("RIGHT_KNEE")
            r_ankle = get_coords("RIGHT_ANKLE")
            angles['right_knee_angle'] = self.calculate_3point_angle(r_hip, r_knee, r_ankle)


            # --- 4. 목 각도 (귀 - 어깨 - 골반 가상 수직선?) ---
            # 목은 MediaPipe 33개 키포인트에 관절이 명시적으로 없으므로 
            # [귀 - 어깨] 벡터와 [어깨 - 골반] 벡터 사이의 각도로 근사치 계산
            l_ear = get_coords("LEFT_EAR")
            l_shoulder = get_coords("LEFT_SHOULDER")
            l_hip = get_coords("LEFT_HIP")
            
            # 180도에 가까울수록 목을 꼿꼿이 세운 것, 작아질수록 숙인 것
            angles['neck_angle'] = self.calculate_3point_angle(l_ear, l_shoulder, l_hip)

        except Exception as e:
            # 랜드마크가 화면에서 안 보일 경우 등 예외 처리
            print(f"Angle calculation error: {e}")
            return None

        return angles
def calculate_average_angles(frames):
    """
    각도 데이터의 평균을 계산하되, 
    1. 데이터가 너무 적으면 무시하고
    2. 비정상적으로 튀는 값(Outlier)을 제거합니다.
    """
    if not frames:
        return {}
    
    avg_angles = {}
    keys = frames[0]['angles'].keys() # neck, waist, etc.
    
    for key in keys:
        # 1. 해당 키의 유효한 값만 추출
        values = [f['angles'][key] for f in frames if key in f['angles']]
        
        if not values:
            continue
            
        # 2. 데이터가 너무 적으면(5프레임 미만) 신뢰할 수 없으므로 건너뜀
        if len(values) < 5:
            avg_angles[key] = float(np.mean(values))
            continue

        # 3. 사분위수 범위(IQR)를 이용한 이상치 제거 (갑자기 튀는 값 삭제)
        q1 = np.percentile(values, 25)
        q3 = np.percentile(values, 75)
        iqr = q3 - q1
        lower_bound = q1 - 1.5 * iqr
        upper_bound = q3 + 1.5 * iqr
        
        clean_values = [v for v in values if lower_bound <= v <= upper_bound]
        
        # 이상치 제거 후 데이터가 없으면 원본 사용
        final_values = clean_values if clean_values else values
        
        avg_angles[key] = float(np.mean(final_values))
            
    return avg_angles