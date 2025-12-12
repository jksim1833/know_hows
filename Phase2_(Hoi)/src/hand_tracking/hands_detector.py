# src/hand_tracking/hands_detector.py

import cv2
import mediapipe as mp


class HandTracker:
    """
    MediaPipe Hands 래퍼.
    - 라이트 모델(model_complexity=0) 사용
    - 최대 손 개수: 2
    """

    def __init__(
        self,
        static_image_mode=False,
        max_num_hands=2,        # 손 2개까지만
        detection_confidence=0.5,
        tracking_confidence=0.5,
        model_complexity=0,     # 0: lite, 1: full, 2: heavy
    ):
        self.mp_hands = mp.solutions.hands
        self.mp_drawing = mp.solutions.drawing_utils
        self.mp_styles = mp.solutions.drawing_styles

        self.hands = self.mp_hands.Hands(
            static_image_mode=static_image_mode,
            max_num_hands=max_num_hands,
            min_detection_confidence=detection_confidence,
            min_tracking_confidence=tracking_confidence,
            model_complexity=model_complexity,
        )

    def process(self, frame_bgr):
        """
        입력: BGR 이미지
        출력:
          - annotated_image: 손 랜드마크가 그려진 BGR 이미지
          - results: MediaPipe 결과 객체
        """
        image_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        image_rgb.flags.writeable = False
        results = self.hands.process(image_rgb)
        image_rgb.flags.writeable = True

        annotated = frame_bgr.copy()

        if results.multi_hand_landmarks:
            for hand_landmarks in results.multi_hand_landmarks:
                self.mp_drawing.draw_landmarks(
                    annotated,
                    hand_landmarks,
                    self.mp_hands.HAND_CONNECTIONS,
                    self.mp_styles.get_default_hand_landmarks_style(),
                    self.mp_styles.get_default_hand_connections_style(),
                )

        return annotated, results

    def close(self):
        if self.hands is not None:
            self.hands.close()
            self.hands = None
