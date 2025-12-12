# src/video_io/video_source.py

import cv2


class VideoSource:
    """
    간단한 영상 소스 래퍼.
    - src=0 : 웹캠
    - src='path/to/video.mp4' : 동영상 파일
    """

    def __init__(self, src=0):
        self.src = src
        self.cap = cv2.VideoCapture(src)

        if not self.cap.isOpened():
            raise RuntimeError(f"Cannot open video source: {src}")

    def read(self):
        """
        다음 프레임을 읽어서 반환.
        - 성공: numpy array (BGR 이미지)
        - 실패/종료: None
        """
        if self.cap is None:
            return None

        ret, frame = self.cap.read()
        if not ret:
            return None
        return frame

    def release(self):
        if self.cap is not None:
            self.cap.release()
            self.cap = None
