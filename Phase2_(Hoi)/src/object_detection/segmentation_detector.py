# src/object_detection/segmentation_detector.py

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Tuple

import cv2
import numpy as np
from ultralytics import YOLO


@dataclass
class SegmentationDetection:
    """
    단일 객체 세그멘테이션 결과를 담는 데이터 클래스.
    """
    mask: np.ndarray               # shape: (H, W), dtype=bool
    bbox: Tuple[int, int, int, int]  # (x1, y1, x2, y2)
    class_id: int
    class_name: str
    confidence: float


class SegmentationObjectDetector:
    """
    YOLO segmentation 모델 래퍼.

    - 입력: BGR 이미지 (H, W, 3)
    - 출력: SegmentationDetection 리스트
    """

    def __init__(
        self,
        model_path: str = "yolov8n-seg.pt",
        device: str = "cpu",
        conf_threshold: float = 0.5,
        iou_threshold: float = 0.5,
        allowed_class_names: Optional[List[str]] = None,
    ) -> None:
        """
        Args:
            model_path: YOLO segmentation 모델 경로 (예: yolov8n-seg.pt 또는 wood_plank용 best.pt)
            device: "cpu" or "cuda"
            conf_threshold: confidence threshold
            iou_threshold: NMS IoU threshold
            allowed_class_names:
                - 사용할 클래스 "이름" 리스트
                - 예: ["wood_plank", "plank", "board"]
                - None이면 모든 클래스 사용
        """
        self.model = YOLO(model_path)
        self.device = device
        self.conf_threshold = conf_threshold
        self.iou_threshold = iou_threshold
        self.allowed_class_names = (
            [name.lower() for name in allowed_class_names]
            if allowed_class_names is not None
            else None
        )

        # ultralytics YOLO는 model.names에 class_id -> name 매핑을 갖고 있음
        # 예: {0: 'wood_plank', 1: 'something_else', ...}
        self.class_names = self.model.names

    def detect(self, frame_bgr: np.ndarray) -> List[SegmentationDetection]:
        """
        한 프레임에서 세그멘테이션 수행.

        Args:
            frame_bgr: BGR 이미지

        Returns:
            SegmentationDetection 리스트
        """
        h, w = frame_bgr.shape[:2]

        results = self.model.predict(
            source=frame_bgr,
            device=self.device,
            conf=self.conf_threshold,
            iou=self.iou_threshold,
            verbose=False,
        )

        if not results:
            return []

        result = results[0]

        if result.masks is None or result.boxes is None:
            return []

        masks = result.masks.data  # shape: (N, Hm, Wm), torch.Tensor
        boxes = result.boxes.xyxy  # shape: (N, 4)
        confs = result.boxes.conf  # shape: (N,)
        class_ids = result.boxes.cls  # shape: (N,)

        detections: List[SegmentationDetection] = []

        num_dets = len(boxes)
        for i in range(num_dets):
            conf = float(confs[i].item())
            class_id = int(class_ids[i].item())

            class_name = self.class_names.get(class_id, str(class_id))
            class_name_lower = str(class_name).lower()

            # 클래스 이름 필터: allowed_class_names에 없으면 스킵
            if self.allowed_class_names is not None:
                if class_name_lower not in self.allowed_class_names:
                    continue

            x1, y1, x2, y2 = boxes[i].tolist()
            x1_i, y1_i, x2_i, y2_i = int(x1), int(y1), int(x2), int(y2)

            # 마스크: tensor -> numpy
            mask_tensor = masks[i]
            mask_np = mask_tensor.cpu().numpy()

            # 크기가 원본과 다르면 리사이즈
            if mask_np.shape != (h, w):
                mask_np = cv2.resize(mask_np, (w, h), interpolation=cv2.INTER_NEAREST)

            # boolean 마스크로 변환
            mask_bool = mask_np > 0.5

            detections.append(
                SegmentationDetection(
                    mask=mask_bool,
                    bbox=(x1_i, y1_i, x2_i, y2_i),
                    class_id=class_id,
                    class_name=str(class_name),
                    confidence=conf,
                )
            )

        return detections

    @staticmethod
    def point_in_mask(x: int, y: int, mask: np.ndarray) -> bool:
        """
        (x, y) 픽셀이 마스크 내부인지 확인.
        """
        h, w = mask.shape
        if x < 0 or y < 0 or x >= w or y >= h:
            return False
        return bool(mask[y, x])
