# src/object_detection/sam_segmenter.py

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Tuple

import cv2
import numpy as np
import torch
from ultralytics import SAM


@dataclass
class SAMSegmentationDetection:
    """
    SAM으로부터 얻은 단일 세그멘테이션 결과.
    """
    mask: np.ndarray               # shape: (H, W), dtype=bool
    bbox: Tuple[int, int, int, int]  # (x1, y1, x2, y2)
    class_name: str = "plank"
    score: float = 1.0


class SAMSegmenter:
    """
    Ultralytics SAM 래퍼.

    - 프레임을 축소해서 SAM에 넣고
    - 길쭉한(mask area + aspect ratio) 마스크만 후보로 보고
    - 그 중에서 '화면 중앙'에 있는 것만 선택해서 반환.
    """

    def __init__(
        self,
        model_path: str = "sam_b.pt",
        device: str = "auto",          # auto / cpu / cuda
        min_area: int = 5000,
        min_aspect_ratio: float = 2.0,
        max_side: int = 640,
        center_margin: float = 0.2,    # 화면 중앙 ±20% 안에 있는 것만 허용
    ) -> None:
        """
        Args:
            model_path: SAM 모델 경로 (예: sam_b.pt)
            device: "auto" | "cpu" | "cuda"
            min_area: 마스크 최소 픽셀 수 (원본 기준)
            min_aspect_ratio: 길쭉한 물체로 볼 최소 가로/세로 비율
            max_side: SAM에 넣을 때 이미지 최대 변 길이 (축소용)
            center_margin:
                - 0.2라면, 화면 중심에서 가로/세로 각각 ±20% 영역 안에
                  중심이 들어온 마스크만 사용.
        """
        # 디바이스 자동 선택
        if device == "auto":
            if torch.cuda.is_available():
                self.device = "cuda"
            else:
                self.device = "cpu"
        else:
            self.device = device

        print(f"[SAMSegmenter] Loading SAM model from {model_path} on {self.device} ...")
        self.model = SAM(model_path)
        self.min_area = min_area
        self.min_aspect_ratio = min_aspect_ratio
        self.max_side = max_side
        self.center_margin = center_margin
        print("[SAMSegmenter] SAM model loaded.")

    def detect(self, frame_bgr: np.ndarray) -> List[SAMSegmentationDetection]:
        """
        한 프레임에서 세그멘테이션 수행 후,
        - 길쭉한 마스크
        - 화면 중앙에 있는 마스크
        중에서 가장 중앙에 가까운 판자 1개만 반환 (없으면 빈 리스트).
        """
        h, w = frame_bgr.shape[:2]

        # 1) SAM에 넣기 전에 축소
        scale = min(self.max_side / max(h, w), 1.0)
        if scale < 1.0:
            resized = cv2.resize(
                frame_bgr,
                (int(w * scale), int(h * scale)),
                interpolation=cv2.INTER_AREA,
            )
        else:
            resized = frame_bgr

        # 2) SAM 추론
        results = self.model.predict(
            source=resized,
            device=self.device,
            verbose=False,
        )

        if not results:
            return []

        result = results[0]
        if result.masks is None:
            return []

        masks = result.masks.data  # (N, Hr, Wr), torch.Tensor (float or bool)

        candidates: List[Tuple[SAMSegmentationDetection, float]] = []

        num_masks = masks.shape[0]
        for i in range(num_masks):
            mask_tensor = masks[i]

            # 🔴 핵심 수정 부분: bool은 cv2.resize가 지원 안 하므로 float32로 캐스팅
            mask_np_small = mask_tensor.cpu().numpy().astype(np.float32)

            # 3) 마스크를 원본 해상도로 리사이즈
            mask_np = cv2.resize(mask_np_small, (w, h), interpolation=cv2.INTER_NEAREST)

            # 다시 bool 마스크로 변환
            mask_bool = mask_np > 0.5

            ys, xs = np.where(mask_bool)
            if len(xs) == 0 or len(ys) == 0:
                continue

            area = len(xs)
            if area < self.min_area:
                # 너무 작은 건 노이즈로 간주
                continue

            x1, x2 = xs.min(), xs.max()
            y1, y2 = ys.min(), ys.max()
            width = x2 - x1 + 1
            height = y2 - y1 + 1
            if width <= 0 or height <= 0:
                continue

            # 길쭉한 정도
            aspect_ratio = max(width, height) / max(1, min(width, height))
            if aspect_ratio < self.min_aspect_ratio:
                # 충분히 길쭉하지 않으면 스킵 (사람 같은 덩어리는 어느 정도 거름)
                continue

            # 중심 좌표
            cx = (x1 + x2) / 2.0
            cy = (y1 + y2) / 2.0

            # 화면 중앙 기준으로 필터
            center_x = w / 2.0
            center_y = h / 2.0
            dx_norm = abs(cx - center_x) / w
            dy_norm = abs(cy - center_y) / h

            if dx_norm > self.center_margin or dy_norm > self.center_margin:
                # 중앙 박스 밖이면 후보에서 제외
                continue

            # 중앙과의 거리 (나중에 가장 중앙에 가까운 후보 선택)
            dist2 = (cx - center_x) ** 2 + (cy - center_y) ** 2

            det = SAMSegmentationDetection(
                mask=mask_bool,
                bbox=(int(x1), int(y1), int(x2), int(y2)),
                class_name="plank",
                score=1.0,
            )
            candidates.append((det, dist2))

        if not candidates:
            return []

        # 4) 화면 중앙에 가장 가까운 후보 하나만 선택
        candidates.sort(key=lambda x: x[1])
        best_det = candidates[0][0]
        return [best_det]
