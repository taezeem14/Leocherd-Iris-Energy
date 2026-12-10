"""
Subject detection and bounding box representation.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Tuple

try:
    import cv2
except ImportError:
    cv2 = None
import numpy as np


@dataclass
class BoundingBox:
    xmin: float
    ymin: float
    xmax: float
    ymax: float
    confidence: float = 1.0
    class_id: int = 0
    class_name: str = "subject"

    @property
    def width(self) -> float:
        return max(0.0, self.xmax - self.xmin)

    @property
    def height(self) -> float:
        return max(0.0, self.ymax - self.ymin)

    @property
    def area(self) -> float:
        return self.width * self.height

    @property
    def center(self) -> Tuple[float, float]:
        return (self.xmin + self.xmax) / 2.0, (self.ymin + self.ymax) / 2.0

    def iou(self, other: "BoundingBox") -> float:
        ixmin = max(self.xmin, other.xmin)
        iymin = max(self.ymin, other.ymin)
        ixmax = min(self.xmax, other.xmax)
        iymax = min(self.ymax, other.ymax)

        iw = max(0.0, ixmax - ixmin)
        ih = max(0.0, iymax - iymin)
        intersection = iw * ih

        union = self.area + other.area - intersection
        return intersection / union if union > 0 else 0.0

    def to_square(self, margin_ratio: float = 0.2, img_w: int = 1, img_h: int = 1) -> "BoundingBox":
        """Expands box to square with margin for optimal neural pose estimation."""
        cx, cy = self.center
        side = max(self.width, self.height) * (1.0 + margin_ratio)
        half = side / 2.0
        return BoundingBox(
            xmin=max(0.0, cx - half),
            ymin=max(0.0, cy - half),
            xmax=min(float(img_w), cx + half),
            ymax=min(float(img_h), cy + half),
            confidence=self.confidence,
            class_id=self.class_id,
            class_name=self.class_name,
        )


class SubjectDetector:
    """Robust subject detector using motion saliency and contour analysis as CPU baseline."""

    def __init__(self, min_area_ratio: float = 0.02) -> None:
        self.min_area_ratio = min_area_ratio
        self.bg_subtractor = cv2.createBackgroundSubtractorMOG2(history=50, varThreshold=25, detectShadows=False)

    def detect(self, rgb_frame: np.ndarray) -> List[BoundingBox]:
        h, w = rgb_frame.shape[:2]
        gray = cv2.cvtColor(rgb_frame, cv2.COLOR_RGB2GRAY)
        fg_mask = self.bg_subtractor.apply(gray)

        # Morphological filtering to close holes
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
        cleaned = cv2.morphologyEx(fg_mask, cv2.MORPH_CLOSE, kernel)

        contours, _ = cv2.findContours(cleaned, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        min_area = (w * h) * self.min_area_ratio

        boxes = []
        for c in contours:
            area = cv2.contourArea(c)
            if area >= min_area:
                x, y, bw, bh = cv2.boundingRect(c)
                conf = min(1.0, float(area / (w * h * 0.3)))
                boxes.append(
                    BoundingBox(
                        xmin=float(x),
                        ymin=float(y),
                        xmax=float(x + bw),
                        ymax=float(y + bh),
                        confidence=conf,
                    )
                )

        # Merge fragmented motion regions (e.g. moving legs while upper torso stays stationary)
        if len(boxes) > 1:
            ux1 = min(b.xmin for b in boxes)
            uy1 = min(b.ymin for b in boxes)
            ux2 = max(b.xmax for b in boxes)
            uy2 = max(b.ymax for b in boxes)
            u_area = max(1.0, (ux2 - ux1) * (uy2 - uy1))
            if u_area <= float(w * h) * 0.72:
                boxes = [
                    BoundingBox(
                        xmin=ux1,
                        ymin=uy1,
                        xmax=ux2,
                        ymax=uy2,
                        confidence=max(b.confidence for b in boxes),
                    )
                ]

        # Guard against leg-only MOG2 crops amputating a stationary torso/head
        padded_boxes: List[BoundingBox] = []
        for b in boxes:
            pad_x = b.width * 0.18
            pad_y = b.height * 0.22
            nx1 = max(0.0, b.xmin - pad_x)
            nx2 = min(float(w), b.xmax + pad_x)
            ny1 = max(0.0, b.ymin - pad_y)
            ny2 = min(float(h), b.ymax + pad_y)
            if (ny2 - ny1) < float(h) * 0.65 and ny1 > float(h) * 0.14:
                ny1 = 0.0
            padded_boxes.append(
                BoundingBox(
                    xmin=nx1,
                    ymin=ny1,
                    xmax=nx2,
                    ymax=ny2,
                    confidence=b.confidence,
                    class_id=b.class_id,
                    class_name=b.class_name,
                )
            )
        boxes = padded_boxes

        # Fallback to full frame centered crop if no significant motion detected (e.g. static start)
        if not boxes:
            pad_w = w * 0.1
            pad_h = h * 0.05
            boxes.append(
                BoundingBox(
                    xmin=pad_w,
                    ymin=pad_h,
                    xmax=w - pad_w,
                    ymax=h - pad_h,
                    confidence=0.5,
                )
            )

        # Sort by area descending (primary subject first)
        boxes.sort(key=lambda b: b.area, reverse=True)
        return boxes
