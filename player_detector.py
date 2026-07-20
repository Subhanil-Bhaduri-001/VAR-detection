# player_detector.py — YOLOv8-based player & ball detector

from __future__ import annotations
from dataclasses import dataclass, field
from typing import List, Optional, Tuple

import cv2
import numpy as np
from ultralytics import YOLO

import config


@dataclass
class Detection:
    """Single detected object in a frame."""
    bbox: Tuple[int, int, int, int]   # (x1, y1, x2, y2) pixel coords
    confidence: float
    class_id: int
    track_id: int = -1                # assigned by tracker later
    team_id: int  = -1                # 0 = home, 1 = away, 2 = referee/unknown

    # ── convenience properties ──────────────────────────────────────────────
    @property
    def center(self) -> Tuple[int, int]:
        x1, y1, x2, y2 = self.bbox
        return ((x1 + x2) // 2, (y1 + y2) // 2)

    @property
    def foot_point(self) -> Tuple[int, int]:
        """Bottom-centre of bounding box — closest point to the ground."""
        x1, y1, x2, y2 = self.bbox
        return ((x1 + x2) // 2, y2)

    @property
    def width(self) -> int:
        return self.bbox[2] - self.bbox[0]

    @property
    def height(self) -> int:
        return self.bbox[3] - self.bbox[1]

    @property
    def is_player(self) -> bool:
        return self.class_id == config.PLAYER_CLASS_ID

    @property
    def is_ball(self) -> bool:
        return self.class_id == config.BALL_CLASS_ID


class PlayerDetector:
    """
    Wraps a YOLOv8 model and returns structured Detection objects.

    Usage
    -----
    detector = PlayerDetector()
    players, ball = detector.detect(frame)
    """

    def __init__(self, model_path: str = config.YOLO_MODEL) -> None:
        print(f"[PlayerDetector] Loading model: {model_path}")
        self.model = YOLO(model_path)
        self._conf  = config.DETECTION_CONFIDENCE
        self._iou   = config.DETECTION_IOU

    # ── public API ───────────────────────────────────────────────────────────

    def detect(
        self,
        frame: np.ndarray,
    ) -> Tuple[List[Detection], Optional[Detection]]:
        """
        Run inference on a single BGR frame.

        Returns
        -------
        players : list of Detection  (class_id == PLAYER_CLASS_ID)
        ball    : Detection | None   (class_id == BALL_CLASS_ID, highest confidence)
        """
        results = self.model(
            frame,
            conf=self._conf,
            iou=self._iou,
            classes=[config.PLAYER_CLASS_ID, config.BALL_CLASS_ID],
            verbose=False,
        )[0]

        players: List[Detection] = []
        ball_candidates: List[Detection] = []

        for box in results.boxes:
            x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
            det = Detection(
                bbox=(x1, y1, x2, y2),
                confidence=float(box.conf[0]),
                class_id=int(box.cls[0]),
            )
            if det.is_player:
                players.append(det)
            elif det.is_ball:
                ball_candidates.append(det)

        # Return only the highest-confidence ball detection
        ball: Optional[Detection] = (
            max(ball_candidates, key=lambda d: d.confidence)
            if ball_candidates else None
        )

        return players, ball

    def detect_batch(
        self,
        frames: List[np.ndarray],
    ) -> List[Tuple[List[Detection], Optional[Detection]]]:
        """Vectorised inference over a list of frames."""
        return [self.detect(f) for f in frames]
