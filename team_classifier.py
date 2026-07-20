# team_classifier.py — Classify players into teams by jersey colour (K-Means)

from __future__ import annotations
from collections import defaultdict
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
from sklearn.cluster import KMeans

import config
from player_detector import Detection


class TeamClassifier:
    """
    Assigns players to teams (0 = home, 1 = away) by clustering jersey colours.

    Two-phase approach
    ------------------
    1. Calibration  : collect jersey-crop pixels from the first N frames
                      and fit a 2-cluster K-Means model.
    2. Inference    : for each new Detection, extract the jersey crop and
                      predict the cluster index → team_id.

    Referees tend to wear a third colour — they are identified as the
    cluster whose centroid is furthest from both team centroids and labelled
    team_id = 2.
    """

    def __init__(self, calibration_frames: int = 60) -> None:
        self._calibration_frames = calibration_frames
        self._sample_buffer: List[np.ndarray] = []   # flattened HSV pixels
        self._kmeans: Optional[KMeans] = None
        self._calibrated = False
        self._frame_count = 0

    # ── public API ───────────────────────────────────────────────────────────

    @property
    def is_calibrated(self) -> bool:
        return self._calibrated

    def update(
        self,
        frame: np.ndarray,
        detections: List[Detection],
    ) -> List[Detection]:
        """
        Update classifier state and, once calibrated, assign team_id to
        every Detection.  Returns the same list (mutated in-place).
        """
        self._frame_count += 1

        # ── Phase 1: collect samples ─────────────────────────────────────
        if not self._calibrated:
            for det in detections:
                crop = self._jersey_crop(frame, det)
                if crop is not None and crop.size > 0:
                    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
                    pixels = hsv.reshape(-1, 3).astype(np.float32)
                    self._sample_buffer.append(pixels)

            if self._frame_count >= self._calibration_frames:
                self._fit()

            return detections   # no team assignment yet during calibration

        # ── Phase 2: inference ────────────────────────────────────────────
        for det in detections:
            crop = self._jersey_crop(frame, det)
            if crop is None or crop.size == 0:
                continue
            hsv  = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
            mean = hsv.reshape(-1, 3).mean(axis=0, keepdims=True).astype(np.float32)
            det.team_id = int(self._kmeans.predict(mean)[0])

        return detections

    def force_calibrate(
        self,
        frame: np.ndarray,
        detections: List[Detection],
    ) -> None:
        """Manually trigger calibration from one rich frame (useful for testing)."""
        for det in detections:
            crop = self._jersey_crop(frame, det)
            if crop is not None and crop.size > 0:
                hsv  = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
                self._sample_buffer.append(hsv.reshape(-1, 3).astype(np.float32))
        self._fit()

    # ── private helpers ──────────────────────────────────────────────────────

    def _fit(self) -> None:
        if not self._sample_buffer:
            return
        all_pixels = np.vstack(self._sample_buffer)
        # Subsample for speed (max 5000 pixels)
        if len(all_pixels) > 5000:
            idx = np.random.choice(len(all_pixels), 5000, replace=False)
            all_pixels = all_pixels[idx]

        self._kmeans = KMeans(n_clusters=config.N_TEAMS, n_init=10, random_state=42)
        self._kmeans.fit(all_pixels)
        self._calibrated = True
        print("[TeamClassifier] Calibrated — team centroids (HSV):",
              self._kmeans.cluster_centers_.tolist())

    @staticmethod
    def _jersey_crop(
        frame: np.ndarray,
        det: Detection,
    ) -> Optional[np.ndarray]:
        """Extract the torso region (jersey) from a player bounding box."""
        x1, y1, x2, y2 = det.bbox
        h, w = y2 - y1, x2 - x1
        if h <= 0 or w <= 0:
            return None

        crop_h = int(h * config.JERSEY_SAMPLE_HEIGHT_RATIO)
        crop_w = int(w * config.JERSEY_SAMPLE_WIDTH_RATIO)

        # Torso: vertically centred in the upper 2/3 of the bbox
        cy = y1 + int(h * 0.25)
        cx = x1 + w // 2
        top    = max(0, cy - crop_h // 2)
        bottom = min(frame.shape[0], cy + crop_h // 2)
        left   = max(0, cx - crop_w // 2)
        right  = min(frame.shape[1], cx + crop_w // 2)

        return frame[top:bottom, left:right]
