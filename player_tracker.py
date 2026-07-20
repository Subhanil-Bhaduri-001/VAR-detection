# player_tracker.py — Multi-object tracker (SORT-style with Kalman Filters)

from __future__ import annotations
from typing import Dict, List, Optional, Tuple

import numpy as np
from scipy.optimize import linear_sum_assignment
from filterpy.kalman import KalmanFilter

import config
from player_detector import Detection


# ─────────────────────────────────────────────────────────────────────────────
# Kalman-based single-object track
# ─────────────────────────────────────────────────────────────────────────────

class KalmanTrack:
    _id_counter = 0

    def __init__(self, bbox: Tuple[int, int, int, int]) -> None:
        KalmanTrack._id_counter += 1
        self.track_id = KalmanTrack._id_counter
        self.hits       = 1
        self.no_losses  = 0
        self.class_id   = config.PLAYER_CLASS_ID
        self.team_id    = -1

        # State: [cx, cy, s, r, cx', cy', s']
        # cx, cy = centre;  s = area;  r = aspect ratio
        self.kf = KalmanFilter(dim_x=7, dim_z=4)
        self.kf.F = np.eye(7)
        for i in range(4):
            self.kf.F[i, i + 3] = 1          # constant velocity model

        self.kf.H = np.eye(4, 7)
        self.kf.R[2:, 2:] *= 10
        self.kf.P[4:, 4:] *= 1000
        self.kf.P        *= 10
        self.kf.Q[-1, -1] *= 0.01
        self.kf.Q[4:, 4:] *= 0.01

        self.kf.x[:4] = self._bbox_to_z(bbox)

    # ── coordinate transforms ────────────────────────────────────────────────

    @staticmethod
    def _bbox_to_z(bbox: Tuple[int, int, int, int]) -> np.ndarray:
        x1, y1, x2, y2 = bbox
        w, h = x2 - x1, y2 - y1
        cx, cy = x1 + w / 2, y1 + h / 2
        s = w * h
        r = w / float(h) if h != 0 else 1.0
        return np.array([[cx], [cy], [s], [r]], dtype=float)

    @staticmethod
    def _x_to_bbox(x: np.ndarray) -> Tuple[int, int, int, int]:
        cx, cy, s, r = float(x[0]), float(x[1]), float(x[2]), float(x[3])
        if s < 0:
            s = 0
        w = np.sqrt(s * r)
        h = s / w if w != 0 else 0
        x1 = int(cx - w / 2)
        y1 = int(cy - h / 2)
        x2 = int(cx + w / 2)
        y2 = int(cy + h / 2)
        return (x1, y1, x2, y2)

    # ── Kalman operations ────────────────────────────────────────────────────

    def predict(self) -> Tuple[int, int, int, int]:
        if self.kf.x[6] + self.kf.x[2] <= 0:
            self.kf.x[6] = 0
        self.kf.predict()
        return self._x_to_bbox(self.kf.x)

    def update(self, bbox: Tuple[int, int, int, int]) -> None:
        self.hits += 1
        self.no_losses = 0
        self.kf.update(self._bbox_to_z(bbox))

    def get_bbox(self) -> Tuple[int, int, int, int]:
        return self._x_to_bbox(self.kf.x)


# ─────────────────────────────────────────────────────────────────────────────
# SORT tracker
# ─────────────────────────────────────────────────────────────────────────────

class PlayerTracker:
    """
    SORT (Simple Online and Realtime Tracker).

    Usage
    -----
    tracker = PlayerTracker()
    tracked = tracker.update(detections)   # list[Detection] with track_ids filled
    """

    def __init__(self) -> None:
        self.tracks:      List[KalmanTrack] = []
        self.frame_count: int = 0

    # ── public API ───────────────────────────────────────────────────────────

    def update(self, detections: List[Detection]) -> List[Detection]:
        """
        Update the tracker with new detections.
        Returns Detection objects with track_id assigned.
        """
        self.frame_count += 1

        # Predict new positions for all existing tracks
        predicted_bboxes = [t.predict() for t in self.tracks]

        # Match detections → tracks
        matched, unmatched_dets, unmatched_trks = self._associate(
            [d.bbox for d in detections], predicted_bboxes
        )

        # Update matched tracks
        for det_idx, trk_idx in matched:
            self.tracks[trk_idx].update(detections[det_idx].bbox)
            self.tracks[trk_idx].hits += 0  # already incremented in update()

        # Create new tracks for unmatched detections
        for det_idx in unmatched_dets:
            self.tracks.append(KalmanTrack(detections[det_idx].bbox))

        # Remove dead tracks
        alive: List[KalmanTrack] = []
        for i, trk in enumerate(self.tracks):
            if i in unmatched_trks:
                trk.no_losses += 1
            if trk.no_losses <= config.TRACKER_MAX_AGE:
                alive.append(trk)
        self.tracks = alive

        # Build output — only return confirmed tracks
        output: List[Detection] = []
        for det_idx, trk_idx in matched:
            trk = self.tracks[trk_idx] if trk_idx < len(self.tracks) else None
            if trk is None:
                continue
            if trk.hits >= config.TRACKER_MIN_HITS or self.frame_count <= config.TRACKER_MIN_HITS:
                d = detections[det_idx]
                d.track_id = trk.track_id
                d.team_id  = trk.team_id
                output.append(d)

        return output

    def get_track(self, track_id: int) -> Optional[KalmanTrack]:
        for t in self.tracks:
            if t.track_id == track_id:
                return t
        return None

    def set_team(self, track_id: int, team_id: int) -> None:
        trk = self.get_track(track_id)
        if trk:
            trk.team_id = team_id

    # ── private helpers ──────────────────────────────────────────────────────

    @staticmethod
    def _iou(bb1: Tuple, bb2: Tuple) -> float:
        ax1, ay1, ax2, ay2 = bb1
        bx1, by1, bx2, by2 = bb2
        ix1 = max(ax1, bx1);  iy1 = max(ay1, by1)
        ix2 = min(ax2, bx2);  iy2 = min(ay2, by2)
        inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
        area_a = (ax2 - ax1) * (ay2 - ay1)
        area_b = (bx2 - bx1) * (by2 - by1)
        union = area_a + area_b - inter
        return inter / union if union > 0 else 0.0

    def _associate(
        self,
        det_bboxes: List[Tuple],
        trk_bboxes: List[Tuple],
    ) -> Tuple[List[Tuple[int, int]], List[int], List[int]]:
        if not trk_bboxes:
            return [], list(range(len(det_bboxes))), []
        if not det_bboxes:
            return [], [], list(range(len(trk_bboxes)))

        iou_matrix = np.zeros((len(det_bboxes), len(trk_bboxes)))
        for d, db in enumerate(det_bboxes):
            for t, tb in enumerate(trk_bboxes):
                iou_matrix[d, t] = self._iou(db, tb)

        row_ind, col_ind = linear_sum_assignment(-iou_matrix)
        matched, unmatched_dets, unmatched_trks = [], [], []

        for d in range(len(det_bboxes)):
            if d not in row_ind:
                unmatched_dets.append(d)

        for t in range(len(trk_bboxes)):
            if t not in col_ind:
                unmatched_trks.append(t)

        for r, c in zip(row_ind, col_ind):
            if iou_matrix[r, c] < config.TRACKER_IOU_THRESH:
                unmatched_dets.append(r)
                unmatched_trks.append(c)
            else:
                matched.append((r, c))

        return matched, unmatched_dets, unmatched_trks
