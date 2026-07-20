# field_detector.py — Pitch line detection & homography for real-world coords

from __future__ import annotations
from typing import List, Optional, Tuple

import cv2
import numpy as np

import config


# Standard pitch corners in real-world metres (origin = top-left)
_PITCH_CORNERS_WORLD = np.array([
    [0,              0             ],   # top-left
    [config.PITCH_LENGTH, 0             ],   # top-right
    [config.PITCH_LENGTH, config.PITCH_WIDTH ],   # bottom-right
    [0,              config.PITCH_WIDTH ],   # bottom-left
], dtype=np.float32)


class FieldDetector:
    """
    Detects pitch lines via Canny + HoughLinesP, estimates a homography
    mapping pixel coordinates → real-world (metre) coordinates on the pitch.

    Usage
    -----
    detector = FieldDetector()
    detector.calibrate(frame, corner_pixels)   # one-time setup with known corners
    world_pt = detector.to_world(pixel_pt)
    pixel_pt = detector.to_pixel(world_pt)
    """

    def __init__(self) -> None:
        self._H:      Optional[np.ndarray] = None   # pixel → world homography
        self._H_inv:  Optional[np.ndarray] = None   # world → pixel homography
        self._calibrated = False

    # ── public API ───────────────────────────────────────────────────────────

    @property
    def is_calibrated(self) -> bool:
        return self._calibrated

    def calibrate(
        self,
        frame: np.ndarray,
        corner_pixels: Optional[np.ndarray] = None,
    ) -> bool:
        """
        Compute homography.

        Parameters
        ----------
        frame         : BGR frame to auto-detect corners from (if corner_pixels is None)
        corner_pixels : (4, 2) array of pixel coords for [TL, TR, BR, BL] pitch corners.
                        If provided, skips automatic detection.
        """
        if corner_pixels is None:
            corner_pixels = self._auto_detect_corners(frame)

        if corner_pixels is None:
            print("[FieldDetector] Corner detection failed — homography unavailable.")
            return False

        H, mask = cv2.findHomography(corner_pixels, _PITCH_CORNERS_WORLD, cv2.RANSAC, 5.0)
        if H is None:
            return False

        self._H      = H
        self._H_inv, _ = cv2.invert(H)
        self._calibrated = True
        print("[FieldDetector] Homography calibrated.")
        return True

    def to_world(self, pixel_pt: Tuple[float, float]) -> Optional[Tuple[float, float]]:
        """Convert a pixel point to real-world metres."""
        if not self._calibrated:
            return None
        pt = np.array([[[pixel_pt[0], pixel_pt[1]]]], dtype=np.float32)
        world = cv2.perspectiveTransform(pt, self._H)[0][0]
        return (float(world[0]), float(world[1]))

    def to_pixel(self, world_pt: Tuple[float, float]) -> Optional[Tuple[int, int]]:
        """Convert a real-world metre point to pixel coordinates."""
        if not self._calibrated:
            return None
        pt = np.array([[[world_pt[0], world_pt[1]]]], dtype=np.float32)
        px = cv2.perspectiveTransform(pt, self._H_inv)[0][0]
        return (int(px[0]), int(px[1]))

    def detect_lines(self, frame: np.ndarray) -> List[Tuple[int, int, int, int]]:
        """
        Detect pitch field lines using Canny + HoughLinesP.
        Returns list of (x1, y1, x2, y2) line segments.
        """
        gray   = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        # Isolate white/light pixels (pitch lines)
        _, mask = cv2.threshold(gray, 180, 255, cv2.THRESH_BINARY)
        edges  = cv2.Canny(mask, config.CANNY_LOW, config.CANNY_HIGH)
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
        edges  = cv2.dilate(edges, kernel, iterations=1)

        lines = cv2.HoughLinesP(
            edges,
            rho=config.HOUGH_RHO,
            theta=np.deg2rad(config.HOUGH_THETA_DEG),
            threshold=config.HOUGH_THRESHOLD,
            minLineLength=config.HOUGH_MIN_LINE_LENGTH,
            maxLineGap=config.HOUGH_MAX_LINE_GAP,
        )
        if lines is None:
            return []
        return [tuple(l[0]) for l in lines]

    # ── private helpers ──────────────────────────────────────────────────────

    def _auto_detect_corners(
        self, frame: np.ndarray
    ) -> Optional[np.ndarray]:
        """
        Attempt automatic corner detection from pitch lines.
        Returns (4, 2) float32 array [TL, TR, BR, BL] or None.
        """
        lines = self.detect_lines(frame)
        if len(lines) < 4:
            return None

        h, w = frame.shape[:2]

        # Separate near-horizontal and near-vertical lines
        h_lines, v_lines = [], []
        for x1, y1, x2, y2 in lines:
            angle = abs(np.degrees(np.arctan2(y2 - y1, x2 - x1)))
            if angle < 20 or angle > 160:
                h_lines.append((x1, y1, x2, y2))
            elif 70 < angle < 110:
                v_lines.append((x1, y1, x2, y2))

        if not h_lines or not v_lines:
            return None

        # Top/bottom horizontal lines
        def line_y(l):
            return (l[1] + l[3]) / 2

        h_lines.sort(key=line_y)
        top_line    = h_lines[0]
        bottom_line = h_lines[-1]

        # Left/right vertical lines
        def line_x(l):
            return (l[0] + l[2]) / 2

        v_lines.sort(key=line_x)
        left_line  = v_lines[0]
        right_line = v_lines[-1]

        # Find intersections
        def intersect(l1, l2):
            x1, y1, x2, y2 = l1
            x3, y3, x4, y4 = l2
            denom = (x1 - x2) * (y3 - y4) - (y1 - y2) * (x3 - x4)
            if abs(denom) < 1e-6:
                return None
            t = ((x1 - x3) * (y3 - y4) - (y1 - y3) * (x3 - x4)) / denom
            xi = x1 + t * (x2 - x1)
            yi = y1 + t * (y2 - y1)
            return (xi, yi)

        tl = intersect(top_line,    left_line)
        tr = intersect(top_line,    right_line)
        br = intersect(bottom_line, right_line)
        bl = intersect(bottom_line, left_line)

        if any(p is None for p in [tl, tr, br, bl]):
            return None

        return np.array([tl, tr, br, bl], dtype=np.float32)
