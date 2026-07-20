# var_system.py — Orchestrates all VAR components end-to-end

from __future__ import annotations
import os
from typing import Optional

import cv2
import numpy as np

import config
from player_detector  import PlayerDetector
from player_tracker   import PlayerTracker
from team_classifier  import TeamClassifier
from field_detector   import FieldDetector
from offside_detector import OffsideDetector, OffsideStatus
from visualizer       import Visualizer
from event_logger     import EventLogger


class VARSystem:
    """
    Full Video Assistant Referee (VAR) pipeline.

    Stages per frame
    ----------------
    1. Detect  → YOLOv8 finds players + ball
    2. Track   → SORT Kalman tracker assigns consistent IDs
    3. Classify → K-Means assigns team labels by jersey colour
    4. Field   → Homography maps pixels → pitch coords
    5. Offside → Law-11 check; draws line & banner
    6. Log     → Records decisions to CSV
    7. Write   → Annotated frame saved to output video

    Usage
    -----
    var = VARSystem()
    var.run("match_clip.mp4")
    """

    def __init__(
        self,
        attacking_team:     int = 0,    # which team_id is attacking (0 or 1)
        direction_of_play:  int = 1,    # +1 = left-to-right, -1 = right-to-left
        output_dir:         str = config.OUTPUT_DIR,
    ) -> None:
        os.makedirs(output_dir, exist_ok=True)
        self._output_dir = output_dir

        print("[VARSystem] Initialising components...")
        self.detector    = PlayerDetector()
        self.tracker     = PlayerTracker()
        self.classifier  = TeamClassifier()
        self.field       = FieldDetector()
        self.offside     = OffsideDetector(self.field, attacking_team, direction_of_play)
        self.visualizer  = Visualizer()
        self.logger      = EventLogger(
            output_path=os.path.join(output_dir, config.LOG_EVENTS_CSV)
        )

        self._freeze_counter = 0    # freeze VAR banner for N frames after detection
        self._last_decision  = None
        self._last_line      = None

    # ── public entry points ──────────────────────────────────────────────────

    def run(
        self,
        video_path: str,
        output_name: Optional[str] = None,
        corner_pixels: Optional[np.ndarray] = None,
    ) -> str:
        """
        Process an entire video file.

        Parameters
        ----------
        video_path     : path to input video
        output_name    : output filename (defaults to <input>_VAR.mp4)
        corner_pixels  : optional (4,2) array for manual homography calibration

        Returns
        -------
        path to the annotated output video
        """
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            raise FileNotFoundError(f"Cannot open video: {video_path}")

        fps    = cap.get(cv2.CAP_PROP_FPS) or config.OUTPUT_FPS
        width  = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        total  = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

        if output_name is None:
            base = os.path.splitext(os.path.basename(video_path))[0]
            output_name = f"{base}_VAR.mp4"
        output_path = os.path.join(self._output_dir, output_name)

        fourcc = cv2.VideoWriter_fourcc(*config.OUTPUT_CODEC)
        writer = cv2.VideoWriter(output_path, fourcc, fps, (width, height))

        print(f"[VARSystem] Processing {total} frames at {fps:.1f} fps → {output_path}")

        frame_number = 0
        while True:
            ret, frame = cap.read()
            if not ret:
                break

            annotated = self.process_frame(frame, frame_number, corner_pixels)
            writer.write(annotated)

            frame_number += 1
            if frame_number % 100 == 0:
                pct = frame_number / total * 100 if total > 0 else 0
                print(f"  {frame_number}/{total} frames ({pct:.1f}%)")

        cap.release()
        writer.release()

        self.logger.print_summary()
        self.logger.save()

        print(f"[VARSystem] Done. Output: {output_path}")
        return output_path

    def process_frame(
        self,
        frame:         np.ndarray,
        frame_number:  int = 0,
        corner_pixels: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        """
        Process a single BGR frame and return an annotated copy.
        Can be called frame-by-frame from external code (e.g., live camera).
        """
        # ── 1. Detect ─────────────────────────────────────────────────────
        players, ball = self.detector.detect(frame)

        # ── 2. Track ──────────────────────────────────────────────────────
        players = self.tracker.update(players)

        # ── 3. Classify teams ─────────────────────────────────────────────
        players = self.classifier.update(frame, players)

        # ── 4. Field homography (one-time) ────────────────────────────────
        if not self.field.is_calibrated and frame_number >= 5:
            self.field.calibrate(frame, corner_pixels)

        # ── 5. Offside detection ──────────────────────────────────────────
        line, decision = self.offside.check(frame_number, players, ball)

        # Log only offside / borderline events
        if decision.offside_status in (OffsideStatus.OFFSIDE, OffsideStatus.BORDERLINE):
            self.logger.log_decision(decision)

        # Freeze the last flagged line for visual clarity
        if decision.offside_status in (OffsideStatus.OFFSIDE, OffsideStatus.BORDERLINE):
            self._last_decision  = decision
            self._last_line      = line
            self._freeze_counter = config.OFFSIDE_FREEZE_FRAMES
        elif self._freeze_counter > 0:
            decision = self._last_decision
            line     = self._last_line
            self._freeze_counter -= 1

        # ── 6. Visualise ──────────────────────────────────────────────────
        annotated = self.visualizer.draw(
            frame=frame,
            players=players,
            ball=ball,
            offside_line=line,
            decision=decision,
            field=self.field,
            frame_number=frame_number,
            fps=config.OUTPUT_FPS,
        )

        return annotated

    # ── Convenience: process images (for testing) ─────────────────────────

    def analyse_image(
        self,
        image_path:    str,
        output_path:   Optional[str] = None,
        corner_pixels: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        """Run VAR analysis on a single image file."""
        frame = cv2.imread(image_path)
        if frame is None:
            raise FileNotFoundError(f"Cannot read image: {image_path}")

        annotated = self.process_frame(frame, 0, corner_pixels)

        if output_path:
            cv2.imwrite(output_path, annotated)
            print(f"[VARSystem] Saved annotated image → {output_path}")

        return annotated
