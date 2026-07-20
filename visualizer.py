# visualizer.py — Drawing overlays: bboxes, offside lines, minimap, VAR banner

from __future__ import annotations
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

import config
from player_detector import Detection
from offside_detector import OffsideLine, OffsideDecision, OffsideStatus
from field_detector import FieldDetector


# Colour palette (BGR)
COLOURS = {
    "home":      (255, 100, 0),    # blue-ish
    "away":      (0,   60,  220),  # red-ish
    "ref":       (0,   220, 220),  # yellow
    "ball":      (0,   165, 255),  # orange
    "offside":   (0,   0,   255),  # red
    "onside":    (0,   255, 0  ),  # green
    "defender":  (0,   255, 128),  # teal
    "line":      (0,   255, 255),  # cyan
    "var_bg":    (20,  20,  20 ),
    "white":     (255, 255, 255),
    "black":     (0,   0,   0  ),
}

TEAM_COLOURS = {0: COLOURS["home"], 1: COLOURS["away"], -1: COLOURS["ref"]}


class Visualizer:
    """
    Draws all VAR visual elements onto a copy of each frame.
    Stateless — call draw() per frame.
    """

    # ── main entry point ─────────────────────────────────────────────────────

    def draw(
        self,
        frame:        np.ndarray,
        players:      List[Detection],
        ball:         Optional[Detection],
        offside_line: Optional[OffsideLine],
        decision:     Optional[OffsideDecision],
        field:        Optional[FieldDetector],
        frame_number: int,
        fps:          float = 30.0,
    ) -> np.ndarray:
        out = frame.copy()

        self._draw_players(out, players)
        self._draw_ball(out, ball)

        if offside_line is not None and decision is not None:
            self._draw_offside_line(out, offside_line, decision)

        if decision is not None:
            self._draw_hud(out, decision, frame_number, fps)

        self._draw_minimap(out, players, ball, field)

        return out

    # ── player bounding boxes ────────────────────────────────────────────────

    def _draw_players(
        self,
        frame:   np.ndarray,
        players: List[Detection],
    ) -> None:
        for p in players:
            colour = TEAM_COLOURS.get(p.team_id, COLOURS["ref"])
            x1, y1, x2, y2 = p.bbox
            cv2.rectangle(frame, (x1, y1), (x2, y2), colour, config.BBOX_THICKNESS)

            label = f"#{p.track_id}"
            (tw, th), _ = cv2.getTextSize(label, config.FONT, 0.5, 1)
            cv2.rectangle(frame, (x1, y1 - th - 6), (x1 + tw + 4, y1), colour, -1)
            cv2.putText(frame, label, (x1 + 2, y1 - 4),
                        config.FONT, 0.5, COLOURS["white"], 1, cv2.LINE_AA)

            # Foot point dot
            cv2.circle(frame, p.foot_point, 3, colour, -1)

    # ── ball ─────────────────────────────────────────────────────────────────

    def _draw_ball(
        self,
        frame: np.ndarray,
        ball:  Optional[Detection],
    ) -> None:
        if ball is None:
            return
        cx, cy = ball.center
        cv2.circle(frame, (cx, cy), 8, COLOURS["ball"], -1)
        cv2.circle(frame, (cx, cy), 9, COLOURS["white"], 1)

    # ── offside line ─────────────────────────────────────────────────────────

    def _draw_offside_line(
        self,
        frame:        np.ndarray,
        offside_line: OffsideLine,
        decision:     OffsideDecision,
    ) -> None:
        h, w = frame.shape[:2]
        lx   = offside_line.x_pixel
        status = decision.offside_status

        line_colour = (
            COLOURS["offside"] if status == OffsideStatus.OFFSIDE
            else COLOURS["line"]
        )

        # Semi-transparent vertical band
        overlay = frame.copy()
        cv2.line(overlay, (lx, 0), (lx, h), line_colour, 3)
        cv2.addWeighted(overlay, 0.7, frame, 0.3, 0, frame)
        cv2.line(frame, (lx, 0), (lx, h), line_colour, 2)

        # Mark offside attackers
        if status in (OffsideStatus.OFFSIDE, OffsideStatus.BORDERLINE):
            # Shade area beyond line (towards attacking goal)
            shade = frame.copy()
            if decision.direction_of_play == 1:
                cv2.rectangle(shade, (lx, 0), (w, h), (0, 0, 180), -1)
            else:
                cv2.rectangle(shade, (0, 0), (lx, h), (0, 0, 180), -1)
            cv2.addWeighted(shade, 0.15, frame, 0.85, 0, frame)

        # "OFFSIDE LINE" label
        cv2.putText(
            frame, "OFFSIDE LINE",
            (lx + 5, 30), config.FONT, 0.55, line_colour, 2, cv2.LINE_AA,
        )

    # ── HUD (Heads-Up Display) ────────────────────────────────────────────────

    def _draw_hud(
        self,
        frame:        np.ndarray,
        decision:     OffsideDecision,
        frame_number: int,
        fps:          float,
    ) -> None:
        h, w = frame.shape[:2]
        status = decision.offside_status

        if status == OffsideStatus.UNKNOWN:
            return

        # Banner colours
        if status == OffsideStatus.OFFSIDE:
            bg_col  = (0, 0, 200)
            text    = "  VAR: OFFSIDE  "
        elif status == OffsideStatus.BORDERLINE:
            bg_col  = (0, 120, 200)
            text    = "  VAR: BORDERLINE  "
        else:
            bg_col  = (0, 160, 0)
            text    = "  VAR: ONSIDE  "

        (tw, th), _ = cv2.getTextSize(text, config.FONT, config.FONT_SCALE_LARGE, 2)
        bx = (w - tw) // 2
        by = 20

        # Banner background
        cv2.rectangle(frame, (bx - 10, by), (bx + tw + 10, by + th + 20), bg_col, -1)
        cv2.rectangle(frame, (bx - 10, by), (bx + tw + 10, by + th + 20), COLOURS["white"], 2)
        cv2.putText(frame, text, (bx, by + th + 10),
                    config.FONT, config.FONT_SCALE_LARGE,
                    COLOURS["white"], 2, cv2.LINE_AA)

        # Advantage measurement (if offside)
        if status == OffsideStatus.OFFSIDE and decision.advantage_cm > 0:
            sub = f"Advantage: {decision.advantage_cm:.0f} px"
            cv2.putText(frame, sub, (bx, by + th + 40),
                        config.FONT, 0.65, COLOURS["white"], 1, cv2.LINE_AA)

        # Timecode
        secs  = frame_number / fps
        mins  = int(secs // 60)
        secs  = secs % 60
        tc    = f"{mins:02d}:{secs:05.2f}"
        cv2.putText(frame, tc, (10, h - 10),
                    config.FONT, 0.55, COLOURS["white"], 1, cv2.LINE_AA)

        # VAR watermark (top-right)
        cv2.putText(frame, "VAR SYSTEM v1.0", (w - 190, h - 10),
                    config.FONT, 0.45, (160, 160, 160), 1, cv2.LINE_AA)

    # ── minimap ───────────────────────────────────────────────────────────────

    def _draw_minimap(
        self,
        frame:   np.ndarray,
        players: List[Detection],
        ball:    Optional[Detection],
        field:   Optional[FieldDetector],
    ) -> None:
        """Draw a bird's-eye pitch minimap in the bottom-right corner."""
        if field is None or not field.is_calibrated:
            return

        scale = config.MINIMAP_SCALE
        mw = int(config.PITCH_LENGTH * scale)
        mh = int(config.PITCH_WIDTH  * scale)
        margin = config.MINIMAP_MARGIN

        h, w = frame.shape[:2]

        # Pitch background
        minimap = np.zeros((mh, mw, 3), dtype=np.uint8)
        minimap[:] = (34, 139, 34)    # grass green
        cv2.rectangle(minimap, (0, 0), (mw - 1, mh - 1), (255, 255, 255), 1)
        cv2.line(minimap, (mw // 2, 0), (mw // 2, mh), (255, 255, 255), 1)

        # Plot players
        for p in players:
            wp = field.to_world(p.foot_point)
            if wp is None:
                continue
            mx = int(wp[0] * scale)
            my = int(wp[1] * scale)
            if 0 <= mx < mw and 0 <= my < mh:
                colour = TEAM_COLOURS.get(p.team_id, COLOURS["ref"])
                cv2.circle(minimap, (mx, my), 4, colour, -1)

        # Plot ball
        if ball is not None:
            wp = field.to_world(ball.foot_point)
            if wp is not None:
                mx = int(wp[0] * scale)
                my = int(wp[1] * scale)
                if 0 <= mx < mw and 0 <= my < mh:
                    cv2.circle(minimap, (mx, my), 5, COLOURS["ball"], -1)

        # Place minimap on frame (bottom-right)
        x_off = w - mw - margin
        y_off = h - mh - margin
        if x_off < 0 or y_off < 0:
            return     # frame too small

        roi = frame[y_off:y_off + mh, x_off:x_off + mw]
        blended = cv2.addWeighted(roi, 0.35, minimap, 0.65, 0)
        frame[y_off:y_off + mh, x_off:x_off + mw] = blended
