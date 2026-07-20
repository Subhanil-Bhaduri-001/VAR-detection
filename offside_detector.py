# offside_detector.py — Core offside detection logic

from __future__ import annotations
from dataclasses import dataclass, field
from enum import Enum, auto
from typing import Dict, List, Optional, Tuple

import numpy as np

import config
from player_detector import Detection
from field_detector import FieldDetector


# ─────────────────────────────────────────────────────────────────────────────
# Data models
# ─────────────────────────────────────────────────────────────────────────────

class OffsideStatus(Enum):
    ONSIDE     = auto()
    OFFSIDE    = auto()
    BORDERLINE = auto()    # within tolerance
    UNKNOWN    = auto()    # not enough data


@dataclass
class OffsideDecision:
    frame_number:        int
    offside_status:      OffsideStatus
    offending_track_id:  int  = -1
    attacker_x:          float = 0.0    # pixel or world x
    defender_line_x:     float = 0.0
    advantage_cm:        float = 0.0    # positive = offside by this many pixels
    team_attacking:      int   = 0      # 0 or 1
    direction_of_play:   int   = 1      # +1 = left-to-right, -1 = right-to-left


@dataclass
class OffsideLine:
    """The computed offside line for one frame."""
    x_pixel:          int
    second_defender_track_id: int
    attackers_offside: List[int] = field(default_factory=list)   # track IDs


# ─────────────────────────────────────────────────────────────────────────────
# Offside detector
# ─────────────────────────────────────────────────────────────────────────────

class OffsideDetector:
    """
    Computes offside positions using the foot-point x-coordinate of
    each player.

    FIFA Law 11 (simplified for this system)
    -----------------------------------------
    A player is in an offside POSITION if any part of the head, body or
    feet is nearer to the opponent's goal line than both the ball and
    the second-last opponent.
    We approximate "nearer to the goal line" using the foot-point x-coord
    after mapping to a consistent field axis.

    Usage
    -----
    detector = OffsideDetector(field_detector, attacking_team=0, direction=1)
    line, decision = detector.check(frame_number, players, ball)
    """

    def __init__(
        self,
        field_detector: FieldDetector,
        attacking_team: int = 0,
        direction_of_play: int = 1,    # +1 = attackers move left→right
    ) -> None:
        self._field = field_detector
        self.attacking_team    = attacking_team
        self.direction_of_play = direction_of_play

        self._history: List[OffsideDecision] = []

    # ── public API ───────────────────────────────────────────────────────────

    @property
    def decisions(self) -> List[OffsideDecision]:
        return list(self._history)

    def set_attacking_team(self, team_id: int) -> None:
        self.attacking_team = team_id

    def flip_direction(self) -> None:
        self.direction_of_play *= -1

    def check(
        self,
        frame_number: int,
        players:  List[Detection],
        ball:     Optional[Detection],
    ) -> Tuple[Optional[OffsideLine], OffsideDecision]:
        """
        Evaluate offside for the current frame.

        Returns
        -------
        line     : OffsideLine with pixel x-coordinate, or None
        decision : OffsideDecision summary
        """
        attackers  = [p for p in players if p.team_id == self.attacking_team]
        defenders  = [p for p in players if p.team_id != self.attacking_team
                      and p.team_id in (0, 1)]

        if len(defenders) < 2:
            dec = OffsideDecision(frame_number, OffsideStatus.UNKNOWN,
                                  team_attacking=self.attacking_team,
                                  direction_of_play=self.direction_of_play)
            return None, dec

        # ── Get x-coordinate for "closer to goal" axis ────────────────────
        # direction +1 → higher x = closer to opponent's goal
        # direction -1 → lower  x = closer to opponent's goal
        def goal_x(det: Detection) -> float:
            fx = det.foot_point[0]
            return float(fx) * self.direction_of_play

        # ── Defenders: find the two closest to their own goal ─────────────
        # "closest to their own goal" = smallest goal_x among defenders
        defenders_sorted = sorted(defenders, key=goal_x)
        last_defender        = defenders_sorted[0]   # 1st closest to own goal
        second_last_defender = defenders_sorted[1]   # 2nd closest = offside line

        offside_line_x_raw = second_last_defender.foot_point[0]

        # ── Ball position (also pins the offside line) ────────────────────
        if ball is not None:
            ball_x = ball.foot_point[0]
            # Offside line = max(second_last_defender_x, ball_x) in direction
            if self.direction_of_play == 1:
                offside_line_x_raw = min(offside_line_x_raw, ball_x)
            else:
                offside_line_x_raw = max(offside_line_x_raw, ball_x)

        offside_line = OffsideLine(
            x_pixel=int(offside_line_x_raw),
            second_defender_track_id=second_last_defender.track_id,
        )

        # ── Check each attacker ───────────────────────────────────────────
        worst_attacker_id = -1
        worst_advantage   = -float("inf")
        offside_track_ids = []

        tol = config.OFFSIDE_PIXEL_TOLERANCE

        for att in attackers:
            att_x = att.foot_point[0]
            # advantage > 0 means attacker IS ahead of line → offside
            if self.direction_of_play == 1:
                advantage = att_x - offside_line_x_raw
            else:
                advantage = offside_line_x_raw - att_x

            if advantage > tol:
                offside_track_ids.append(att.track_id)
                if advantage > worst_advantage:
                    worst_advantage   = advantage
                    worst_attacker_id = att.track_id

        offside_line.attackers_offside = offside_track_ids

        # ── Build decision ────────────────────────────────────────────────
        if offside_track_ids:
            if worst_advantage <= tol * 3:
                status = OffsideStatus.BORDERLINE
            else:
                status = OffsideStatus.OFFSIDE
        else:
            status = OffsideStatus.ONSIDE

        # Find the worst attacker's x
        att_x = 0.0
        for att in attackers:
            if att.track_id == worst_attacker_id:
                att_x = float(att.foot_point[0])

        decision = OffsideDecision(
            frame_number=frame_number,
            offside_status=status,
            offending_track_id=worst_attacker_id,
            attacker_x=att_x,
            defender_line_x=float(offside_line_x_raw),
            advantage_cm=max(0.0, worst_advantage),
            team_attacking=self.attacking_team,
            direction_of_play=self.direction_of_play,
        )
        self._history.append(decision)
        return offside_line, decision

    def get_sustained_offside(self, window: int = 5) -> bool:
        """Returns True if offside was flagged consistently over the last N frames."""
        if len(self._history) < window:
            return False
        return all(
            d.offside_status in (OffsideStatus.OFFSIDE, OffsideStatus.BORDERLINE)
            for d in self._history[-window:]
        )

    def get_summary(self) -> Dict:
        if not self._history:
            return {}
        offside_count = sum(
            1 for d in self._history
            if d.offside_status == OffsideStatus.OFFSIDE
        )
        return {
            "total_frames_analysed": len(self._history),
            "offside_count":         offside_count,
            "onside_count":          len(self._history) - offside_count,
            "offside_rate_pct":      round(offside_count / len(self._history) * 100, 1),
        }
