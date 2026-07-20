# event_logger.py — Records VAR decisions to CSV and in-memory log

from __future__ import annotations
import csv
import os
from dataclasses import dataclass, asdict
from datetime import datetime
from typing import List, Optional

import config
from offside_detector import OffsideDecision, OffsideStatus


@dataclass
class VAREvent:
    timestamp:      str
    frame_number:   int
    event_type:     str          # "OFFSIDE", "ONSIDE", "BORDERLINE", "GOAL_CHECK"
    team_attacking: int
    offending_id:   int
    attacker_x:     float
    defender_x:     float
    advantage_px:   float
    notes:          str = ""


class EventLogger:
    """
    Logs VAR decisions to both memory and a CSV file.

    Usage
    -----
    logger = EventLogger()
    logger.log_decision(decision)
    logger.save()
    """

    def __init__(self, output_path: str = config.LOG_EVENTS_CSV) -> None:
        self._output_path = output_path
        self._events: List[VAREvent] = []
        os.makedirs(os.path.dirname(output_path) if os.path.dirname(output_path) else ".", exist_ok=True)

    # ── public API ────────────────────────────────────────────────────────────

    def log_decision(
        self,
        decision: OffsideDecision,
        notes:    str = "",
    ) -> None:
        evt = VAREvent(
            timestamp=datetime.now().isoformat(timespec="seconds"),
            frame_number=decision.frame_number,
            event_type=decision.offside_status.name,
            team_attacking=decision.team_attacking,
            offending_id=decision.offending_track_id,
            attacker_x=round(decision.attacker_x, 1),
            defender_x=round(decision.defender_line_x, 1),
            advantage_px=round(decision.advantage_cm, 1),
            notes=notes,
        )
        self._events.append(evt)

    def log_goal_check(self, frame_number: int, notes: str = "") -> None:
        evt = VAREvent(
            timestamp=datetime.now().isoformat(timespec="seconds"),
            frame_number=frame_number,
            event_type="GOAL_CHECK",
            team_attacking=-1,
            offending_id=-1,
            attacker_x=0,
            defender_x=0,
            advantage_px=0,
            notes=notes,
        )
        self._events.append(evt)

    def save(self) -> None:
        if not self._events:
            return
        with open(self._output_path, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=asdict(self._events[0]).keys())
            writer.writeheader()
            writer.writerows(asdict(e) for e in self._events)
        print(f"[EventLogger] Saved {len(self._events)} events → {self._output_path}")

    def print_summary(self) -> None:
        offside = sum(1 for e in self._events if e.event_type == "OFFSIDE")
        onside  = sum(1 for e in self._events if e.event_type == "ONSIDE")
        border  = sum(1 for e in self._events if e.event_type == "BORDERLINE")
        print("\n" + "="*50)
        print("  VAR SYSTEM — EVENT SUMMARY")
        print("="*50)
        print(f"  Total events  : {len(self._events)}")
        print(f"  Offside calls : {offside}")
        print(f"  Onside        : {onside}")
        print(f"  Borderline    : {border}")
        print("="*50 + "\n")
