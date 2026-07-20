#!/usr/bin/env python3
# main.py — CLI entry point for the VAR System

"""
VAR System — Video Assistant Referee for Offside Detection
==========================================================

Usage examples
--------------
# Process a full video (auto-detect pitch corners):
  python main.py --video match_clip.mp4

# Process a video with manual corner calibration:
  python main.py --video match_clip.mp4 --corners "100,50,1180,50,1180,670,100,670"

# Analyse a single image:
  python main.py --image screenshot.jpg

# Change attacking team and direction:
  python main.py --video clip.mp4 --team 1 --direction -1

# Demo mode (generates synthetic test data):
  python main.py --demo

Options
-------
--video     PATH     Input video file
--image     PATH     Input image file (single frame)
--corners   STR      Comma-separated pixel coords: x1,y1,x2,y2,x3,y3,x4,y4
                     (Top-Left, Top-Right, Bottom-Right, Bottom-Left)
--team      INT      Attacking team ID: 0=home (default), 1=away
--direction INT      Direction of play: 1=left-to-right (default), -1=right-to-left
--output    DIR      Output directory (default: var_output/)
--demo               Run synthetic demo (no input file needed)
"""

import argparse
import sys
import numpy as np

import config
from var_system import VARSystem


def parse_corners(corners_str: str) -> np.ndarray:
    """Parse '100,50,1180,50,...' into (4,2) float32 array."""
    vals = list(map(float, corners_str.split(",")))
    if len(vals) != 8:
        raise ValueError("--corners requires exactly 8 values: x1,y1,...,x4,y4")
    return np.array(vals, dtype=np.float32).reshape(4, 2)


def run_demo() -> None:
    """
    Synthetic demo: creates a blank green 'pitch' frame, places synthetic
    player bounding boxes, and runs the offside check — no real video needed.
    """
    import cv2

    print("\n" + "="*55)
    print("  VAR SYSTEM — DEMO MODE (synthetic frame)")
    print("="*55)

    # Create synthetic pitch frame (1280x720, green)
    W, H = 1280, 720
    frame = np.full((H, W, 3), (34, 139, 34), dtype=np.uint8)

    # Draw pitch lines
    cv2.line(frame, (W//2, 0), (W//2, H), (255,255,255), 2)
    cv2.rectangle(frame, (10, 10), (W-10, H-10), (255,255,255), 2)

    # Manually draw some players for visualisation
    # Team 0 (home/attackers) — blue    | Team 1 (away/defenders) — red
    player_data = [
        # (x1, y1, x2, y2, team)
        (820, 300, 870, 420, 0),   # attacker A — near offside
        (760, 200, 810, 320, 0),   # attacker B — onside
        (930, 280, 980, 400, 1),   # defender 1 (last defender)
        (870, 380, 920, 500, 1),   # defender 2 (2nd last — offside line)
        (450, 250, 500, 370, 0),   # attacker C — clearly onside
        (300, 350, 350, 470, 1),   # defender 3 — goalkeeper
    ]

    TEAM_COLS = {0: (255, 80, 0), 1: (0, 60, 220), -1: (0, 220, 220)}

    from player_detector import Detection
    from offside_detector import OffsideDetector
    from field_detector import FieldDetector
    from visualizer import Visualizer

    players = []
    for i, (x1, y1, x2, y2, tid) in enumerate(player_data):
        d = Detection(bbox=(x1, y1, x2, y2), confidence=0.95, class_id=0)
        d.track_id = i + 1
        d.team_id  = tid
        players.append(d)
        cv2.rectangle(frame, (x1, y1), (x2, y2), TEAM_COLS[tid], 2)
        cv2.putText(frame, f"#{d.track_id}", (x1+2, y1-4),
                    0, 0.5, (255,255,255), 1)

    field = FieldDetector()
    od    = OffsideDetector(field, attacking_team=0, direction_of_play=1)
    line, decision = od.check(0, players, None)

    viz       = Visualizer()
    annotated = viz.draw(
        frame=frame,
        players=players,
        ball=None,
        offside_line=line,
        decision=decision,
        field=None,
        frame_number=0,
    )

    out_path = "var_output/demo_result.jpg"
    import os; os.makedirs("var_output", exist_ok=True)
    cv2.imwrite(out_path, annotated)

    print(f"\n  Decision : {decision.offside_status.name}")
    print(f"  Offending player track_id : {decision.offending_track_id}")
    print(f"  Attacker x     : {decision.attacker_x:.1f} px")
    print(f"  Defender line  : {decision.defender_line_x:.1f} px")
    print(f"  Advantage      : {decision.advantage_cm:.1f} px")
    print(f"\n  Annotated image saved → {out_path}")
    print("="*55 + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="VAR System — Offside & Video Assistant Referee",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument("--video",     type=str, help="Input video path")
    parser.add_argument("--image",     type=str, help="Input image path")
    parser.add_argument("--corners",   type=str, help="8 pitch corner pixel values")
    parser.add_argument("--team",      type=int, default=0, help="Attacking team ID (0 or 1)")
    parser.add_argument("--direction", type=int, default=1, help="Direction of play (+1 or -1)")
    parser.add_argument("--output",    type=str, default=config.OUTPUT_DIR, help="Output directory")
    parser.add_argument("--demo",      action="store_true", help="Run synthetic demo")

    args = parser.parse_args()

    if args.demo:
        run_demo()
        return

    if not args.video and not args.image:
        print("[ERROR] Provide --video, --image, or --demo")
        parser.print_help()
        sys.exit(1)

    corners = parse_corners(args.corners) if args.corners else None

    var = VARSystem(
        attacking_team=args.team,
        direction_of_play=args.direction,
        output_dir=args.output,
    )

    if args.video:
        var.run(args.video, corner_pixels=corners)

    elif args.image:
        import os
        out = os.path.join(args.output, "image_VAR.jpg")
        os.makedirs(args.output, exist_ok=True)
        var.analyse_image(args.image, output_path=out, corner_pixels=corners)


if __name__ == "__main__":
    main()
