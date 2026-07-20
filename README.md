# ⚽ VAR System — AI-Powered Offside Detection

A Python implementation of a Video Assistant Referee (VAR) system inspired by
semi-automated offside technology used in professional football leagues (FIFA World Cup 2022+).

---

## 🗂️ Project Structure

```
var_system/
├── main.py              ← CLI entry point
├── var_system.py        ← Pipeline orchestrator
├── config.py            ← All tunable parameters
│
├── player_detector.py   ← YOLOv8 player & ball detection
├── player_tracker.py    ← SORT Kalman multi-object tracker
├── team_classifier.py   ← K-Means jersey colour team assignment
├── field_detector.py    ← Pitch line detection + homography
├── offside_detector.py  ← FIFA Law 11 offside logic
├── visualizer.py        ← Bounding boxes, offside line, HUD, minimap
├── event_logger.py      ← CSV event log
│
├── requirements.txt
└── README.md
```

---

## ⚙️ Installation

```bash
# 1. Create virtual environment
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate

# 2. Install dependencies
pip install -r requirements.txt

# 3. YOLOv8 weights are downloaded automatically on first run
#    (requires internet connection the first time)
```

---

## 🚀 Quick Start

### Demo mode (no video needed)
```bash
python main.py --demo
```
This creates a synthetic pitch frame, runs offside detection, and saves
`var_output/demo_result.jpg`.

---

### Process a video file
```bash
python main.py --video match_clip.mp4
```
Output: `var_output/match_clip_VAR.mp4` + `var_output/var_events.csv`

---

### Process a single image (e.g. a screenshot)
```bash
python main.py --image screenshot.jpg
```

---

### With manual pitch corner calibration (most accurate)
Provide the 8 pixel coordinates of the four pitch corners:
**[Top-Left, Top-Right, Bottom-Right, Bottom-Left]**

```bash
python main.py --video clip.mp4 --corners "100,50,1180,50,1180,670,100,670"
```

---

### Change attacking direction
```bash
# Team 1 attacking right-to-left
python main.py --video clip.mp4 --team 1 --direction -1
```

---

## 🔧 Configuration (`config.py`)

| Parameter               | Default         | Description                              |
|-------------------------|-----------------|------------------------------------------|
| `YOLO_MODEL`            | `yolov8x.pt`    | Model size: n/s/m/l/x (n=fast, x=best)  |
| `DETECTION_CONFIDENCE`  | `0.4`           | Minimum detection score                  |
| `OFFSIDE_PIXEL_TOLERANCE`| `5`            | Px tolerance for borderline decisions    |
| `OFFSIDE_FREEZE_FRAMES` | `10`            | Frames to hold VAR overlay               |
| `N_TEAMS`               | `2`             | Number of teams to classify              |
| `MINIMAP_SCALE`         | `5.0`           | Pixels per metre in the minimap          |

---

## 🧠 How It Works

### 1. Player Detection — `player_detector.py`
- YOLOv8 detects `person` (class 0) and `sports ball` (class 32) in each frame.
- Returns `Detection` objects with bounding boxes and foot-points.

### 2. Multi-Object Tracking — `player_tracker.py`
- SORT tracker with Kalman Filters maintains consistent player IDs across frames.
- Hungarian algorithm (linear_sum_assignment) matches detections to tracks via IoU.

### 3. Team Classification — `team_classifier.py`
- Crops the jersey torso region from each bounding box.
- During calibration (first 60 frames), collects HSV jersey pixels.
- K-Means (k=2) clusters pixels into two team colours.
- Each subsequent player is classified to the nearest cluster.

### 4. Field Homography — `field_detector.py`
- Detects pitch lines via Canny edge detection + HoughLinesP.
- Computes a homography matrix mapping pixel → real-world pitch coordinates (metres).
- Enables accurate spatial offside measurements.

### 5. Offside Detection — `offside_detector.py`
- Implements **FIFA Law 11** (simplified):
  > A player is in an offside position if nearer to the opponent's goal line than
  > both the ball and the second-last opponent.
- Finds the second-last defender → sets the offside line.
- Compares each attacker's foot-point x-coordinate against the line.
- Returns `OFFSIDE`, `ONSIDE`, or `BORDERLINE` with pixel advantage.

### 6. Visualisation — `visualizer.py`
- Colour-coded bounding boxes per team.
- Cyan/red vertical offside line with transparent shading.
- VAR decision banner (green = ONSIDE, red = OFFSIDE).
- Advantage measurement in pixels.
- Bird's-eye minimap (bottom-right) with player positions.
- Timecode overlay.

### 7. Event Logging — `event_logger.py`
- Logs every OFFSIDE/BORDERLINE event to `var_events.csv`.
- Includes frame number, team, track ID, pixel coordinates, and advantage.

---

## 📊 Output Files

| File                        | Description                         |
|-----------------------------|-------------------------------------|
| `var_output/<name>_VAR.mp4` | Annotated output video              |
| `var_output/var_events.csv` | CSV log of all VAR decisions        |
| `var_output/demo_result.jpg`| Demo mode output image              |

---

## 🔬 Extending the System

### Add live camera support
```python
from var_system import VARSystem
import cv2

var = VARSystem(attacking_team=0, direction_of_play=1)
cap = cv2.VideoCapture(0)   # webcam

for frame_n in range(10000):
    ret, frame = cap.read()
    if not ret: break
    annotated = var.process_frame(frame, frame_n)
    cv2.imshow("VAR Live", annotated)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break
```

### Add penalty area incident detection
```python
# In offside_detector.py — extend check() to also detect:
# 1. Ball entering penalty box
# 2. Players in penalty box during incident
# Trigger VAR review flag for foul assessment
```

### Multi-camera fusion (professional setup)
- Calibrate multiple cameras with known world coordinates.
- Triangulate player 3D positions for sub-centimetre accuracy (like FIFA's SAOT).

---

## 🏆 Comparison with Real VAR / SAOT

| Feature                        | This System          | FIFA SAOT (2022)        |
|-------------------------------|----------------------|-------------------------|
| Player detection               | YOLOv8               | Dedicated tracking pods |
| Accuracy                       | ±5–20 px (camera)    | ±1–2 cm (3D sensors)   |
| Cameras                        | Single               | 12 dedicated cameras    |
| 3D skeleton tracking           | No (2D foot-point)   | 29 body-point skeleton  |
| Real-time                      | Yes (with GPU)       | Yes                     |
| Automatic flag                 | Yes                  | Yes (semi-automated)    |

---

## 📋 Requirements

- Python 3.9+
- CUDA-capable GPU recommended (for real-time YOLOv8 inference)
- CPU-only works but will be slow (~3–5 fps on a modern CPU)

---

## 📄 Based On
- *Football Offside Detection — AI Case Study* (Bhaduri, 2024)
- YOLOv8 by Ultralytics
- FIFA Law 11 — Offside
- Bewley et al. (2016) — SORT tracker
