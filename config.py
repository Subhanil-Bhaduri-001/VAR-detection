# config.py — Central configuration for the VAR System

# ──────────────────────────────────────────────
# MODEL
# ──────────────────────────────────────────────
YOLO_MODEL = "yolov8x.pt"          # use yolov8n.pt for speed, yolov8x.pt for accuracy
DETECTION_CONFIDENCE = 0.4
DETECTION_IOU = 0.5
PLAYER_CLASS_ID = 0                 # COCO class 0 = person
BALL_CLASS_ID   = 32                # COCO class 32 = sports ball

# ──────────────────────────────────────────────
# TRACKING
# ──────────────────────────────────────────────
TRACKER_MAX_AGE   = 30             # frames before a lost track is dropped
TRACKER_MIN_HITS  = 3              # frames before a new track is confirmed
TRACKER_IOU_THRESH = 0.3

# ──────────────────────────────────────────────
# TEAM CLASSIFICATION
# ──────────────────────────────────────────────
JERSEY_SAMPLE_HEIGHT_RATIO = 0.35  # fraction of bbox height used for jersey crop
JERSEY_SAMPLE_WIDTH_RATIO  = 0.50  # fraction of bbox width
N_TEAMS = 2                        # home + away (referees excluded separately)

# ──────────────────────────────────────────────
# FIELD / PITCH
# ──────────────────────────────────────────────
# Standard FIFA pitch dimensions (metres)
PITCH_LENGTH = 105.0
PITCH_WIDTH  = 68.0

# Canny / Hough parameters for line detection
CANNY_LOW    = 50
CANNY_HIGH   = 150
HOUGH_RHO    = 1
HOUGH_THETA_DEG = 1
HOUGH_THRESHOLD = 80
HOUGH_MIN_LINE_LENGTH = 100
HOUGH_MAX_LINE_GAP    = 20

# ──────────────────────────────────────────────
# OFFSIDE LOGIC
# ──────────────────────────────────────────────
OFFSIDE_PIXEL_TOLERANCE = 5        # px tolerance to avoid borderline errors
OFFSIDE_FREEZE_FRAMES   = 10       # frames to hold the VAR overlay after detection
OFFSIDE_LINE_COLOR = (0, 255, 255) # cyan
ATTACKER_HIGHLIGHT = (0, 0, 255)   # red
DEFENDER_HIGHLIGHT = (0, 255, 0)   # green
BALL_HIGHLIGHT     = (255, 165, 0) # orange

# ──────────────────────────────────────────────
# VAR REVIEW
# ──────────────────────────────────────────────
VAR_TRIGGER_EVENTS = ["goal", "penalty_area_incident", "straight_red"]
VAR_REPLAY_FRAMES  = 60            # how many frames back to show in slow-mo

# ──────────────────────────────────────────────
# VISUALISATION
# ──────────────────────────────────────────────
FONT                  = 0          # cv2.FONT_HERSHEY_SIMPLEX
FONT_SCALE_LARGE      = 1.2
FONT_SCALE_SMALL      = 0.6
LINE_THICKNESS        = 2
BBOX_THICKNESS        = 2
MINIMAP_SCALE         = 5.0       # pixels per metre in the minimap
MINIMAP_MARGIN        = 10
OVERLAY_ALPHA         = 0.45

# ──────────────────────────────────────────────
# OUTPUT
# ──────────────────────────────────────────────
OUTPUT_FPS      = 30
OUTPUT_CODEC    = "mp4v"
OUTPUT_DIR      = "var_output"
LOG_EVENTS_CSV  = "var_events.csv"
