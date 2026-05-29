"""
gaze_core.py
------------
Core gaze tracking logic: model loading, fusion with iris + head pose,
calibration mapping, smoothing, FPS measurement.
"""

import os
import sys
import time
import collections
import mediapipe as mp  
import pyautogui
import numpy as np
import torch
from scipy.interpolate import RBFInterpolator
import cv2
from one_euro_filter import OneEuroFilter

# Add app directory to path so models_gaze.py can be found regardless of CWD
_APP_DIR = os.path.dirname(os.path.abspath(__file__))
if _APP_DIR not in sys.path:
    sys.path.insert(0, _APP_DIR)

from models_gaze import GazeResNet18

# ============================================================
# CUDA / DEVICE CONFIG
# ============================================================

if torch.cuda.is_available():
    torch.backends.cudnn.benchmark = True      # auto-tune convs
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ============================================================
# MODEL / DATA CONFIG
# ============================================================

MODEL_CHECKPOINT = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "models", "gazecapture_resnet18_best.pth"
)
INPUT_SIZE = (224, 224)

# ImageNet normalization
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]

# Calibration settings
CALIB_MARGIN = 30
FRAMES_PER_CALIB_POINT = 30
FRAMES_PER_CALIB_POINT_DIM = 60
USE_RBF_MAPPING = True

# --- NEW: edge/corner calibration points to reach X button reliably ---
ADD_CORNER_CALIB_POINTS = True
CORNER_MARGIN = 6   

# Smoothing parameters
MIN_CUTOFF = 0.0018
BETA = 0.03
D_CUTOFF = 1.0
EMA_ALPHA = 0.94

# --- NEW: make RBF fit tighter near edges/corners ---
RBF_SMOOTHING = 0.03

# Iris tracking weight
IRIS_WEIGHT = 0.12

# Head pose compensation factors
HEAD_POSE_COMP_YAW = 0.15
HEAD_POSE_COMP_PITCH = 0.10

# MediaPipe landmark indices
LEFT_EYE_OUTER = 33
LEFT_EYE_INNER = 133
RIGHT_EYE_OUTER = 263
RIGHT_EYE_INNER = 362
LEFT_IRIS_CENTER = 468
RIGHT_IRIS_CENTER = 473
NOSE_TIP = 1
CHIN = 152
FOREHEAD = 10

# Blink detection landmarks
LEFT_EYE_TOP = 159
LEFT_EYE_BOTTOM = 145
RIGHT_EYE_TOP = 386
RIGHT_EYE_BOTTOM = 374
BLINK_THRESHOLD = 0.18

# --- Blink / EAR parameters for blink-to-click ---
# EAR-based adaptive thresholding
BLINK_EAR_HISTORY = 30          # how many EAR samples to keep
BLINK_EAR_FRACTION = 0.82       # threshold = baseline * this (Higher = detects blink ealier)
BLINK_EAR_MIN = 0.16
BLINK_EAR_MAX = 0.30

# --- Dwell / Pause parameters ---
DWELL_TIME_THRESHOLD = 1.2     # seconds to hover in corner
DWELL_CORNER_SIZE = 180        # pixels (square from top-left)

# Blink duration thresholds (in seconds)
BLINK_MIN_DUR = 0.10            # shorter than this = ignore

# Normal click blinks
BLINK_LEFT_MAX_DUR = 0.55       # 0.10 - 0.55  -> LEFT_CLICK (or scroll step if scroll_mode)
BLINK_RIGHT_MAX_DUR = 1.20      # 0.55 - 1.20  -> RIGHT_CLICK

# Command blinks (hands-free control)
BLINK_SCROLL_TOGGLE_MIN_DUR = 1.20   # 1.20 - 2.00 -> toggle scroll mode
BLINK_SCROLL_TOGGLE_MAX_DUR = 2.00

# BLINK_PAUSE REMOVED (Replaced by dwell)

BLINK_EXIT_MIN_DUR = 3.20            # >= 3.20 -> arm/confirm exit (2-step safety)

# Exit confirmation window: do the same exit blink again within this many seconds to quit
EXIT_CONFIRM_WINDOW = 4.0

# Scroll configuration
SCROLL_STEP = 280               # pyautogui.scroll step
SCROLL_DEADZONE = 0.15          # vertical normalized deadzone around screen center

ALLOW_TASKBAR_ACCESS = True
TASKBAR_ENTER_MARGIN_PX = 35 

# ============================================================
# MODEL LOADING / NORMALISATION
# ============================================================

def load_gaze_model(
    ckpt_path: str = MODEL_CHECKPOINT,
    device: torch.device = DEVICE
) -> torch.nn.Module:
    """
    Load GazeResNet18 and checkpoint.
    Converts to FP16 on CUDA for faster inference.
    """
    model = GazeResNet18(pretrained=False)
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)

    if isinstance(ckpt, dict) and "model_state" in ckpt:
        state_dict = ckpt["model_state"]
    else:
        state_dict = ckpt

    model.load_state_dict(state_dict)
    model.to(device)
    model.eval()

    if device.type == "cuda":
        model = model.half()
        print("[CORE] Model in FP16 on CUDA")

    return model

def adjust_gamma(image, gamma=1.5):
    invGamma = 1.0 / gamma
    table = np.array([((i / 255.0) ** invGamma) * 255 for i in np.arange(256)]).astype("uint8")
    return cv2.LUT(image, table)

def normalize_single(img_tensor: torch.Tensor) -> torch.Tensor:
    """
    Apply ImageNet mean/std normalisation to a single-batch tensor.
    img_tensor: shape [1,3,H,W]
    """
    mean = torch.tensor(
        IMAGENET_MEAN, device=img_tensor.device, dtype=img_tensor.dtype
    ).view(1, 3, 1, 1)
    std = torch.tensor(
        IMAGENET_STD, device=img_tensor.device, dtype=img_tensor.dtype
    ).view(1, 3, 1, 1)
    return (img_tensor - mean) / std


class LightSensor:
    """
    IMPORTANT:
    - This is NOT real lux.
    - It measures brightness + (optionally) tracking FPS passed in by caller.
    - It does NOT treat low FPS as low light by default (because low FPS can be CPU/camera).
    """
    def __init__(self):
        self.start_time = time.time()
        self.warmup_seconds = 2.5
        self.b_ema = None
        self.status = "WARMING"
        self.last_change = time.time()

    def assess_environment(self, frame, tracking_fps=None):
        if frame is None:
            return "UNKNOWN", 0, ""

        now = time.time()
        elapsed = now - self.start_time
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        b = float(np.mean(gray))

        # Smooth brightness to avoid flicker
        alpha = 0.15
        self.b_ema = b if self.b_ema is None else (1 - alpha) * self.b_ema + alpha * b

        if elapsed < self.warmup_seconds:
            return "WARMING", int(b), f"Camera stabilizing... ({self.warmup_seconds - elapsed:.1f}s)"

        # Lighting classification ONLY by brightness (stable + honest)
        # Tune these two numbers on your camera:
        dim_enter = 90
        dim_exit  = 105

        target = "GOOD" if self.b_ema >= dim_exit else "DIM"
        if self.status == "GOOD" and self.b_ema < dim_enter:
            target = "DIM"
        if self.status == "DIM" and self.b_ema > dim_exit:
            target = "GOOD"

        # Minimum dwell time
        if target != self.status and (now - self.last_change) >= 1.0:
            self.status = target
            self.last_change = now

        fps_txt = f", FPS:{tracking_fps:.0f}" if tracking_fps is not None else ""
        if self.status == "DIM":
            return "DIM", int(b), f"Dim (B:{self.b_ema:.0f}{fps_txt}) - Robust mode"
        return "GOOD", int(b), f"Optimal (B:{self.b_ema:.0f}{fps_txt})"


# ============================================================
# GAZE TRACKER CORE
# ============================================================

class GazeTracker:
    """
    Core gaze tracking functionality - model inference, calibration, cursor control.
    No Tkinter/UI here.
    """

    def __init__(
        self,
        model: torch.nn.Module,
        cap: cv2.VideoCapture,
        face_mesh: "mp.solutions.face_mesh.FaceMesh",
    ):
        self.model = model
        self.cap = cap
        self.face_mesh = face_mesh

        # PyAutoGUI config
        pyautogui.FAILSAFE = False
        pyautogui.PAUSE = 0
        pyautogui.MINIMUM_DURATION = 0
        pyautogui.MINIMUM_SLEEP = 0

        # --- NEW: full screen size (physical pixels) ---
        self.screen_w, self.screen_h = pyautogui.size()

        # --- NEW: work-area (excludes taskbar on Windows). Falls back to full screen. ---
        self.work_left, self.work_top, self.work_right, self.work_bottom = self._get_work_area()
        self.work_w = self.work_right - self.work_left
        self.work_h = self.work_bottom - self.work_top

        # Smoothing filters
        self.filter_x = None
        self.filter_y = None
        self.ema_pos = None

        # Calibration state
        self.calibrated = False
        self.rbf_x = None
        self.rbf_y = None
        self.poly_coeffs = None
        self.calib_points = []
        self.screen_points = []
        self.calib_errors = []

        # Head pose reference (yaw, pitch at CENTER point)
        self.ref_head_pose = None

        # Blink detection
        self.blink_history = []

        # -----------------------------------------
        # Blink / EAR state (for blink-to-click)
        # -----------------------------------------
        self.ear_history = collections.deque(maxlen=BLINK_EAR_HISTORY)
        self.ear_baseline = None          # running estimate of "eyes open" EAR
        self.dynamic_blink_threshold = BLINK_THRESHOLD

        self.eye_closed = False
        self.eye_state_change_time = None

        # Blink classification & click logic
        self.last_blink_end_time = 0.0
        self.last_blink_duration = 0.0

        # Actions from blink logic: ["LEFT_CLICK", "RIGHT_CLICK", "SCROLL_TOGGLE", "SCROLL_UP", "SCROLL_DOWN"]
        self.blink_actions = []

        # Scroll-mode state
        self.scroll_mode = False
        self.last_screen_pos = None   # (sx, sy) last mapped cursor position

        # Pause/exit (hands-free)
        self.paused = False
        self.exit_armed_until = 0.0  # if > current time, exit is "armed" and next exit-blink confirms
        
        # --- DWELL PAUSE / SCROLL STATE ---
        self.dwell_start = 0.0          # Top-Left (Pause)
        self.dwell_triggered = False

        self.dwell_scroll_start = 0.0   # Bottom-Left (Scroll)
        self.dwell_scroll_triggered = False

        # FPS tracking
        self.prev_time = time.time()
        self.frame_times = []

        self.frames_per_point = FRAMES_PER_CALIB_POINT  # ui8 expects this
        self.enable_gamma = False                      # ui8 expects this

        self.last_filter_t = None  # for adaptive smoothing based on dt/FPS

    # --------------------------------------------------------
    # NEW: Work area helper (Windows taskbar-safe)
    # --------------------------------------------------------
    def _get_work_area(self):
        """
        Returns (left, top, right, bottom) work area in screen coordinates.
        On Windows, this excludes the taskbar (SPI_GETWORKAREA).
        On other platforms, falls back to full screen.
        """
        try:
            if os.name == "nt":
                import ctypes
                from ctypes import wintypes

                SPI_GETWORKAREA = 0x0030

                class RECT(ctypes.Structure):
                    _fields_ = [("left", wintypes.LONG),
                                ("top", wintypes.LONG),
                                ("right", wintypes.LONG),
                                ("bottom", wintypes.LONG)]

                rect = RECT()
                ok = ctypes.windll.user32.SystemParametersInfoW(
                    SPI_GETWORKAREA, 0, ctypes.byref(rect), 0
                )
                if ok:
                    return int(rect.left), int(rect.top), int(rect.right), int(rect.bottom)
        except Exception as e:
            print(f"[WARN] Failed to get work area, using full screen: {e}")

        return 0, 0, int(self.screen_w), int(self.screen_h)


    # --------------------------------------------------------
    # Calibration target layout
    # --------------------------------------------------------
    def calib_targets(self):
        """Get calibration target points (13-point layout + optional 4 corners)."""
        margin = CALIB_MARGIN

        # --- NEW: use work-area instead of full screen ---
        left = self.work_left
        top = self.work_top
        right = self.work_right
        bottom = self.work_bottom
        w = self.work_w
        h = self.work_h

        # Helper to convert work-area relative to absolute screen coords
        def P(x_rel, y_rel):
            return (left + int(x_rel), top + int(y_rel))

        targets = [
            ("TOP LEFT",        P(margin,        margin)),
            ("TOP MIDDLE",      P(w // 2,       margin)),
            ("TOP RIGHT",       P(w - margin,   margin)),

            ("CENTER LEFT",     P(margin,       h // 2)),
            ("CENTER",          P(w // 2,       h // 2)),
            ("CENTER RIGHT",    P(w - margin,   h // 2)),

            ("BOTTOM LEFT",     P(margin,       h - margin)),
            ("BOTTOM MIDDLE",   P(w // 2,       h - margin)),
            ("BOTTOM RIGHT",    P(w - margin,   h - margin)),

            ("MID TOP-LEFT",    P(w // 4,       h // 4)),
            ("MID TOP-RIGHT",   P(3 * w // 4,   h // 4)),
            ("MID BOTTOM-LEFT", P(w // 4,       3 * h // 4)),
            ("MID BOTTOM-RIGHT",P(3 * w // 4,   3 * h // 4)),
        ]

        # --- NEW: add explicit corners to hit close button and true edges ---
        if ADD_CORNER_CALIB_POINTS:
            cm = CORNER_MARGIN
            targets.extend([
                ("CORNER TL", P(cm,     cm)),
                ("CORNER TR", P(w - cm, cm)),
                ("CORNER BL", P(cm,     h - cm)),
                ("CORNER BR", P(w - cm, h - cm)),
            ])

        if ADD_CORNER_CALIB_POINTS and ALLOW_TASKBAR_ACCESS:
            cm = CORNER_MARGIN
            targets.extend([
                ("SCREEN BL", (cm, self.screen_h - cm)),
                ("SCREEN BR", (self.screen_w - cm, self.screen_h - cm)),
            ])

        return targets
    
    # --------------------------------------------------------
    # Feature extraction helpers
    # --------------------------------------------------------
    def get_iris_gaze_offset(self, landmarks, frame_shape):
        """Extract normalized iris position relative to eye corners."""
        h, w = frame_shape[:2]

        try:
            left_outer = np.array(
                [landmarks[LEFT_EYE_OUTER].x * w, landmarks[LEFT_EYE_OUTER].y * h]
            )
            left_inner = np.array(
                [landmarks[LEFT_EYE_INNER].x * w, landmarks[LEFT_EYE_INNER].y * h]
            )
            left_iris = np.array(
                [landmarks[LEFT_IRIS_CENTER].x * w, landmarks[LEFT_IRIS_CENTER].y * h]
            )

            right_outer = np.array(
                [landmarks[RIGHT_EYE_OUTER].x * w, landmarks[RIGHT_EYE_OUTER].y * h]
            )
            right_inner = np.array(
                [landmarks[RIGHT_EYE_INNER].x * w, landmarks[RIGHT_EYE_INNER].y * h]
            )
            right_iris = np.array(
                [landmarks[RIGHT_IRIS_CENTER].x * w, landmarks[RIGHT_IRIS_CENTER].y * h]
            )

            left_eye_width = np.linalg.norm(left_inner - left_outer)
            right_eye_width = np.linalg.norm(right_inner - right_outer)

            if left_eye_width < 1 or right_eye_width < 1:
                return 0.0, 0.0

            left_center = (left_outer + left_inner) / 2
            right_center = (right_outer + right_inner) / 2

            left_h_ratio = (left_iris[0] - left_center[0]) / (left_eye_width / 2)
            right_h_ratio = (right_iris[0] - right_center[0]) / (right_eye_width / 2)
            offset_x = (left_h_ratio + right_h_ratio) / 2

            left_v_ratio = (left_iris[1] - left_center[1]) / (left_eye_width / 3)
            right_v_ratio = (right_iris[1] - right_center[1]) / (right_eye_width / 3)
            offset_y = (left_v_ratio + right_v_ratio) / 2

            offset_x = np.clip(offset_x, -1.0, 1.0)
            offset_y = np.clip(offset_y, -1.0, 1.0)

            return float(offset_x), float(offset_y)
        except Exception:
            return 0.0, 0.0

    def estimate_head_pose(self, landmarks, frame_shape):
        """Estimate head yaw and pitch from face landmarks."""
        h, w = frame_shape[:2]

        try:
            nose = np.array([landmarks[NOSE_TIP].x * w,     landmarks[NOSE_TIP].y * h])
            chin = np.array([landmarks[CHIN].x * w,         landmarks[CHIN].y * h])
            forehead = np.array([landmarks[FOREHEAD].x * w, landmarks[FOREHEAD].y * h])
            left_eye = np.array([landmarks[LEFT_EYE_OUTER].x * w,
                                 landmarks[LEFT_EYE_OUTER].y * h])
            right_eye = np.array([landmarks[RIGHT_EYE_OUTER].x * w,
                                  landmarks[RIGHT_EYE_OUTER].y * h])

            eye_center_x = (left_eye[0] + right_eye[0]) / 2
            eye_width = abs(right_eye[0] - left_eye[0])
            yaw = (nose[0] - eye_center_x) / (eye_width * 0.5) if eye_width > 1 else 0.0

            face_height = chin[1] - forehead[1]
            nose_ratio = (nose[1] - forehead[1]) / face_height if face_height > 1 else 0.5
            pitch = (nose_ratio - 0.6) * 3.0

            return float(np.clip(yaw, -1, 1)), float(np.clip(pitch, -1, 1))
        except Exception:
            return 0.0, 0.0

    def crop_face(self, frame, landmarks):
        """Crop face region from frame."""
        h, w, _ = frame.shape
        xs = [int(lm.x * w) for lm in landmarks]
        ys = [int(lm.y * h) for lm in landmarks]
        x_min, x_max = max(min(xs), 0), min(max(xs), w - 1)
        y_min, y_max = max(min(ys), 0), min(max(ys), h - 1)

        margin_x = int((x_max - x_min) * 0.2)
        margin_y = int((y_max - y_min) * 0.2)
        x_min = max(0, x_min - margin_x)
        x_max = min(w, x_max + margin_x)
        y_min = max(0, y_min - margin_y)
        y_max = min(h, y_max + margin_y)

        if x_max <= x_min or y_max <= y_min:
            return None
        return frame[y_min:y_max, x_min:x_max]

    def update_blink_logic(self, landmarks, t: float, suppress_actions: bool = False):
        """
        Update blink / EAR logic with:
        - adaptive EAR threshold
        - hysteresis (separate close/open thresholds)
        - short "guard" window to freeze cursor around blinks (prevents dip)

        If suppress_actions=True, we update state but DO NOT toggle pause/scroll/exit
        and we return no actions. Useful for calibration.
        """

        # Ensure attribute exists even if older checkpoints/objects are used
        if not hasattr(self, "blink_guard_until"):
            self.blink_guard_until = 0.0
        
        # --- ADAPTIVE blink guard based on recent FPS (prevents cursor dip around blinks) ---
        avg_frame_time = np.mean(self.frame_times) if self.frame_times else (1.0 / 30.0)
        current_fps = 1.0 / (avg_frame_time + 1e-6)

        # At 30fps -> ratio ~1; at 10fps -> ratio ~3
        fps_ratio = max(1.0, 30.0 / max(current_fps, 5.0))

        CLOSE_GUARD_BASE = 0.12  # Increased from 0.08 to catch "closing" dip
        OPEN_GUARD_BASE = 0.15  # slightly longer than before

        close_guard = min(0.25, CLOSE_GUARD_BASE * fps_ratio)
        open_guard = min(0.50, OPEN_GUARD_BASE * fps_ratio)

        # --- EAR helper ---
        def ear(top_idx, bottom_idx, left_idx, right_idx):
            vertical = abs(landmarks[top_idx].y - landmarks[bottom_idx].y)
            horizontal = abs(landmarks[left_idx].x - landmarks[right_idx].x)
            return vertical / (horizontal + 1e-6)

        left_ear = ear(LEFT_EYE_TOP, LEFT_EYE_BOTTOM, LEFT_EYE_OUTER, LEFT_EYE_INNER)
        right_ear = ear(RIGHT_EYE_TOP, RIGHT_EYE_BOTTOM, RIGHT_EYE_OUTER, RIGHT_EYE_INNER)
        curr_ear = 0.5 * (left_ear + right_ear)

        # --- Baseline EAR (only update when clearly open) ---
        if self.ear_baseline is None:
            self.ear_baseline = curr_ear

        # Dynamic threshold from baseline
        dyn_thr = self.ear_baseline * BLINK_EAR_FRACTION
        dyn_thr = max(BLINK_EAR_MIN, min(BLINK_EAR_MAX, dyn_thr))
        self.dynamic_blink_threshold = dyn_thr

        # Hysteresis:
        close_thr = dyn_thr
        open_thr = min(BLINK_EAR_MAX, dyn_thr * 1.15)

        # Determine closed/open with hysteresis
        if self.eye_closed:
            eye_closed_now = curr_ear < open_thr
        else:
            eye_closed_now = curr_ear < close_thr

        # Update baseline only when confidently open
        if not eye_closed_now and curr_ear > open_thr:
            self.ear_baseline = 0.95 * self.ear_baseline + 0.05 * curr_ear

        actions = []

        # Cursor freeze guard:
        # - freeze during closed
        # - and briefly after opening to avoid “rebound” frame noise
        freeze_cursor = eye_closed_now or (t < self.blink_guard_until)

        # --- Transition logic ---
        if not self.eye_closed and eye_closed_now:
            # Eyes just closed
            self.eye_closed = True
            self.eye_state_change_time = t
            # guard a tiny bit immediately (prevents “closing” dip)
            self.blink_guard_until = max(self.blink_guard_until, t + close_guard)

        elif self.eye_closed and not eye_closed_now:
            # Eyes just opened -> blink ended
            self.eye_closed = False

            # guard after opening (prevents 1-2 noisy frames from moving cursor)
            self.blink_guard_until = max(self.blink_guard_until, t + open_guard)

            if self.eye_state_change_time is not None:
                dur = t - self.eye_state_change_time
                self.last_blink_duration = dur
                self.last_blink_end_time = t

                if (not suppress_actions) and (dur >= BLINK_MIN_DUR):
                    # (1) EXIT (2-step): long blink to arm, short blink to confirm while armed
                    exit_armed = (t < self.exit_armed_until)

                    if exit_armed:
                        # While armed: ONLY a short blink confirms exit. Otherwise ignore (no click/pause/scroll).
                        if BLINK_MIN_DUR <= dur <= BLINK_LEFT_MAX_DUR:
                            actions.append("EXIT_CONFIRM")
                            self.exit_armed_until = 0.0
                        # If armed and not short: do nothing (prevents accidental pause/click while trying to exit)

                    else:
                        # Not armed: a long blink arms exit
                        if dur >= BLINK_EXIT_MIN_DUR:
                            self.exit_armed_until = t + EXIT_CONFIRM_WINDOW
                            actions.append("EXIT_ARM")

                    # If exit arm/confirm happened (or we're armed), do not trigger other actions for this blink
                    if actions or exit_armed:
                        pass
                    else:
                        # PAUSE TOGGLE REMOVED HERE (using dwell instead)

                        # (3) SCROLL toggle
                        if BLINK_SCROLL_TOGGLE_MIN_DUR <= dur < BLINK_SCROLL_TOGGLE_MAX_DUR:
                            self.scroll_mode = not self.scroll_mode
                            actions.append("SCROLL_TOGGLE")

                        # (4) LEFT click (shorter)
                        elif dur <= BLINK_LEFT_MAX_DUR:
                            if not self.scroll_mode:
                                actions.append("LEFT_CLICK")
                            else:
                                if self.last_screen_pos is not None:
                                    sx, sy = self.last_screen_pos
                                    center_y = self.work_top + (self.work_h / 2.0)
                                    dead = self.work_h * SCROLL_DEADZONE
                                    if sy < center_y - dead:
                                        actions.append("SCROLL_UP")
                                    elif sy > center_y + dead:
                                        actions.append("SCROLL_DOWN")

                        # (5) RIGHT click (longer, but not command-length)
                        elif dur <= BLINK_RIGHT_MAX_DUR:
                            if not self.scroll_mode:
                                actions.append("RIGHT_CLICK")
                            else:
                                self.scroll_mode = False
                                actions.append("SCROLL_TOGGLE")

            self.eye_state_change_time = None

        debug_info = {
            "ear": curr_ear,
            "dyn_thr": dyn_thr,
            "close_thr": close_thr,
            "open_thr": open_thr,
            "eye_closed": eye_closed_now,
            "baseline_ear": self.ear_baseline,
            "last_blink_dur": getattr(self, "last_blink_duration", 0.0),
            "scroll_mode": self.scroll_mode,
            "paused": self.paused,
            "exit_armed": (t < self.exit_armed_until),
            "exit_armed_remaining": max(0.0, self.exit_armed_until - t),
            "freeze_cursor": freeze_cursor,
            "freeze_remaining": max(0.0, self.blink_guard_until - t),
            "dwell_progress": max(0.0, t - self.dwell_start) if self.dwell_start > 0 else 0.0
        }

        self.blink_actions = actions
        return eye_closed_now, actions, debug_info
        
    def check_dwell_actions(self, sx, sy, t):
        """
        Check dwell zones:
        1. Top-Left -> Toggle Pause
        2. Bottom-Left -> Toggle Scroll Mode
        
        Returns a set of actions triggered: {"PAUSE_TOGGLE", "SCROLL_TOGGLE", ...}
        """
        triggered_actions = set()
        
        # --- 1. PAUSE (Top-Left) ---
        in_corner_tl = (sx < DWELL_CORNER_SIZE) and (sy < DWELL_CORNER_SIZE)
        
        if in_corner_tl:
            if self.dwell_start == 0.0:
                self.dwell_start = t
            elif t - self.dwell_start >= DWELL_TIME_THRESHOLD:
                if not self.dwell_triggered:
                    self.paused = not self.paused
                    triggered_actions.add("PAUSE_TOGGLE")
                    self.dwell_triggered = True
        else:
            self.dwell_start = 0.0
            self.dwell_triggered = False
            
        # --- 2. SCROLL MODE (Bottom-Left) ---
        # screen_h usually is 1080 etc. Bottom area checks Y > (H - size)
        # Using work_bottom is safer if we want to be above taskbar, 
        # but absolute screen bottom is also fine if we just want "The Corner".
        # Let's use screen_h for consistency with "Corners".
        in_corner_bl = (sx < DWELL_CORNER_SIZE) and (sy > (self.screen_h - DWELL_CORNER_SIZE))
        
        if in_corner_bl:
            if self.dwell_scroll_start == 0.0:
                self.dwell_scroll_start = t
            elif t - self.dwell_scroll_start >= DWELL_TIME_THRESHOLD:
                if not self.dwell_scroll_triggered:
                    self.scroll_mode = not self.scroll_mode
                    triggered_actions.add("SCROLL_TOGGLE")
                    self.dwell_scroll_triggered = True
        else:
            self.dwell_scroll_start = 0.0
            self.dwell_scroll_triggered = False
            
        return triggered_actions

    def is_blinking(self, landmarks):
        """
        Side-effect-free for calibration usage:
        detect eye-closed state but do NOT trigger actions/toggles.
        """
        eye_closed, _, _ = self.update_blink_logic(landmarks, time.time(), suppress_actions=True)
        return eye_closed

    # --------------------------------------------------------
    # Model inference / fusion
    # --------------------------------------------------------
    def model_infer(self, face_bgr):
        """Run model inference on face crop."""
        if getattr(self, "enable_gamma", False):
            face_bgr = adjust_gamma(face_bgr, gamma=1.5)
    
        img = cv2.resize(face_bgr, INPUT_SIZE)
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        img = img.astype(np.float32) / 255.0
        img = np.transpose(img, (2, 0, 1))
        tensor = torch.from_numpy(img).unsqueeze(0)

        # Use half precision on CUDA for faster inference
        if DEVICE.type == "cuda":
            tensor = tensor.to(DEVICE, dtype=torch.float16, non_blocking=True)
        else:
            tensor = tensor.to(DEVICE)

        tensor = normalize_single(tensor)

        with torch.no_grad():
            out = self.model(tensor)

        # convert back to float32 on CPU
        return out[0].float().cpu().numpy().tolist()

    def get_fused_gaze(self, face_crop, landmarks, frame_shape):
        """
        Combine model output with iris tracking and head pose compensation.
        Returns (x_cam, y_cam, (yaw, pitch)).
        """
        raw_x, raw_y = self.model_infer(face_crop)
        iris_x, iris_y = self.get_iris_gaze_offset(landmarks, frame_shape)
        yaw, pitch = self.estimate_head_pose(landmarks, frame_shape)

        # Compensate for head movement relative to reference pose (captured at CENTER point)
        if self.ref_head_pose is not None:
            ref_yaw, ref_pitch = self.ref_head_pose
            raw_x -= (yaw - ref_yaw) * HEAD_POSE_COMP_YAW
            raw_y -= (pitch - ref_pitch) * HEAD_POSE_COMP_PITCH

        fused_x = raw_x + iris_x * IRIS_WEIGHT
        fused_y = raw_y + iris_y * IRIS_WEIGHT

        return fused_x, fused_y, (yaw, pitch)

    # --------------------------------------------------------
    # Smoothing / mapping
    # --------------------------------------------------------
    def update_filters(self, t, x, y):
        """
        Adaptive smoothing:
        - At high FPS (~28-30): behaves like original core7 (same EMA_ALPHA, MIN_CUTOFF, BETA, deadzone).
        - At low FPS (~10-15): reduces lag by lowering EMA smoothing and increasing OneEuro responsiveness.
        """
        # --- Estimate dt/fps from timestamps passed in from UI loop ---
        if self.last_filter_t is None:
            self.last_filter_t = t
            dt = 1.0 / 30.0
        else:
            dt = t - self.last_filter_t
            self.last_filter_t = t
            if dt <= 0:
                dt = 1e-3

        fps_est = 1.0 / dt
        # Clamp to avoid extreme spikes influencing parameters
        fps_est = max(5.0, min(60.0, fps_est))

        # --- Only adapt when FPS is low; keep core7 feel when FPS is good ---
        FPS_OK = 25.0

        if fps_est >= FPS_OK:
            # Baseline core7 behavior
            deadzone = 10
            ema_alpha = EMA_ALPHA
            min_cut = MIN_CUTOFF
            beta = BETA
        else:
            # Scale responsiveness up as FPS drops
            # At 10 FPS: ratio ~3.0
            ratio = 30.0 / fps_est
            ratio = min(3.0, max(1.0, ratio))

            # Reduce EMA smoothing (lower alpha = more responsive)
            # Using exponent keeps EMA_ALPHA unchanged at 30 FPS.
            # At 10 FPS: exponent~3 -> alpha becomes ~EMA_ALPHA^3
            exponent = dt / (1.0 / 30.0)
            exponent = min(5.0, max(1.0, exponent))
            ema_alpha = pow(EMA_ALPHA, exponent)

            # Reduce deadzone so small movements still move the cursor at low FPS
            deadzone = 4

            # Make OneEuro less “laggy” by increasing cutoff and beta modestly
            min_cut = MIN_CUTOFF * ratio
            beta = BETA * ratio

        # --- Deadzone check (prevents micro-jitter) ---
        if self.ema_pos is not None:
            if abs(x - self.ema_pos[0]) < deadzone and abs(y - self.ema_pos[1]) < deadzone:
                return float(self.ema_pos[0]), float(self.ema_pos[1])

        # --- EMA ---
        if self.ema_pos is None:
            self.ema_pos = np.array([x, y], dtype=np.float32)
        else:
            self.ema_pos = (
                ema_alpha * self.ema_pos
                + (1.0 - ema_alpha) * np.array([x, y], dtype=np.float32)
            )

        ex, ey = float(self.ema_pos[0]), float(self.ema_pos[1])

        # --- OneEuro (update parameters dynamically) ---
        if self.filter_x is None:
            self.filter_x = OneEuroFilter(t, ex, min_cutoff=min_cut, beta=beta, d_cutoff=D_CUTOFF)
            self.filter_y = OneEuroFilter(t, ey, min_cutoff=min_cut, beta=beta, d_cutoff=D_CUTOFF)
            return ex, ey

        # Update live parameters (OneEuroFilter supports this)
        self.filter_x.min_cutoff = float(min_cut)
        self.filter_x.beta = float(beta)
        self.filter_y.min_cutoff = float(min_cut)
        self.filter_y.beta = float(beta)

        return self.filter_x.filter(t, ex), self.filter_y.filter(t, ey)

    def fit_rbf_mapping(self):
        """Fit RBF interpolation for calibration mapping."""
        src = np.array(self.calib_points, dtype=np.float64)
        dst = np.array(self.screen_points, dtype=np.float64)

        try:
            self.rbf_x = RBFInterpolator(
                src, dst[:, 0], kernel="thin_plate_spline", smoothing=RBF_SMOOTHING
            )
            self.rbf_y = RBFInterpolator(
                src, dst[:, 1], kernel="thin_plate_spline", smoothing=RBF_SMOOTHING
            )
            self.compute_calibration_errors()
            return True
        except Exception as e:
            print(f"[WARN] RBF fitting failed: {e}")
            return self.fit_polynomial_mapping()

    def fit_polynomial_mapping(self):
        """Fallback polynomial mapping (3rd order)."""
        src = np.array(self.calib_points, dtype=np.float32)
        dst = np.array(self.screen_points, dtype=np.float32)

        x, y = src[:, 0], src[:, 1]
        X = np.stack(
            [
                np.ones_like(x),
                x,
                y,
                x * x,
                x * y,
                y * y,
                x * x * x,
                x * x * y,
                x * y * y,
                y * y * y,
            ],
            axis=1,
        )

        a, *_ = np.linalg.lstsq(X, dst[:, 0], rcond=None)
        b, *_ = np.linalg.lstsq(X, dst[:, 1], rcond=None)
        self.poly_coeffs = (a, b)
        return True

    def compute_calibration_errors(self):
        """Compute residual errors at calibration points."""
        self.calib_errors = []
        for raw_pt, screen_pt in zip(self.calib_points, self.screen_points):
            predicted = self.apply_mapping(raw_pt[0], raw_pt[1], skip_correction=True)
            self.calib_errors.append(
                {
                    "screen": screen_pt,
                    "error": (
                        screen_pt[0] - predicted[0],
                        screen_pt[1] - predicted[1],
                    ),
                }
            )

    # --------------------------------------------------------
    # NEW: helper to clamp to work-area (taskbar-safe)
    # --------------------------------------------------------
    def clamp_to_work_area(self, sx, sy):
        sx = max(self.work_left, min(self.work_right - 1, float(sx)))
        sy = max(self.work_top,  min(self.work_bottom - 1, float(sy)))
        return sx, sy
    
    def clamp_to_full_screen(self, sx, sy):
        sx = max(0, min(self.screen_w - 1, float(sx)))
        sy = max(0, min(self.screen_h - 1, float(sy)))
        return sx, sy
    
    def clamp_cursor(self, sx, sy):
        """
        Default: clamp to work-area (prevents drifting under taskbar).
        If ALLOW_TASKBAR_ACCESS is enabled and the predicted y is near the bottom,
        allow full-screen so user can access taskbar.
        """
        if not ALLOW_TASKBAR_ACCESS:
            return self.clamp_to_work_area(sx, sy)

        # If user is trying to go to the very bottom, allow taskbar access
        if float(sy) >= (self.work_bottom - TASKBAR_ENTER_MARGIN_PX):
            return self.clamp_to_full_screen(sx, sy)

        return self.clamp_to_work_area(sx, sy)

    def apply_local_correction(self, sx, sy):
        """Apply distance-weighted error correction near calibration points."""
        if not self.calib_errors:
            return sx, sy

        total_weight = 0.0
        correction_x, correction_y = 0.0, 0.0

        for entry in self.calib_errors:
            dist = np.sqrt(
                (sx - entry["screen"][0]) ** 2
                + (sy - entry["screen"][1]) ** 2
            )
            sigma = self.work_w / 4
            weight = np.exp(-dist ** 2 / (2 * sigma ** 2))
            correction_x += weight * entry["error"][0]
            correction_y += weight * entry["error"][1]
            total_weight += weight

        if total_weight > 0.0:
            sx += (correction_x / total_weight) * 0.5
            sy += (correction_y / total_weight) * 0.5

        return sx, sy

    def apply_mapping(self, x, y, skip_correction: bool = False):
        """Map raw model outputs to screen coordinates."""
        if USE_RBF_MAPPING and self.rbf_x is not None:
            point = np.array([[x, y]], dtype=np.float64)
            sx = float(self.rbf_x(point).item())
            sy = float(self.rbf_y(point).item())
        elif self.poly_coeffs is not None:
            a, b = self.poly_coeffs
            phi = np.array(
                [1, x, y, x * x, x * y, y * y, x * x * x, x * x * y, x * y * y, y * y * y],
                dtype=np.float32,
            )
            sx, sy = float(phi @ a), float(phi @ b)
        else:
            return x, y

        if not skip_correction and self.calib_errors:
            sx, sy = self.apply_local_correction(sx, sy)

        return sx, sy

    # --------------------------------------------------------
    # Calibration utilities
    # --------------------------------------------------------
    def compute_robust_average(self, buffer):
        """Compute robust average with outlier rejection."""
        arr = np.array(buffer)
        median = np.median(arr, axis=0)
        distances = np.linalg.norm(arr - median, axis=1)
        mask = distances < (np.mean(distances) + 2 * np.std(distances))
        return np.mean(arr[mask], axis=0) if np.sum(mask) >= 3 else median

    def reset_calibration(self):
        """Reset calibration state."""
        self.calibrated = False
        self.rbf_x = None
        self.rbf_y = None
        self.poly_coeffs = None
        self.calib_points.clear()
        self.screen_points.clear()
        self.calib_errors.clear()
        self.ref_head_pose = None
        self.filter_x = None
        self.filter_y = None
        self.ema_pos = None
        self.blink_history.clear()
        self.paused = False
        self.exit_armed_until = 0.0
        self.scroll_mode = False
        # --- reset blink/adaptive state too ---
        self.ear_baseline = None
        self.dynamic_blink_threshold = BLINK_THRESHOLD
        self.eye_closed = False
        self.eye_state_change_time = None
        self.last_blink_end_time = 0.0
        self.last_blink_duration = 0.0
        self.blink_actions = []
        self.blink_guard_until = 0.0

    # --------------------------------------------------------
    # FPS utility
    # --------------------------------------------------------
    def get_fps(self):
        """Calculate current FPS based on last ~30 frames."""
        curr_time = time.time()
        self.frame_times.append(curr_time - self.prev_time)
        if len(self.frame_times) > 30:
            self.frame_times.pop(0)
        self.prev_time = curr_time
        return 1.0 / (np.mean(self.frame_times) + 1e-6)
