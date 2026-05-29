import cv2
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
import numpy as np
import tkinter as tk
from tkinter import messagebox
from tkinter import ttk
from PIL import Image, ImageTk, ImageDraw
import threading
import time
import os
from splashscreen import CinematicSplashScreen
import pyautogui
import time as time_module 
try:
    from pygrabber.dshow_graph import FilterGraph
    PYGRABBER_AVAILABLE = True
except ImportError:
    PYGRABBER_AVAILABLE = False
import platform
from core import LightSensor
from core import (
    GazeTracker,
    load_gaze_model,
    DEVICE,
    CALIB_MARGIN,
    FRAMES_PER_CALIB_POINT,
    FRAMES_PER_CALIB_POINT_DIM,
    USE_RBF_MAPPING,
)

# App states
STATE_SPLASH = "splash"
STATE_PRECALIB = "precalib"
STATE_CALIBRATING = "calibrating"
STATE_TRACKING = "tracking"

# Target FPS for tracking thread.
TARGET_FPS = 30

# Scroll step for pyautogui.scroll()
SCROLL_STEP = 280

# ============================================================
# LOGO PATHS 
# ============================================================
HEADER_IMAGE_PATH = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "assets", "cover.png")

# ============================================================
# COLOR PALETTE (Dark / Teal Theme)
# ============================================================
COLOR_BG = "#0f172a"              # Deep charcoal/slate background
COLOR_CARD_BG = "#1e293b"         # Slightly lighter slate for cards
COLOR_PRIMARY_TEAL = "#2dd4bf"    # Primary teal accent (unchanged)
COLOR_TEAL_MEDIUM = "#99f6e4"     # Medium teal (restored for compatibility)
COLOR_TEAL_DARK = "#0f766e"       # Darker teal for interactions
COLOR_TEAL_GLOW = "#ccfbf1"       # Light teal for glow effects (text/icons)
COLOR_BORDER = "#334155"          # Subtle border color

COLOR_TEXT_WHITE = "#f8fafc"      # Primary white text
COLOR_TEXT_GRAY = "#94a3b8"       # Secondary gray text

COLOR_SUCCESS = "#4ade80"         # Bright green for success text/icons
COLOR_SUCCESS_BG = "#14532d"      # Dark green background (subtle tint)
COLOR_ERROR = "#f87171"           # Bright red for error text/icons
COLOR_ERROR_BG = "#7f1d1d"        # Dark red background (subtle tint)

# Font constants for consistency
FONT_TITLE = ("Segoe UI", 24, "bold")
FONT_HEADER = ("Segoe UI", 16, "bold")
FONT_BODY = ("Segoe UI", 11)
FONT_BODY_BOLD = ("Segoe UI", 11, "bold")
FONT_SMALL = ("Segoe UI", 9)

# ============================================================
# LAYOUT & SPACING CONSTANTS
# ============================================================
PAD_OUTER = 30
PAD_CARD = 20
PAD_SECTION = 15
PAD_ITEM = 10
GRID_WEIGHT_CAMERA = 3
GRID_WEIGHT_CHECKLIST = 1

# ============================================================
# MEDIAPIPE WRAPPER (API Compatibility Layer)
# ============================================================

class MediaPipeFaceLandmarkerWrapper:
    """
    Wrapper to maintain backward compatibility with the old mediapipe.solutions API.
    Converts new FaceLandmarker API results to old FaceMesh format.
    Falls back to OpenCV for face detection if model unavailable.
    """
    def __init__(self, face_landmarker=None):
        self.face_landmarker = face_landmarker
        self.use_opencv = face_landmarker is None
        
        if self.use_opencv:
            print("[INFO] Using OpenCV face detection as fallback")
            self.face_cascade = cv2.CascadeClassifier(
                cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
            )
    
    def process(self, rgb_image):
        """
        Process an RGB image and return results in old API format.
        
        Args:
            rgb_image: numpy array in RGB format (H, W, 3)
        
        Returns:
            Object with .multi_face_landmarks attribute (list of landmarks for each face)
        """
        if self.use_opencv:
            return self._process_with_opencv(rgb_image)
        else:
            return self._process_with_mediapipe(rgb_image)
    
    def _process_with_mediapipe(self, rgb_image):
        """Process with MediaPipe FaceLandmarker"""
        # Convert numpy array to MediaPipe Image
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_image)
        
        # Process with new API
        result = self.face_landmarker.detect(mp_image)
        
        # Convert to old API format
        class LegacyResults:
            def __init__(self, landmarks_list):
                self.multi_face_landmarks = []
                for face_landmarks in landmarks_list:
                    # Create a legacy format landmark
                    class LegacyFaceLandmarks:
                        def __init__(self, landmarks):
                            self.landmark = landmarks
                    self.multi_face_landmarks.append(LegacyFaceLandmarks(face_landmarks))
        
        return LegacyResults(result.face_landmarks)
    
    def _process_with_opencv(self, rgb_image):
        """Process with OpenCV Haar Cascade as fallback"""
        # Convert RGB to BGR for OpenCV
        bgr_image = cv2.cvtColor(rgb_image, cv2.COLOR_RGB2BGR)
        
        # Detect faces
        faces = self.face_cascade.detectMultiScale(bgr_image, 1.3, 5)
        
        # Create simple landmarks from face bounding boxes
        class SimpleLandmark:
            def __init__(self, x, y):
                self.x = x
                self.y = y
                self.z = 0
        
        class LegacyResults:
            def __init__(self, landmarks_list):
                self.multi_face_landmarks = landmarks_list
        
        landmarks_list = []
        if len(faces) > 0:
            # Use the first detected face
            x, y, w, h = faces[0]
            h_img, w_img = bgr_image.shape[:2]
            
            # Create simplified landmarks from face box
            face_landmarks = []
            # Create landmarks around the face
            face_landmarks.append(SimpleLandmark(x / w_img, y / h_img))  # top-left
            face_landmarks.append(SimpleLandmark((x + w) / w_img, y / h_img))  # top-right
            face_landmarks.append(SimpleLandmark(x / w_img, (y + h) / h_img))  # bottom-left
            face_landmarks.append(SimpleLandmark((x + w) / w_img, (y + h) / h_img))  # bottom-right
            face_landmarks.append(SimpleLandmark((x + w/2) / w_img, (y + h/2) / h_img))  # center
            
            # Add more landmarks to match expected count
            for i in range(3):
                face_landmarks.append(SimpleLandmark((x + w/4 + i*w/8) / w_img, (y + h/3) / h_img))
            
            class LegacyFaceLandmarks:
                def __init__(self, landmarks):
                    self.landmark = landmarks
            
            landmarks_list.append(LegacyFaceLandmarks(face_landmarks))
        
        return LegacyResults(landmarks_list)

# ============================================================
# FACE POSITION GUIDE (pre-calibration)
# ============================================================

class FacePositionGuide:
    """
    Semi-transparent face silhouette overlay to help users position their face.
    """

    def __init__(self, width, height):
        self.width = width
        self.height = height

        self.face_width_ratio = 0.45
        self.face_height_ratio = 0.75

        self._create_guide_overlay()

    def _create_guide_overlay(self):
        self.overlay = np.zeros((self.height, self.width, 4), dtype=np.uint8)

        center_x = self.width // 2
        center_y = self.height // 2

        face_width = int(self.width * self.face_width_ratio)
        face_height = int(self.height * self.face_height_ratio)

        # Face oval outline
        for thickness in range(3, 0, -1):
            alpha = int(180 * (thickness / 3.0))
            cv2.ellipse(
                self.overlay,
                (center_x, center_y),
                (face_width // 2, face_height // 2),
                0,
                0,
                360,
                (255, 255, 255, alpha),
                thickness + 1,
            )

        # Eye crosshairs
        line_length = 15
        line_alpha = 120

        eye_y = center_y - int(face_height * 0.15)
        eye_offset_x = int(face_width * 0.25)

        def draw_cross(cx):
            cv2.line(
                self.overlay,
                (cx - line_length, eye_y),
                (cx + line_length, eye_y),
                (255, 255, 255, line_alpha),
                1,
            )
            cv2.line(
                self.overlay,
                (cx, eye_y - line_length),
                (cx, eye_y + line_length),
                (255, 255, 255, line_alpha),
                1,
            )

        draw_cross(center_x - eye_offset_x)
        draw_cross(center_x + eye_offset_x)

    def apply_overlay(self, frame):
        # 1. Work directly in BGR to avoid expensive cvtColor calls
        # The overlay is RGBA, so we separate color (RGB) and alpha
        
        # Get overlay color (RGB) and alpha mask
        overlay_bgr = self.overlay[:, :, :3]
        # Convert RGB overlay to BGR for OpenCV
        overlay_bgr = cv2.cvtColor(overlay_bgr, cv2.COLOR_RGB2BGR)
        
        # Extract alpha channel and normalize to 0.0 - 1.0
        alpha = self.overlay[:, :, 3] / 255.0
        
        # Expand alpha to 3 channels for multiplication (H, W) -> (H, W, 3)
        alpha_3ch = np.dstack((alpha, alpha, alpha))
        
        # 2. Vectorized Weighted Blending (NumPy is much faster than loops)
        # Formula: Output = (Overlay * Alpha) + (Frame * (1 - Alpha))
        
        # We perform the math using floats, then cast back to uint8
        blended = (overlay_bgr * alpha_3ch + frame * (1.0 - alpha_3ch))
        
        return blended.astype(np.uint8)

    def check_face_position(self, face_landmarks, frame_shape, tolerance=0.15):
        if face_landmarks is None:
            return False, "No face detected"

        h, w = frame_shape[:2]
        xs = [lm.x * w for lm in face_landmarks]
        ys = [lm.y * h for lm in face_landmarks]

        x_min, x_max = min(xs), max(xs)
        y_min, y_max = min(ys), max(ys)

        face_center_x = (x_min + x_max) / 2
        face_center_y = (y_min + y_max) / 2
        face_w = x_max - x_min
        face_h = y_max - y_min

        guide_center_x = w // 2
        guide_center_y = h // 2

        dx = abs(face_center_x - guide_center_x) / w
        dy = abs(face_center_y - guide_center_y) / h

        expected_width = w * self.face_width_ratio
        expected_height = h * self.face_height_ratio
        size_ratio_w = face_w / expected_width
        size_ratio_h = face_h / expected_height

        if dx > tolerance:
            return (False, "Move right" if face_center_x < guide_center_x else "Move left")
        if dy > tolerance:
            return (False, "Move down" if face_center_y < guide_center_y else "Move up")
        if size_ratio_w < 0.40 or size_ratio_h < 0.40:
            return False, "Move closer"
        if size_ratio_w > 1.5 or size_ratio_h > 1.5:
            return False, "Move back"

        return True, "Perfect!"


# ============================================================
# UI PIECES
# ============================================================

class ModelLoadingSplashScreen(CinematicSplashScreen):
    """Extended splash screen that loads the model while playing the GIF."""
    
    def __init__(self, root, video_path, on_complete_callback):
        self.model = None
        self.loading_complete = False
        self._original_callback = on_complete_callback
        
        # Start model loading in background
        self.load_thread = threading.Thread(target=self._load_model, daemon=True)
        self.load_thread.start()
        
        # Initialize parent with our wrapper callback
        super().__init__(root, video_path, self._on_animation_complete)
    
    def _load_model(self):
        try:
            self.model = load_gaze_model()
            self.loading_complete = True
        except Exception as e:
            print(f"[ERROR] Failed to load model: {e}")
            self.model = None
            self.loading_complete = True
    
    def _on_animation_complete(self):
        """Called when GIF animation finishes (after root is destroyed by parent)."""
        # Wait for model to finish loading if animation ended first
        if not self.loading_complete:
            self.load_thread.join()
        
        if self.model is None:
            temp_root = tk.Tk()
            temp_root.withdraw()
            messagebox.showerror("Error", "Failed to load model. Check checkpoint path.")
            temp_root.destroy()
            return
        
        # Pass model to callback - note: root was destroyed, callback must create new one
        self._original_callback(self.model)

class PreCalibrationScreen:
    """Pre-calibration UI: camera preview + face guide."""

    def __init__(self, root, cap, face_mesh, gaze_tracker, on_start_calibration, set_camera_callback=None):        
        self.root = root
        self.cap = cap
        self.face_mesh = face_mesh
        self.gaze_tracker = gaze_tracker  # Store it
        self.on_start_calibration = on_start_calibration
        self.set_camera_callback = set_camera_callback
        self.light_sensor = LightSensor()

        self.root.title("GLANCE")
        window_w, window_h = 954, 826
        sw = self.root.winfo_screenwidth()
        sh = self.root.winfo_screenheight()
        x = (sw - window_w) // 2
        y = (sh - window_h) // 2
        self.root.geometry(f"{window_w}x{window_h}+{x}+{y}")
        self.root.configure(bg=COLOR_BG)

        self.width_cam, self.height_cam = 600, 400  
        self.face_guide = FacePositionGuide(self.width_cam, self.height_cam)
        self.show_guide = True

        self.face_positioned = False
        self.position_message = "Position your face in the oval"
        
        # Checklist state tracking
        self.checklist_states = {
            'face_centered': False,
            'good_lighting': False,
            'no_backlight': True,   # Always fulfilled
            'no_reflections': True  # Always fulfilled
        }
        
        # Checklist UI references (will be set in _build_ui)
        self.checklist_frames = {}
        self.checklist_icons = {}
        self.checklist_labels = {}
        
        # Logo images (keep references to prevent garbage collection)
        self.uni_logo_img = None
        self.project_logo_img = None
        
        # Guide info screen reference
        self.guide_info_screen = None
        self.main_container = None  # Store main container for show/hide
        
        # Load header image
        self.header_img_original = None
        self.header_photo = None
        if os.path.exists(HEADER_IMAGE_PATH):
            try:
                self.header_img_original = Image.open(HEADER_IMAGE_PATH)
            except Exception as e:
                print(f"[ERROR] Could not load header image: {e}")

        self._build_ui()

        # FORCE RE-OPEN of the initial camera.
        # This is critical because get_available_cameras() (if using OpenCV fallback)
        # scans/opens/closes devices, which can corrupt the existing self.cap handle
        # passed from EyeMouseApp on some Windows drivers.
        # By re-opening it here, we ensure we have a fresh, valid handle matching the UI.
        if hasattr(self, 'camera_list') and self.camera_list:
            initial_idx = self.camera_list[0][0]
            print(f"[PRECALIB] forcing initial camera switch to {initial_idx}")
            self._switch_camera_thread(initial_idx)

        # Camera-only FPS estimate (NOT UI FPS)
        self._cam_last_t = None
        self._cam_fps_ema = None
        self._cam_fps_alpha = 0.2  # smoothing factor (0.1–0.3 is fine)

        self.running = True
        self.update_video()
       

    def _build_ui(self):
        """Build the modern pre-calibration UI using Grid layout."""
        # Main container with 3-row generic grid
        main = tk.Frame(self.root, bg=COLOR_BG)
        main.pack(fill="both", expand=True, padx=PAD_OUTER, pady=PAD_OUTER)
        self.main_container = main

        # Configure main grid rows
        # Row 0: Header (fixed)
        # Row 1: Content (expands)
        # Row 2: Footer (fixed)
        main.grid_rowconfigure(0, weight=0)
        main.grid_rowconfigure(1, weight=1)
        main.grid_rowconfigure(2, weight=0)
        main.grid_columnconfigure(0, weight=1)

        # ==================== HEADER SECTION (Row 0) ====================
        # Responsive Header Image Frame
        header_frame = tk.Frame(main, bg="black")
        header_frame.grid(row=0, column=0, sticky="ew", pady=(0, PAD_SECTION))
        
        self.header_canvas = tk.Canvas(header_frame, bg="black", highlightthickness=0)
        self.header_canvas.pack(fill="both", expand=True)
        header_frame.bind("<Configure>", self._update_header_image)

        # ==================== MAIN CONTENT SECTION (Row 1) ====================
        content_frame = tk.Frame(main, bg=COLOR_BG)
        content_frame.grid(row=1, column=0, sticky="nsew", pady=(0, PAD_SECTION))
        
        # Configure content columns (Camera vs Checklist)
        content_frame.grid_columnconfigure(0, weight=GRID_WEIGHT_CAMERA)    # Camera
        content_frame.grid_columnconfigure(1, weight=GRID_WEIGHT_CHECKLIST) # Checklist
        content_frame.grid_rowconfigure(0, weight=1) # Full height

        # --- Camera Card (Col 0) ---
        # Card container with subtle border
        camera_card = tk.Frame(content_frame, bg=COLOR_CARD_BG, highlightbackground=COLOR_BORDER, highlightthickness=1, padx=PAD_CARD, pady=PAD_CARD)
        camera_card.grid(row=0, column=0, sticky="nsew", padx=(0, PAD_SECTION))
        
        # Camera internal grid
        camera_card.grid_columnconfigure(0, weight=1)
        camera_card.grid_rowconfigure(1, weight=1) # Canvas expands
        
        # 1. Camera Header
        cam_header = tk.Frame(camera_card, bg=COLOR_CARD_BG)
        cam_header.grid(row=0, column=0, sticky="ew", pady=(0, PAD_ITEM))
        
        tk.Label(cam_header, text="Camera Preview", font=FONT_HEADER, bg=COLOR_CARD_BG, fg=COLOR_TEXT_WHITE).pack(side="left")
        
        # --- Camera Selector Area (Right Aligned) ---
        selector_frame = tk.Frame(cam_header, bg=COLOR_CARD_BG)
        selector_frame.pack(side="right")

        # Custom style for Combobox to match dark theme (as much as possible)
        style = ttk.Style()
        style.theme_use('clam') # 'clam' usually allows more color customization
        style.configure("Dark.TCombobox", 
                        fieldbackground=COLOR_CARD_BG,
                        background=COLOR_BG,
                        foreground="white",
                        darkcolor=COLOR_BG,
                        lightcolor=COLOR_BG,
                        selectbackground=COLOR_PRIMARY_TEAL,
                        selectforeground="black",
                        bordercolor=COLOR_BORDER,
                        arrowcolor="white")
        style.map("Dark.TCombobox", fieldbackground=[('readonly', COLOR_CARD_BG)])

        # Camera Dropdown
        self.cam_combo = ttk.Combobox(selector_frame, style="Dark.TCombobox", state="readonly", width=25)
        self.cam_combo.pack(side="left", padx=(0, 5))
        self.cam_combo.bind("<<ComboboxSelected>>", self._on_camera_selected)

        # Refresh Button (Small icon or text)
        btn_refresh = tk.Button(selector_frame, text="⟳", font=("Segoe UI", 10, "bold"), 
                                bg=COLOR_CARD_BG, fg=COLOR_PRIMARY_TEAL,
                                activebackground=COLOR_CARD_BG, activeforeground="white",
                                bd=0, cursor="hand2", command=self.refresh_cameras)
        btn_refresh.pack(side="left")
        
        # Initialize camera list
        self.current_cam_index = 0
        self.refresh_cameras()

        # 2. Camera Canvas (Centered in its cell)
        # Using a dark background for the canvas
        self.cam_canvas = tk.Canvas(camera_card, width=self.width_cam, height=self.height_cam, bg="#000000", highlightbackground=COLOR_BORDER, highlightthickness=1)
        self.cam_canvas.grid(row=1, column=0) 
        
        # 3. Status Label
        self.lbl_status = tk.Label(camera_card, text="Initializing...", font=FONT_BODY, bg=COLOR_CARD_BG, fg=COLOR_TEXT_WHITE)
        self.lbl_status.grid(row=2, column=0, pady=(PAD_ITEM, 0))

        # --- Checklist Card (Col 1) ---
        checklist_card = tk.Frame(content_frame, bg=COLOR_CARD_BG, highlightbackground=COLOR_BORDER, highlightthickness=1, padx=PAD_CARD, pady=PAD_CARD)
        checklist_card.grid(row=0, column=1, sticky="nsew") # Full height alignment
        
        # Checklist title
        tk.Label(checklist_card, text="Checklist", font=FONT_HEADER, bg=COLOR_CARD_BG, fg=COLOR_TEXT_WHITE).pack(anchor="w", pady=(0, PAD_CARD))
        
        # Checklist items container
        checklist_container = tk.Frame(checklist_card, bg=COLOR_CARD_BG)
        checklist_container.pack(fill="x")

        checklist_items = [
            ("face_centered", "Face centered", "In oval guide"),
            ("good_lighting", "Good lighting", "On your face"),
            ("no_backlight", "No backlight", "Behind you"),
            ("no_reflections", "No reflections", "On glasses"),
        ]
        
        for item_id, title, subtitle in checklist_items:
            self._create_checklist_item(checklist_container, item_id, title, subtitle)

        # ==================== FOOTER SECTION (Row 2) ====================
        button_frame = tk.Frame(main, bg=COLOR_BG)
        button_frame.grid(row=2, column=0, sticky="ew")
        
        # Guide Info Button (Secondary - Dark with Outline)
        self.btn_guide_info = tk.Button(button_frame, text="Guide Info", font=FONT_BODY, bg=COLOR_CARD_BG, fg=COLOR_TEXT_WHITE, 
                                        activebackground=COLOR_BORDER, activeforeground=COLOR_TEXT_WHITE, relief="solid", bd=0, 
                                        highlightthickness=1, highlightbackground=COLOR_BORDER,
                                        padx=25, pady=12, cursor="hand2", command=self.show_guide_info)
        self.btn_guide_info.pack(side="left", padx=(0, PAD_SECTION))
        
        # Start Calibration Button (Primary - Teal)
        self.btn_start = tk.Button(button_frame, text="Begin Calibration", font=FONT_BODY_BOLD, bg=COLOR_PRIMARY_TEAL, fg="#000000",
                                   activebackground=COLOR_TEAL_MEDIUM, activeforeground="#000000", relief="flat", bd=0, 
                                   padx=80, pady=14, cursor="hand2", command=self.start_calibration)
        self.btn_start.pack(side="left", fill="x", expand=True)

    def get_available_cameras(self):
        """
        Detect available cameras. 
        Returns list of (index, name).
        Uses pygrabber if available (Windows), otherwise simplistic OpenCV index scan.
        """
        cameras = []
        
        # Method 1: PyGrabber (DirectShow) - Best for Windows
        if PYGRABBER_AVAILABLE and platform.system() == "Windows":
            try:
                graph = FilterGraph()
                devices = graph.get_input_devices()
                for idx, name in enumerate(devices):
                    cameras.append((idx, name))
                print(f"[PRECALIB] PyGrabber returned: {cameras}")
                return cameras
            except Exception as e:
                print(f"[WARN] PyGrabber scan failed: {e}")

        # Method 2: OpenCV Index Scan (Fallback)
        # Scan indices 0-5
        for i in range(5):
            # Check if we can open it
            cap = cv2.VideoCapture(i, cv2.CAP_DSHOW)
            if cap.isOpened():
                ret, _ = cap.read()
                if ret:
                    cameras.append((i, f"Camera {i}"))
                cap.release()
            else:
                pass
        
        if not cameras:
            cameras.append((0, "Default Camera")) # Fallback
            
        return cameras

    def refresh_cameras(self):
        """Scan for cameras and update dropdown."""
        self.camera_list = self.get_available_cameras()
        display_values = [name for idx, name in self.camera_list]
        self.cam_combo['values'] = display_values
        
        # Try to select current index if possible, else 0
        current_name = None
        for idx, name in self.camera_list:
            if idx == self.current_cam_index:
                current_name = name
                break
        
        if current_name:
            self.cam_combo.set(current_name)
        elif display_values:
            self.cam_combo.current(0)
            self.current_cam_index = self.camera_list[0][0]

    def _on_camera_selected(self, event):
        """Handle camera switch."""
        selected_name = self.cam_combo.get()
        new_index = 0
        for idx, name in self.camera_list:
            if name == selected_name:
                new_index = idx
                break
        
        if new_index == self.current_cam_index:
            return

        print(f"[INFO] Switching to camera index {new_index}...")
        self.current_cam_index = new_index
        
        # Run switch in separate thread to avoid UI freeze if slow
        threading.Thread(target=self._switch_camera_thread, args=(new_index,), daemon=True).start()

    def _switch_camera_thread(self, index):
        """Open new camera and update safely. Tries multiple backends."""
        try:
            # Release old camera FIRST to avoid 'device busy' errors
            if self.cap:
                self.cap.release()
            
            # Short pause to let the driver clean up
            time.sleep(0.5)

            new_cap = None
            # Try DSHOW first (fastest on Windows), then MSMF as fallback
            for backend_name, backend in [("DSHOW", cv2.CAP_DSHOW), ("MSMF", cv2.CAP_MSMF)]:
                print(f"[INFO] Trying {backend_name} for camera {index}...")
                cap = cv2.VideoCapture(index, backend)
                cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
                cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
                cap.set(cv2.CAP_PROP_FPS, 30)
                 
                if cap.isOpened():
                    # Test read a frame
                    ret, frame = cap.read()
                    if ret and frame is not None:
                        new_cap = cap
                        print(f"[INFO] Success with {backend_name}")
                        break
                    else:
                        print(f"[WARN] {backend_name} opened but read failed")
                        cap.release()
                else:
                    print(f"[WARN] {backend_name} failed to open")

            if new_cap and new_cap.isOpened():
                # Update reference in this screen
                self.cap = new_cap
                # Update reference in main App via callback
                if self.set_camera_callback:
                    self.set_camera_callback(new_cap)
                
                print(f"[INFO] Camera switched to index {index}")
            else:
                print(f"[ERROR] Could not open camera {index} with any backend")
                
        except Exception as e:
            print(f"[ERROR] Camera switch failed: {e}")
    
    def _update_header_image(self, event):
        """Resize header image to fit width while maintaining aspect ratio."""
        if not self.header_img_original:
            return
            
        w = event.width
        if w < 10: return
        
        # Calculate new height based on aspect ratio
        orig_w, orig_h = self.header_img_original.size
        aspect_ratio = orig_h / orig_w
        new_h = int(w * aspect_ratio)
        
        # Avoid redundant resizing
        if hasattr(self, "_last_header_size") and self._last_header_size == (w, new_h):
            return
        self._last_header_size = (w, new_h)
        
        try:
            # Resize
            resized = self.header_img_original.resize((w, new_h), Image.LANCZOS)
            self.header_photo = ImageTk.PhotoImage(resized)
            
            # Update canvas height and image
            self.header_canvas.config(height=new_h)
            self.header_canvas.delete("all")
            self.header_canvas.create_image(0, 0, image=self.header_photo, anchor="nw")
        except Exception as e:
            print(f"[ERROR] Resizing header failed: {e}")

    def _load_logo(self, path, size=(50, 50), fallback_color="#2dd4bf"):
        """Load a logo image or create a colored placeholder if not found."""
        try:
            if os.path.exists(path):
                img = Image.open(path).resize(size, Image.LANCZOS)
                return ImageTk.PhotoImage(img)
        except Exception:
            pass
        
        # Create a rounded placeholder square
        img = Image.new("RGBA", size, (0, 0, 0, 0))
        draw = ImageDraw.Draw(img)
        # Convert hex color to RGB
        hex_color = fallback_color.lstrip('#')
        rgb = tuple(int(hex_color[i:i+2], 16) for i in (0, 2, 4))
        draw.rounded_rectangle([0, 0, size[0]-1, size[1]-1], radius=10, fill=rgb)
        return ImageTk.PhotoImage(img)
    
    def _create_checklist_item(self, parent, item_id, title, subtitle):
        """Create a checklist item with dark-themed subtle tint based on status."""
        is_fulfilled = self.checklist_states.get(item_id, False)
        
        # Dark theme tints for success/error
        bg_color = COLOR_SUCCESS_BG if is_fulfilled else COLOR_ERROR_BG
        icon_color = COLOR_SUCCESS if is_fulfilled else COLOR_ERROR
        # Make the background effectively dark but tinted - might need explicit dark hex if BG constants are too bright
        # Using specific dark tints for checklist cards to avoid harsh blocks
        bg_color = "#14532d" if is_fulfilled else "#450a0a" # Darker Green / Darker Red
        
        # Item frame (Card style)
        item_frame = tk.Frame(parent, bg=bg_color, padx=15, pady=12, highlightbackground=bg_color, highlightthickness=0)
        item_frame.pack(fill="x", pady=(0, 10))
        
        # Store reference
        self.checklist_frames[item_id] = item_frame
        
        # Icon (checkmark or X)
        icon_canvas = tk.Canvas(item_frame, width=24, height=24, bg=bg_color, highlightthickness=0)
        icon_canvas.pack(side="left", padx=(0, 12))
        
        # Draw checkmark or X
        if is_fulfilled:
            # Draw checkmark
            icon_canvas.create_oval(2, 2, 22, 22, fill=icon_color, outline=icon_color) # Solid fill for contrast
            icon_canvas.create_line(7, 12, 11, 16, fill="black", width=2)
            icon_canvas.create_line(11, 16, 17, 8, fill="black", width=2)
        else:
            # Draw X
            icon_canvas.create_oval(2, 2, 22, 22, fill=icon_color, outline=icon_color)
            icon_canvas.create_line(8, 8, 16, 16, fill="white", width=2)
            icon_canvas.create_line(16, 8, 8, 16, fill="white", width=2)
        
        self.checklist_icons[item_id] = icon_canvas
        
        # Text container
        text_frame = tk.Frame(item_frame, bg=bg_color)
        text_frame.pack(side="left", fill="both", expand=True)
        
        title_label = tk.Label(
            text_frame,
            text=title,
            font=FONT_BODY_BOLD,
            bg=bg_color,
            fg=COLOR_TEXT_WHITE
        )
        title_label.pack(anchor="w")
        
        subtitle_label = tk.Label(
            text_frame,
            text=subtitle,
            font=FONT_SMALL,
            bg=bg_color,
            fg="#cbd5e1" # Light gray for subtitle on colored bg
        )
        subtitle_label.pack(anchor="w")
        
        # Store label references for updates
        self.checklist_labels[item_id] = (title_label, subtitle_label)
    
    def _update_checklist(self):
        """Update checklist item colors based on current states."""
        for item_id, is_fulfilled in self.checklist_states.items():
            if item_id not in self.checklist_frames:
                continue
            
            # Use specific dark tints
            bg_color = "#14532d" if is_fulfilled else "#450a0a"
            icon_color = COLOR_SUCCESS if is_fulfilled else COLOR_ERROR
            
            # Update frame background
            frame = self.checklist_frames[item_id]
            frame.configure(bg=bg_color)
            
            # Update icon
            icon_canvas = self.checklist_icons[item_id]
            icon_canvas.configure(bg=bg_color)
            icon_canvas.delete("all")
            
            if is_fulfilled:
                # Draw checkmark
                icon_canvas.create_oval(2, 2, 22, 22, fill=icon_color, outline=icon_color)
                icon_canvas.create_line(7, 12, 11, 16, fill="black", width=2)
                icon_canvas.create_line(11, 16, 17, 8, fill="black", width=2)
            else:
                # Draw X
                icon_canvas.create_oval(2, 2, 22, 22, fill=icon_color, outline=icon_color)
                icon_canvas.create_line(8, 8, 16, 16, fill="white", width=2)
                icon_canvas.create_line(16, 8, 8, 16, fill="white", width=2)
            
            # Update labels
            if item_id in self.checklist_labels:
                title_label, subtitle_label = self.checklist_labels[item_id]
                title_label.configure(bg=bg_color)
                subtitle_label.configure(bg=bg_color)
                
                # Update children of text_frame
                for widget in frame.winfo_children():
                    if isinstance(widget, tk.Frame):
                        widget.configure(bg=bg_color)
    
    def show_guide_info(self):
        """Show the Guide Info screen."""
        # Create and show guide info screen (no longer hiding precalib UI)
        if self.guide_info_screen is None:
            self.guide_info_screen = GuideInfoScreen(
                self.root,
                self.gaze_tracker,
                self._on_guide_start_calibration,
                self._hide_guide_info
            )

    def _hide_guide_info(self):
        """Hide guide info and show precalib UI again."""
        if self.guide_info_screen:
            self.guide_info_screen.destroy()
            self.guide_info_screen = None
        
        # No need to repack main_container as it wasn't hidden

    def _on_guide_start_calibration(self):
        """Start calibration from guide info screen (bypasses face position check)."""
        self.running = False
        if self.guide_info_screen:
            self.guide_info_screen.destroy()
            self.guide_info_screen = None
        self.on_start_calibration()

    def toggle_guide(self):
        """Toggle the face position guide overlay."""
        self.show_guide = not self.show_guide
    
    def update_video(self):
        if not self.running:
            return

        ret, frame = self.cap.read()
            
        now_t = time.perf_counter()
        
        if ret:
            if self._cam_last_t is not None:
                dt = now_t - self._cam_last_t
                if dt > 0:
                    inst_fps = 1.0 / dt
                    if self._cam_fps_ema is None:
                        self._cam_fps_ema = inst_fps
                    else:
                        a = self._cam_fps_alpha
                        self._cam_fps_ema = (1 - a) * self._cam_fps_ema + a * inst_fps
            self._cam_last_t = now_t
        if ret:
            frame = cv2.flip(frame, 1)
            frame_resized = cv2.resize(frame, (self.width_cam, self.height_cam))

            rgb = cv2.cvtColor(frame_resized, cv2.COLOR_BGR2RGB)
            results = self.face_mesh.process(rgb)

            if results.multi_face_landmarks:
                landmarks = results.multi_face_landmarks[0].landmark
                self.face_positioned, self.position_message = self.face_guide.check_face_position(
                    landmarks, frame_resized.shape
                )
            else:
                self.face_positioned = False
                self.position_message = "No face detected"

            # --- Check Lighting & Configure Tracker ---
            lux_status, lux_val, lux_msg = self.light_sensor.assess_environment(frame_resized)
            warmed = (time.time() - self.light_sensor.start_time) >= self.light_sensor.warmup_seconds

            cam_fps = self._cam_fps_ema if self._cam_fps_ema is not None else None
            low_cam_fps = (cam_fps is not None and cam_fps < 18.0)  # tune 16–20

            robust_mode = (lux_status == "DIM") or (warmed and low_cam_fps)

            # Pick a UI color (no NameError)
            if lux_status == "GOOD":
                lux_color = "#34C759"
            elif lux_status == "DIM":
                lux_color = "#FFAA00"
            elif lux_status == "WARMING":
                lux_color = "#FFAA00"
            # Optional: show cam fps in UI message
            if cam_fps is not None:
                lux_msg = f"{lux_msg} | CamFPS:{cam_fps:.0f}"

            # Store last status for start_calibration()
            self._last_lux_status = lux_status

            # Update checklist states in real-time
            self.checklist_states['face_centered'] = self.face_positioned
            self.checklist_states['good_lighting'] = (lux_status == "GOOD")
            # no_backlight and no_reflections stay True (always fulfilled)
            
            # Update the checklist UI
            self._update_checklist()
            
            # Update status label with brightness and FPS
            status_color = COLOR_SUCCESS if lux_status == "GOOD" else "#fca5a5"
            self.lbl_status.config(text=f"Light: {lux_msg}", fg=status_color)

            if self.show_guide:
                frame_resized = self.face_guide.apply_overlay(frame_resized)

            frame_rgb = cv2.cvtColor(frame_resized, cv2.COLOR_BGR2RGB)
            img_pil = Image.fromarray(frame_rgb)
            
            self.photo = ImageTk.PhotoImage(img_pil)
            if not hasattr(self, "cam_img_id"):
                self.cam_img_id = self.cam_canvas.create_image(0, 0, image=self.photo, anchor="nw")
            else:
                self.cam_canvas.itemconfig(self.cam_img_id, image=self.photo)

        self.root.after(33, self.update_video)

    def start_calibration(self):
        """Start calibration - must be at class level, not nested inside update_video!"""
        if not self.face_positioned:
            messagebox.showwarning(
                "Face not positioned",
                "Please position your face in the oval before starting calibration.",
            )
            return
        
        # Check if still warming up
        if (time.time() - self.light_sensor.start_time) < self.light_sensor.warmup_seconds:
            messagebox.showwarning(
                "Camera Stabilizing",
                "Please wait for the camera to stabilize before starting calibration.",
            )
            return

        # --- DYNAMIC CALIBRATION FRAMES ---
        # If lighting is dim, increase sample count to reduce noise
        if self.light_sensor.status == "DIM":
            self.gaze_tracker.frames_per_point = FRAMES_PER_CALIB_POINT_DIM
            print(f"[PRECALIB] DIM lighting detected. Increased to {FRAMES_PER_CALIB_POINT_DIM} frames/point.")
        else:
            self.gaze_tracker.frames_per_point = FRAMES_PER_CALIB_POINT
            print(f"[PRECALIB] GOOD lighting. Using standard {FRAMES_PER_CALIB_POINT} frames/point.")

        self.running = False
        self.on_start_calibration()

    def stop(self):
        self.running = False

class GuideInfoScreen:
    """Guide Info UI showing calibration tutorial instructions."""
    
    def __init__(self, master, gaze_tracker, on_start_calibration, on_back):
        self.master = master
        self.gaze_tracker = gaze_tracker
        self.on_start_calibration = on_start_calibration
        self.on_back = on_back
        
        # Create a new top-level window for the guide
        self.window = tk.Toplevel(master)
        self.window.title("Calibration Tutorial")
        self.window.configure(bg=COLOR_BG)
        self.window.geometry("663x796")
        
        # Make transient (always on top of master)
        self.window.transient(master)
        
        # Ensure proper cleanup when window is closed via X button
        self.window.protocol("WM_DELETE_WINDOW", lambda: self.on_back())
        
        # Get calibration point count dynamically
        targets = self.gaze_tracker.calib_targets()
        self.num_points = len(targets)
        
        # Color constants for this screen (Updated for Dark Theme)
        self.COLOR_ORANGE = "#f97316"
        self.COLOR_ORANGE_LIGHT = "#fed7aa"
        self.COLOR_YELLOW = "#fbbf24"
        self.COLOR_YELLOW_LIGHT = "#fef3c7"
        self.COLOR_GREEN_GRADIENT = "#22c55e" # Keep for specific gradients if needed
        self.COLOR_BLUE_GRADIENT = "#3b82f6"
        self.COLOR_TEAL_BORDER = COLOR_PRIMARY_TEAL
        
        self._build_ui()
        
        # Bind keyboard shortcuts to the window
        self.window.bind("<Escape>", lambda e: self.on_back())
        self.window.bind("<space>", lambda e: self._on_start_calibration())
        self.window.bind("<Return>", lambda e: self._on_start_calibration())
        self.window.focus_set()
    
    def _build_ui(self):
        """Build the Guide Info UI with Dark Theme aesthetics."""
        # Main background container
        self.main_frame = tk.Frame(self.window, bg=COLOR_BG)
        self.main_frame.pack(fill="both", expand=True)
        
        # Use a centered grid layout
        self.main_frame.grid_rowconfigure(0, weight=1) 
        self.main_frame.grid_rowconfigure(2, weight=1) 
        self.main_frame.grid_columnconfigure(0, weight=1) 
        self.main_frame.grid_columnconfigure(2, weight=1) 
        
        # --- CENTRAL CARD ---
        center_content = tk.Frame(self.main_frame, bg=COLOR_BG)
        center_content.grid(row=1, column=1, sticky="nsew", padx=20, pady=20)
        
        # --- 1. HEADER SECTION ---
        header_frame = tk.Frame(center_content, bg=COLOR_BG)
        header_frame.pack(fill="x", pady=(0, 25))
        
        # Back Button
        back_btn = tk.Label(
            header_frame, 
            text="←", 
            font=("Segoe UI", 24), 
            bg=COLOR_BG, 
            fg=COLOR_TEXT_GRAY,
            cursor="hand2"
        )
        back_btn.pack(anchor="w", pady=(0, 10))
        back_btn.bind("<Button-1>", lambda e: self.on_back())

        # Icon (Centered)
        icon_size = 72
        icon_canvas = tk.Canvas(header_frame, width=icon_size, height=icon_size, bg=COLOR_BG, highlightthickness=0)
        icon_canvas.pack(pady=(0, 12))
        
        # Draw Icon (Teal Glow)
        c = icon_size // 2
        r = icon_size // 2 - 4
        # Teal circle shadow/bg
        icon_canvas.create_oval(c-r, c-r, c+r, c+r, fill="#0f766e", outline=COLOR_PRIMARY_TEAL, width=2)
        # Eye pupil
        eye_r = r - 12
        icon_canvas.create_oval(c-eye_r, c-eye_r, c+eye_r, c+eye_r, fill="white", outline="")
        iris_r = eye_r - 6
        icon_canvas.create_oval(c-iris_r, c-iris_r, c+iris_r, c+iris_r, fill=COLOR_BG, outline="")
        pupil_r = iris_r - 5
        icon_canvas.create_oval(c-pupil_r, c-pupil_r, c+pupil_r, c+pupil_r, fill=COLOR_PRIMARY_TEAL, outline="")

        # Title & Subtitle
        tk.Label(
            header_frame, 
            text="Calibration Tutorial", 
            font=FONT_TITLE, 
            bg=COLOR_BG, 
            fg=COLOR_TEXT_WHITE
        ).pack(pady=(0, 5))
        
        tk.Label(
            header_frame, 
            text="Follow the yellow dots to calibrate your gaze tracking", 
            font=FONT_BODY, 
            bg=COLOR_BG, 
            fg=COLOR_TEXT_GRAY
        ).pack()

        # --- 2. "HOW IT WORKS" CARD ---
        # Dark card with lighter border
        tutorial_card = tk.Frame(
            center_content, 
            bg=COLOR_CARD_BG, 
            highlightbackground=COLOR_BORDER, 
            highlightthickness=1, 
            padx=30, 
            pady=30
        )
        tutorial_card.pack(fill="x", pady=(0, 30))
        
        # Sub-headline inside card
        tk.Label(
            tutorial_card, 
            text="How it works:", 
            font=FONT_HEADER, 
            bg=COLOR_CARD_BG, 
            fg=COLOR_TEXT_WHITE
        ).pack(anchor="w", pady=(0, 20))
        
        # Steps
        self._create_step(tutorial_card, 1, "A yellow dot will appear on the screen.")
        tk.Frame(tutorial_card, bg=COLOR_CARD_BG, height=15).pack()
        self._create_step(tutorial_card, 2, "Look directly at the yellow dot and keep your eyes on it.")
        tk.Frame(tutorial_card, bg=COLOR_CARD_BG, height=15).pack()
        
        # Step 3 with Pill Keycap
        step3_frame = tk.Frame(tutorial_card, bg=COLOR_CARD_BG)
        step3_frame.pack(fill="x", pady=(0, 5))
        
        # Number 3 circle
        s3_canvas = tk.Canvas(step3_frame, width=28, height=28, bg=COLOR_CARD_BG, highlightthickness=0)
        s3_canvas.pack(side="left", padx=(0, 15))
        s3_canvas.create_oval(2, 2, 26, 26, fill=COLOR_PRIMARY_TEAL, outline="")
        s3_canvas.create_text(14, 14, text="3", font=("Segoe UI", 11, "bold"), fill="black")
        
        # Text + visual
        tk.Label(step3_frame, text="Press", font=FONT_BODY, bg=COLOR_CARD_BG, fg=COLOR_TEXT_WHITE).pack(side="left")
        
        # Spacebar Pill
        self._draw_keycap(step3_frame, "SPACEBAR")
        
        tk.Label(step3_frame, text="to confirm.", font=FONT_BODY, bg=COLOR_CARD_BG, fg=COLOR_TEXT_WHITE).pack(side="left")

        tk.Frame(tutorial_card, bg=COLOR_CARD_BG, height=15).pack()
        self._create_step(tutorial_card, 4, f"Repeat for all {self.num_points} calibration points.")

        # --- 3. ACTIONS AREA ---
        actions_frame = tk.Frame(center_content, bg=COLOR_BG)
        actions_frame.pack(fill="x")

        # Row 1: Secondary Buttons (Reset & Back)
        secondary_row = tk.Frame(actions_frame, bg=COLOR_BG)
        secondary_row.pack(fill="x", pady=(0, 15))
        secondary_row.grid_columnconfigure(0, weight=1) 
        secondary_row.grid_columnconfigure(1, weight=0) 
        secondary_row.grid_columnconfigure(2, weight=1) 
        
        # Helper to make "button-like" frames
        def create_secondary_btn(parent, text, kb_hint, accent, cmd, col):
            f = tk.Frame(parent, bg=COLOR_CARD_BG, highlightbackground=COLOR_BORDER, highlightthickness=1, padx=2, pady=2, cursor="hand2")
            f.grid(row=0, column=col, sticky="ew") 
            
            # Internal layout
            inner = tk.Frame(f, bg=COLOR_CARD_BG, padx=15, pady=10)
            inner.pack(fill="both", expand=True)
            
            # Key hint pill
            hint_f = tk.Frame(inner, bg=accent, padx=8, pady=4)
            hint_f.pack(side="left", padx=(0, 10))
            tk.Label(hint_f, text=kb_hint, font=("Segoe UI", 9, "bold"), bg=accent, fg="black").pack()
            
            # Label
            l_frame = tk.Frame(inner, bg=COLOR_CARD_BG)
            l_frame.pack(side="left", expand=True)
            tk.Label(l_frame, text=text, font=FONT_BODY, bg=COLOR_CARD_BG, fg=COLOR_TEXT_WHITE).pack()
            
            # Bind click
            f.bind("<Button-1>", lambda e: cmd())
            inner.bind("<Button-1>", lambda e: cmd())
            for child in inner.winfo_children():
                child.bind("<Button-1>", lambda e: cmd())
            
            return f

        # Reset Button (Left) - Amber Accent
        create_secondary_btn(secondary_row, "Reset calibration", "C", "#f59e0b", lambda: None, 0)
        
        # Small Spacer
        tk.Frame(secondary_row, bg=COLOR_BG, width=15).grid(row=0, column=1)

        # Back Button (Right) - Blue Accent
        create_secondary_btn(secondary_row, "Back to main", "ESC", "#3b82f6", self.on_back, 2)

        # Row 2: Primary Button (Start)
        self.start_btn_h = 60
        self.start_btn_canvas = tk.Canvas(actions_frame, height=self.start_btn_h, bg=COLOR_BG, highlightthickness=0, cursor="hand2")
        self.start_btn_canvas.pack(fill="x")
        
        self.start_btn_canvas.bind("<Configure>", self._draw_start_button)
        self.start_btn_canvas.bind("<Button-1>", lambda e: self._on_start_calibration())
        
    def _draw_keycap(self, parent, text):
        """Draws a pill-shaped keycap using a Canvas."""
        w, h = 100, 32
        c = tk.Canvas(parent, width=w, height=h, bg=COLOR_CARD_BG, highlightthickness=0)
        c.pack(side="left", padx=10)
        
        # Pill shape outline
        c.create_rectangle(2, 2, w-2, h-2, fill=COLOR_BG, outline=COLOR_BORDER)
        
        # Text
        c.create_text(w/2, h/2, text=text, font=("Segoe UI", 9, "bold"), fill=COLOR_TEXT_WHITE)

    def _draw_start_button(self, event):
        """Draws the gradient rounded start button based on current width."""
        w = event.width
        h = self.start_btn_h
        self.start_btn_canvas.delete("all")
        
        start_color = COLOR_PRIMARY_TEAL 
        end_color = "#0d9488"
        
        # Rounded Rect
        radius = 20
        # Main body
        self.start_btn_canvas.create_rectangle(radius, 0, w-radius, h, fill=start_color, outline="")
        self.start_btn_canvas.create_oval(0, 0, radius*2, h, fill=start_color, outline="")
        self.start_btn_canvas.create_oval(w-radius*2, 0, w, h, fill=start_color, outline="")
        
        # Text
        self.start_btn_canvas.create_text(w/2, h/2, text="Start Calibration", font=("Segoe UI", 16, "bold"), fill="black")

    def _create_step(self, parent, step_num, text):
        """Create a numbered step item."""
        step_frame = tk.Frame(parent, bg=COLOR_CARD_BG)
        step_frame.pack(fill="x", pady=(0, 5))
        
        step_num_frame = tk.Frame(step_frame, bg=COLOR_CARD_BG)
        step_num_frame.pack(side="left", padx=(0, 15))
        
        step_num_canvas = tk.Canvas(step_num_frame, width=28, height=28, bg=COLOR_CARD_BG, highlightthickness=0)
        step_num_canvas.pack()
        step_num_canvas.create_oval(2, 2, 26, 26, fill=COLOR_PRIMARY_TEAL, outline="")
        step_num_canvas.create_text(14, 14, text=str(step_num), font=("Segoe UI", 11, "bold"), fill="black")
        
        tk.Label(
            step_frame,
            text=text,
            font=FONT_BODY,
            bg=COLOR_CARD_BG,
            fg=COLOR_TEXT_WHITE
        ).pack(side="left")
    
    
    def _on_start_calibration(self):
        """Handle start calibration button click."""
        self.on_start_calibration()
    
    def destroy(self):
        """Clean up bindings and destroy the screen."""
        try:
            # We don't necessarily need to unbind from root anymore since we have our own window
            pass
        except:
            pass
        
        # Destroy the Toplevel window
        if hasattr(self, 'window'):
            self.window.destroy()

class CalibrationOverlay:
    """Fullscreen transparent overlay for calibration dots."""

    def __init__(self, root, diameter=30, color="yellow"):
        self.root = root
        self.diameter = diameter
        self.color = color

        self.overlay = tk.Toplevel(root)
        self.overlay.title("Calibration")
        self.overlay.overrideredirect(True)
        self.overlay.attributes("-topmost", True)

        self.screen_w = self.overlay.winfo_screenwidth()
        self.screen_h = self.overlay.winfo_screenheight()
        self.overlay.geometry(f"{self.screen_w}x{self.screen_h}+0+0")

        # Dark semi-transparent background (Tinted Overlay)
        self.overlay.config(bg="black")
        # Apply a global alpha to create a 'dimmed' effect over the desktop
        # 0.7 means 70% opacity (dark), 30% see-through
        self.overlay.attributes("-alpha", 0.7)

        self.canvas = tk.Canvas(
            self.overlay,
            width=self.screen_w,
            height=self.screen_h,
            bg="black",
            highlightthickness=0,
        )
        self.canvas.pack(fill="both", expand=True)

        self.overlay.bind("<space>", self._on_space)
        self.overlay.bind("<Escape>", self._on_escape)
        self.overlay.focus_set()

        self.on_space_callback = None
        self.on_escape_callback = None

    def show_dot(self, x, y, point_num=None, total_points=None):
        self.canvas.delete("all")
        r = self.diameter // 2

        self.canvas.create_oval(
            x - r - 5,
            y - r - 5,
            x + r + 5,
            y + r + 5,
            outline=self.color,
            width=2,
        )
        self.canvas.create_oval(
            x - r, y - r, x + r, y + r, fill=self.color, outline=""
        )
        self.canvas.create_line(
            x - r - 10, y, x + r + 10, y, fill="red", width=1
        )
        self.canvas.create_line(
            x, y - r - 10, x, y + r + 10, fill="red", width=1
        )

        if point_num is not None and total_points is not None:
            self.canvas.create_text(
                self.screen_w // 2,
                50,
                text=f"Point {point_num}/{total_points} - Press SPACE",
                fill="white",
                font=("Helvetica", 16, "bold"),
            )

        self._safe_update()

    def show_collecting(self, x, y, progress, point_num, total_points):
        self.canvas.delete("all")
        r = self.diameter // 2
        shrink_r = int(r * 2 * (1 - progress) + r * progress)

        self.canvas.create_oval(
            x - r - 5,
            y - r - 5,
            x + r + 5,
            y + r + 5,
            outline=self.color,
            width=2,
        )
        self.canvas.create_oval(
            x - shrink_r,
            y - shrink_r,
            x + shrink_r,
            y + shrink_r,
            fill=self.color,
            outline="",
        )

        self.canvas.create_text(
            self.screen_w // 2,
            50,
            text=f"Collecting... {int(progress * 100)}%",
            fill="#00ff00",
            font=("Helvetica", 16, "bold"),
        )

        self._safe_update()

    def hide(self):
        self.canvas.delete("all")
        self._safe_update()

    def close(self):
        try:
            self.overlay.destroy()
        except tk.TclError:
            pass

    def tick(self):
        self._safe_update()

    def _safe_update(self):
        try:
            self.overlay.update_idletasks()
            self.overlay.update()
        except tk.TclError:
            pass

    def _on_space(self, _evt):
        if self.on_space_callback:
            self.on_space_callback()

    def _on_escape(self, _evt):
        if self.on_escape_callback:
            self.on_escape_callback()


class StatusIndicator:
    """Floating status window in tracking mode."""

    def __init__(self, root, on_recalibrate, on_exit):
        self.root = root
        self.on_recalibrate = on_recalibrate
        self.on_exit = on_exit

        self.window = tk.Toplevel(root)
        self.window.title("Eye Mouse")
        self.window.overrideredirect(True)
        self.window.attributes("-topmost", True)

        width, height = 280, 90  # Increased from 180x80 to fit longer status text
        sw = self.window.winfo_screenwidth()
        sh = self.window.winfo_screenheight()
        x = sw - width - 20
        y = sh - height - 60
        self.window.geometry(f"{width}x{height}+{x}+{y}")

        self.window.configure(bg="#1a1a2e")
        try:
            self.window.attributes("-alpha", 0.9)
        except tk.TclError:
            pass

        self._build_ui()

        self.window.bind("<Escape>", lambda e: self.on_exit())
        self.window.bind("c", lambda e: self.on_recalibrate())
        self.window.bind("C", lambda e: self.on_recalibrate())

    def _build_ui(self):
        frame = tk.Frame(self.window, bg="#1a1a2e")
        frame.pack(fill="both", expand=True, padx=12, pady=8)

        self.status_label = tk.Label(
            frame,
            text="Tracking",
            font=("Helvetica", 11, "bold"),  # Slightly smaller font
            fg="#00ff00",
            bg="#1a1a2e",
            wraplength=260,  # Allow text wrapping if needed
        )
        self.status_label.pack()

        self.fps_label = tk.Label(
            frame,
            text="FPS: --",
            font=("Helvetica", 10),
            fg="#00d4ff",  # Brighter color for better visibility
            bg="#1a1a2e",
        )
        self.fps_label.pack()

        tk.Label(
            frame,
            text="ESC: Exit | C: Recalibrate",
            font=("Helvetica", 8),
            fg="#666666",  # Slightly brighter
            bg="#1a1a2e",
        ).pack(pady=(5, 0))

    def update_status(self, status, fps=None, color="#00ff00"):
        self.status_label.config(text=status, fg=color)
        if fps is not None:
            self.fps_label.config(text=f"FPS: {fps:.1f}")
        self._safe_update()

    def _safe_update(self):
        try:
            self.window.update_idletasks()
            self.window.update()
        except tk.TclError:
            pass

    def close(self):
        try:
            self.window.destroy()
        except tk.TclError:
            pass


# ============================================================
# MAIN APP ORCHESTRATOR
# ============================================================

class EyeMouseApp:
    """
    Orchestrates:
      Splash -> PreCalibration -> Calibration -> Tracking
    """

    def __init__(self):
        self.root = tk.Tk()
        self.root.withdraw()

        self.cap = None
        self.face_mesh = None
        self.model = None
        self.gaze_tracker = None

        self.splash_screen = None
        self.precalib_screen = None
        self.calib_overlay = None
        self.status_indicator = None

        self.state = STATE_SPLASH
        self.running = True
        self.tracking_thread = None

        self.calib_stage = 0
        self.collecting = False
        self.collect_buffer = []

        self.ui_update_every = 2  # update status window every 2 frames

    # --------------------------------------------------------
    # Entry point
    # --------------------------------------------------------
    def run(self):
        # Camera
        self.cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
        # Use standard 720p resolution
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
        self.cap.set(cv2.CAP_PROP_FPS, 30)
        self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

        # MediaPipe FaceLandmarker (new API for 0.10.x)
        face_landmarker = None
        try:
            # Try to create with a model path (requires model file to be present)
            base_options = python.BaseOptions(
                model_asset_path="models/face_landmarker.task"
            )
            options = vision.FaceLandmarkerOptions(
                base_options=base_options,
                num_faces=1,
                min_face_detection_confidence=0.5,
                min_face_presence_confidence=0.5
            )
            face_landmarker = vision.FaceLandmarker.create_from_options(options)
            print("[INFO] Successfully loaded FaceLandmarker with model file")
        except Exception as e:
            print(f"[WARNING] Could not load FaceLandmarker: {e}")
            print("[INFO] Falling back to OpenCV face detection")
        
        # Wrap with compatibility layer (with fallback to OpenCV)
        self.face_mesh = MediaPipeFaceLandmarkerWrapper(face_landmarker)
        self.root.deiconify()
        
        script_dir = os.path.dirname(os.path.abspath(__file__))
        video_path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "assets", "splashscreeen.gif")
        
        self.splash_screen = ModelLoadingSplashScreen(
            self.root, video_path, self._on_model_loaded
        )
        self.root.mainloop()

    # --------------------------------------------------------
    # State transitions
    # --------------------------------------------------------
    def _on_model_loaded(self, model):
        """Called after splash finishes - old root is destroyed, create new one."""
        self.model = model
        
        self.root = tk.Tk()
        
        self.gaze_tracker = GazeTracker(model, self.cap, self.face_mesh)

        self.state = STATE_PRECALIB
        self.precalib_screen = PreCalibrationScreen(
            self.root, self.cap, self.face_mesh, self.gaze_tracker, self._on_start_calibration,
            set_camera_callback=self.set_camera
        )
        
        # Start the new main loop
        self.root.mainloop()

    def set_camera(self, new_cap):
        """Callback for UI to update main camera instance."""
        print("[APP] Updating main camera reference.")
        self.cap = new_cap
        # Also update tracker's camera reference if needed (GazeTracker holds cap? Let's check)
        if self.gaze_tracker:
            self.gaze_tracker.cap = new_cap

    def _on_start_calibration(self):
        self.state = STATE_CALIBRATING
        self.root.withdraw()

        if self.precalib_screen:
            self.precalib_screen.stop()

        self.calib_overlay = CalibrationOverlay(self.root)
        self.calib_overlay.on_space_callback = self._on_calib_space
        self.calib_overlay.on_escape_callback = self._on_calib_escape

        self.gaze_tracker.reset_calibration()
        self.calib_stage = 0
        self.collecting = False
        self.collect_buffer = []

        self._show_calib_point()
        self._calibration_loop()

    def _show_calib_point(self):
        targets = self.gaze_tracker.calib_targets()
        if self.calib_stage < len(targets):
            _, (x, y) = targets[self.calib_stage]
            self.calib_overlay.show_dot(
                x, y, self.calib_stage + 1, len(targets)
            )

    def _on_calib_space(self):
        if not self.collecting:
            self.collecting = True
            self.collect_buffer.clear()

    def _on_calib_escape(self):
        self._return_to_precalib()
    
    def _calibration_loop(self):
        if self.state != STATE_CALIBRATING:
            return

        self.calib_overlay.tick()

        ret, frame = self.cap.read()
        if not ret:
            self.root.after(10, self._calibration_loop)
            return

        frame = cv2.flip(frame, 1)
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = self.face_mesh.process(rgb)

        raw_x, raw_y = None, None
        head_pose = None

        if results.multi_face_landmarks:
            landmarks = results.multi_face_landmarks[0].landmark

            if not self.gaze_tracker.is_blinking(landmarks):
                face_crop = self.gaze_tracker.crop_face(frame, landmarks)
                if face_crop is not None and face_crop.size > 0:
                    raw_x, raw_y, head_pose = self.gaze_tracker.get_fused_gaze(
                        face_crop, landmarks, frame.shape
                    )

        targets = self.gaze_tracker.calib_targets()

        if self.collecting and raw_x is not None and raw_y is not None:
            self.collect_buffer.append([raw_x, raw_y])

            # CHANGE: Use dynamic frames_per_point (adjusted by lighting)
            target_count = self.gaze_tracker.frames_per_point
            
            progress = len(self.collect_buffer) / target_count
            label, (px, py) = targets[self.calib_stage]
            self.calib_overlay.show_collecting(
                px,
                py,
                min(progress, 1.0),
                self.calib_stage + 1,
                len(targets),
            )

            if len(self.collect_buffer) >= target_count:
                avg = self.gaze_tracker.compute_robust_average(
                    self.collect_buffer
                )
                label, scr_pt = targets[self.calib_stage]
                self.gaze_tracker.calib_points.append(list(avg))
                self.gaze_tracker.screen_points.append(list(scr_pt))

                if label == "CENTER" and head_pose is not None:
                    self.gaze_tracker.ref_head_pose = head_pose

                print(f"[CALIB] Captured {label}")

                self.collecting = False
                self.collect_buffer.clear()
                self.calib_stage += 1

                if self.calib_stage >= len(targets):
                    self._complete_calibration()
                    return
                else:
                    self._show_calib_point()

        self.root.after(10, self._calibration_loop)

    def _complete_calibration(self):
        if USE_RBF_MAPPING:
            self.gaze_tracker.fit_rbf_mapping()
        else:
            self.gaze_tracker.fit_polynomial_mapping()

        self.gaze_tracker.calibrated = True

        self.calib_overlay.close()
        self.calib_overlay = None

        self.state = STATE_TRACKING
        self.status_indicator = StatusIndicator(
            self.root, self._on_recalibrate, self._on_exit
        )

        print("[INFO] Calibration complete. Tracking started.")

        self.tracking_thread = threading.Thread(
            target=self._tracking_loop, daemon=True
        )
        self.tracking_thread.start()

        self._update_ui_periodically()

    # --------------------------------------------------------
    # Tracking loop (separate thread)
    # --------------------------------------------------------
    def _tracking_loop(self):
        frame_idx = 0
        while self.state == STATE_TRACKING and self.running:
            loop_start = time.time()
            now = time_module.time()

            ret, frame = self.cap.read()
            if not ret:
                time.sleep(0.01)
                continue

            frame = cv2.flip(frame, 1)
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            results = self.face_mesh.process(rgb)

            fps = self.gaze_tracker.get_fps()
            status = "Tracking"
            color = "#00ff00"

            if results.multi_face_landmarks:
                landmarks = results.multi_face_landmarks[0].landmark

                # --- Blink / action logic ---
                eye_closed, blink_actions, blink_debug = self.gaze_tracker.update_blink_logic(
                    landmarks, now
                )

                # Execute actions
                for act in blink_actions:
                    if act == "LEFT_CLICK":
                        pyautogui.click(button="left")
                    elif act == "RIGHT_CLICK":
                        pyautogui.click(button="right")
                    elif act == "SCROLL_TOGGLE":
                        # already toggled in core
                        pass
                    elif act == "SCROLL_UP":
                        pyautogui.scroll(SCROLL_STEP)
                    elif act == "SCROLL_DOWN":
                        pyautogui.scroll(-SCROLL_STEP)
                    elif act == "EXIT_ARM":
                        # just UI feedback
                        pass
                    elif act == "EXIT_CONFIRM":
                        # exit must be triggered on Tk main thread
                        self.root.after(0, self._on_exit)

                # --- Always calculate gaze (needed for dwell detection) ---
                face_crop = self.gaze_tracker.crop_face(frame, landmarks)
                sx, sy = None, None

                if face_crop is not None and face_crop.size > 0:
                    raw_x, raw_y, _ = self.gaze_tracker.get_fused_gaze(
                        face_crop, landmarks, frame.shape
                    )
                    mapped_x, mapped_y = self.gaze_tracker.apply_mapping(raw_x, raw_y)
                    sx, sy = self.gaze_tracker.update_filters(time_module.time(), mapped_x, mapped_y)
                    sx, sy = self.gaze_tracker.clamp_cursor(sx, sy)

                    # Update dwell state (actions processed internally in core1, but we can query state)
                    self.gaze_tracker.check_dwell_actions(sx, sy, now)
                    self.gaze_tracker.last_screen_pos = (sx, sy)

                # --- Decide status text / movement gating ---
                exit_armed = now < getattr(self.gaze_tracker, "exit_armed_until", 0.0)
                
                # Get real-time dwell status
                dwell_pause_active = (self.gaze_tracker.dwell_start > 0)
                dwell_pause_time = (now - self.gaze_tracker.dwell_start) if dwell_pause_active else 0.0

                dwell_scroll_active = (getattr(self.gaze_tracker, "dwell_scroll_start", 0.0) > 0)
                dwell_scroll_time = (now - self.gaze_tracker.dwell_scroll_start) if dwell_scroll_active else 0.0

                if exit_armed:
                    status = "Exit armed (long blink again)"
                    color = "#ff3333"
                elif self.gaze_tracker.paused:
                    if dwell_pause_active:
                         status = f"Resuming... {dwell_pause_time:.1f}s"
                         color = "#3399ff"
                    else:
                        status = "Paused (Hover Top-Left to Resume)"
                        color = "#3399ff"
                elif eye_closed or blink_debug.get("freeze_cursor", False):
                    status = "Blinking..."
                    color = "#ffaa00"
                elif dwell_pause_active:
                    status = f"Pausing... {dwell_pause_time:.1f}s"
                    color = "#ffaa00"
                elif dwell_scroll_active:
                    action = "Disable" if self.gaze_tracker.scroll_mode else "Enable"
                    status = f"{action} Scroll... {dwell_scroll_time:.1f}s"
                    color = "#00cccc"
                else:
                    if self.gaze_tracker.scroll_mode:
                        status = "Scroll mode (Bottom-Left to Disable)"
                        color = "#00cccc"
                    else:
                        status = "Tracking"
                        color = "#00ff00"

                # Only move mouse if NOT paused AND NOT BLINKING (using freeze_cursor guard)
                should_move = (
                    not self.gaze_tracker.paused 
                    and sx is not None 
                    and sy is not None 
                    and not (eye_closed or blink_debug.get("freeze_cursor", False))
                )

                if should_move:
                     pyautogui.moveTo(sx, sy)
            else:
                status = "No face"
                color = "#ff0000"

            # Throttle UI updates to reduce Tk overhead
            if frame_idx % self.ui_update_every == 0 and self.status_indicator:
                self.root.after(
                    0,
                    lambda s=status, f=fps, c=color: self.status_indicator.update_status(s, f, c),
                )

            frame_idx += 1

            if TARGET_FPS is not None:
                loop_time = time.time() - loop_start
                sleep_time = max(0.0, (1.0 / TARGET_FPS) - loop_time)
                if sleep_time > 0:
                    time.sleep(sleep_time)

    def _update_ui_periodically(self):
        if self.state == STATE_TRACKING and self.status_indicator:
            self.status_indicator._safe_update()
            self.root.after(50, self._update_ui_periodically)

    # --------------------------------------------------------
    # Recalibration / exit
    # --------------------------------------------------------
    def _on_recalibrate(self):
        print("[INFO] Recalibrating...")
        if self.status_indicator:
            self.status_indicator.close()
            self.status_indicator = None
        self._return_to_precalib()

    def _return_to_precalib(self):
        """Clean up and return to pre-calibration screen."""
        print("[INFO] Returning to pre-calibration...")
        
        # Stop calibration state
        self.state = STATE_PRECALIB
        self.collecting = False
        self.collect_buffer.clear()
        self.calib_stage = 0

        if self.calib_overlay:
            self.calib_overlay.close()
            self.calib_overlay = None

        self.root.deiconify()

        # Destroy existing widgets to prevent duplicates
        for widget in self.root.winfo_children():
            widget.destroy()

        self.precalib_screen = PreCalibrationScreen(
            self.root, self.cap, self.face_mesh, self.gaze_tracker, self._on_start_calibration,
            set_camera_callback=self.set_camera
        )

    def _on_exit(self):
        print("[INFO] Exiting...")
        self.state = None
        self.running = False

        if self.status_indicator:
            self.status_indicator.close()
        if self.calib_overlay:
            self.calib_overlay.close()
        if self.cap:
            self.cap.release()

        self.root.destroy()


# ============================================================
# MAIN ENTRY
# ============================================================

def main():
    app = EyeMouseApp()
    app.run()


if __name__ == "__main__":
    main()
