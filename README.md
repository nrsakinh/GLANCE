# GLANCE 👁️ — Eye-Controlled Mouse

> A real-time, webcam-based gaze-controlled mouse built with deep learning and computer vision.  
> No hardware required — just a standard webcam.

---

## Demo

<!-- Replace with your actual demo GIF once recorded -->
![GLANCE Demo](docs/demo.gif)

---

## Overview

GLANCE lets you control your mouse cursor entirely with your eyes. After a quick
17-point calibration, it tracks your gaze in real time and moves the cursor
to wherever you're looking — with blink-based clicking, scrolling, and hands-free
pause/exit controls.

**Key capabilities:**

| Feature | Detail |
|---|---|
| Gaze model | Custom-trained GazeResNet18 (ResNet18 → 2D gaze regression) |
| Dataset | GazeCapture (48k+ subjects, MIT CSAIL) |
| Face tracking | MediaPipe FaceMesh with refined iris landmarks |
| Sensor fusion | DL model output + iris offset + head pose compensation |
| Calibration | 17-point RBF mapping (thin-plate spline) |
| Smoothing | Adaptive EMA + OneEuro filter (FPS-aware) |
| Click control | EAR-based blink duration classifier (left click / right click / scroll toggle) |
| Hands-free | Dwell zones for pause and scroll mode; long-blink exit arming |
| Inference speed | ~30 FPS on GPU (FP16); ~15 FPS on CPU |

---

## Architecture

```
Webcam frame
    │
    ▼
MediaPipe FaceMesh  ──►  Face crop  ──►  GazeResNet18  ──►  (x_cam, y_cam)
    │                                                              │
    ├──► Iris landmarks  ──────────────────────────────►  Iris offset fusion
    │                                                              │
    └──► Head pose (yaw, pitch)  ──────────────────────►  Head pose compensation
                                                               │
                                                     RBF Calibration Mapping
                                                               │
                                                    EMA + OneEuro Smoothing
                                                               │
                                                         PyAutoGUI cursor
```

---

## Model Performance

Training on GazeCapture (face-crop input, XCam/YCam regression target):

| Metric | Value |
|---|---|
| Val MSE loss | see `docs/train_val_loss.png` |
| Val L2 error | see `docs/val_l2_error.png` |
| Val accuracy ≤ 3.0 | see `docs/val_accuracy.png` |

<details>
<summary>Training curves</summary>

![Train/Val Loss](docs/train_val_loss.png)
![Val L2 Error](docs/val_l2_error.png)
![Val Accuracy](docs/val_accuracy.png)
![Learning Rate](docs/learning_rate.png)

</details>

---

## Blink Control Reference

| Blink duration | Action |
|---|---|
| 0.10 – 0.55 s | Left click (or scroll step in scroll mode) |
| 0.55 – 1.20 s | Right click |
| 1.20 – 2.00 s | Toggle scroll mode |
| ≥ 3.20 s | Arm exit (blink again within 4 s to quit) |
| Hover top-left corner | Toggle pause (1.2 s dwell) |
| Hover bottom-left corner | Toggle scroll mode (1.2 s dwell) |

---

## Project Structure

```
GLANCE/
├── app/                    # Desktop application
│   ├── ui.py               # Tkinter UI (splash → pre-calib → calibration → tracking)
│   ├── core.py             # GazeTracker: inference, calibration, smoothing, blink logic
│   ├── models_gaze.py      # GazeResNet18 model definition
│   ├── one_euro_filter.py  # 1€ filter implementation
│   └── splashscreen.py     # Cinematic GIF splash screen
│
├── training/               # Model training pipeline
│   ├── config.py           # Dataset paths (edit before training)
│   ├── models_gaze.py      # Model definition (same architecture)
│   ├── train_gazecapture.py
│   ├── dataloader_gazecapture.py
│   ├── dataloader.py
│   └── preprocess/         # Raw → processed dataset scripts
│
├── models/                 # Model weights (tracked via Git LFS)
│   └── gazecapture_resnet18_best.pth
│
├── assets/                 # App assets
│   ├── cover.png
│   └── splashscreeen.gif
│
├── docs/                   # Training plots and documentation assets
│
└── web/                    # Web version (in progress)
```

---

## Setup & Installation

### Requirements
- Python 3.10+
- A CUDA-capable GPU is recommended but not required
- A standard USB or built-in webcam

### Install

```bash
git clone https://github.com/YOUR_USERNAME/GLANCE.git
cd GLANCE

# Install Git LFS (needed to pull the model weights)
git lfs install
git lfs pull

# Create and activate a virtual environment
python -m venv venv
venv\Scripts\activate        # Windows
# source venv/bin/activate   # macOS/Linux

pip install -r requirements.txt
```

### Run

```bash
cd GLANCE
python app/ui.py
```

On first launch, GLANCE will:
1. Play the splash screen while loading the model
2. Show the pre-calibration screen — position your face in the oval guide
3. Run through 17-point calibration (press `SPACE` at each dot)
4. Start tracking — a small HUD appears in the bottom-right corner

---

## Training Your Own Model

1. Download the [GazeCapture dataset](https://gazecapture.csail.mit.edu/)
2. Edit `training/config.py` to set your dataset paths
3. Run preprocessing:
   ```bash
   cd training
   python preprocess/data_processing_gazecapture.py
   ```
4. Train:
   ```bash
   python train_gazecapture.py
   ```
   Checkpoints save to `models/` and training curves are plotted automatically.

---

## Tech Stack

![Python](https://img.shields.io/badge/Python-3.12-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-2.x-orange)
![MediaPipe](https://img.shields.io/badge/MediaPipe-0.10-green)
![OpenCV](https://img.shields.io/badge/OpenCV-4.9-blue)

- **PyTorch** — model definition, FP16 CUDA inference
- **MediaPipe** — FaceMesh with refined iris landmarks
- **OpenCV** — frame capture, face cropping, colour space conversion
- **SciPy** — RBFInterpolator (thin-plate spline calibration mapping)
- **PyAutoGUI** — OS-level mouse control
- **Tkinter + Pillow** — cross-platform desktop UI

---

## Known Limitations

- Requires consistent ambient lighting; performance degrades significantly in dim conditions (robust mode activates automatically)
- Glasses with strong reflective lenses reduce iris tracking accuracy
- Calibration is per-session — the mapping is not saved to disk between runs
- Currently Windows-only due to DirectShow camera backend and PyAutoGUI behaviour

---

## Roadmap

- [ ] Web version — FastAPI backend + React frontend (no install needed)
- [ ] Persistent calibration profiles saved to disk
- [ ] macOS / Linux support

---

## License

MIT License — see [LICENSE](LICENSE) for details.

---

## Acknowledgements

- [GazeCapture dataset](https://gazecapture.csail.mit.edu/) — Krafka et al., CVPR 2016
- [MediaPipe](https://mediapipe.dev/) — Google
- [One Euro Filter](https://cristal.univ-lille.fr/~casiez/1euro/) — Casiez et al., CHI 2012
