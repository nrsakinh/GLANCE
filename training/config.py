# training/config.py

from pathlib import Path

# =============================================================================
# DATASET PATHS — update these to match your local setup before training.
# Datasets are NOT included in the repository due to size.
#
# GazeCapture:  https://gazecapture.csail.mit.edu/
# MPIIGaze:     https://www.mpi-inf.mpg.de/departments/computer-vision-and-machine-learning/research/gaze-based-human-computer-interaction/appearance-based-gaze-estimation-in-the-wild
# =============================================================================

MPIIGAZE_RAW_ROOT = Path(r"PATH\TO\MPIIGaze")          # <-- set this
GAZE_CAPTURE_RAW_ROOT = Path(r"PATH\TO\GazeCapture")    # <-- set this

# === PROCESSED OUTPUT ROOTS ===
# Preprocessing scripts (training/preprocess/) write output here.
# Pointing at an SSD is recommended for faster DataLoader throughput.
PROJECT_ROOT = Path(__file__).resolve().parents[1]        # repo root (GLANCE/)
PROCESSED_ROOT = PROJECT_ROOT / "data" / "processed"      # default; override below if needed

MPIIGAZE_PROCESSED_ROOT = PROCESSED_ROOT / "mpiigaze"
GAZE_CAPTURE_PROCESSED_ROOT = PROCESSED_ROOT / "gazecapture"  # point at SSD path if needed

# === OUTPUT DIRS ===
CHECKPOINTS_DIR = PROJECT_ROOT / "models"
LOGS_DIR = PROJECT_ROOT / "docs" / "training_logs"
