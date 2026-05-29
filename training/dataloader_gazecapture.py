from pathlib import Path
from typing import Optional, Callable

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

from config import GAZE_CAPTURE_PROCESSED_ROOT


class GazeCaptureDataset(Dataset):
    """
    Loads processed GazeCapture data created by data_processing_gazecapture.py.

    Label format per line:
    Face Left Right Grid Xcam,Ycam Xdot,Ydot Device

    We will:
      - use the FACE image as input (for now)
      - use Xcam,Ycam (camera-space coordinates) as the regression target
    """

    def __init__(
        self,
        split: str = "train",
        image_size: int = 224,
        transform: Optional[Callable] = None,
        use_face: bool = True,
    ):
        """
        :param split: "train", "val", or "test"
        :param image_size: output image size (image_size x image_size)
        :param transform: optional transform (e.g. albumentations) taking {"image": img}
        :param use_face: if True, use face image path (we can extend to eyes later)
        """
        assert split in {"train", "val", "test"}, "split must be train/val/test"

        self.root: Path = GAZE_CAPTURE_PROCESSED_ROOT
        self.split = split
        self.image_size = image_size
        self.transform = transform
        self.use_face = use_face

        label_dir = self.root / "Label" / split
        if not label_dir.exists():
            raise FileNotFoundError(f"Label directory not found: {label_dir}")

        self.samples = []
        # Go through each subject's label file in this split
        for label_file in sorted(label_dir.glob("*.label")):
            with label_file.open("r") as f:
                header = f.readline().strip()  # skip the header line

                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    parts = line.split(" ")
                    # Expected 7 columns as defined in data_processing_gazecapture.py
                    if len(parts) != 7:
                        # You can print a warning here if you want to debug
                        continue

                    face_rel, left_rel, right_rel, grid_rel, cam_str, dot_str, device = parts

                    # XCam,YCam and XPts,YPts are stored as "x,y"
                    try:
                        x_cam, y_cam = map(float, cam_str.split(","))
                        x_dot, y_dot = map(float, dot_str.split(","))
                    except ValueError:
                        # Skip malformed lines
                        continue

                    sample = {
                        "face_path": self.root / "Image" / face_rel,
                        "left_path": self.root / "Image" / left_rel,
                        "right_path": self.root / "Image" / right_rel,
                        "grid_path": self.root / "Image" / grid_rel,
                        "x_cam": x_cam,
                        "y_cam": y_cam,
                        "x_dot": x_dot,
                        "y_dot": y_dot,
                        "device": device,
                    }
                    self.samples.append(sample)

        if not self.samples:
            raise RuntimeError(
                f"No samples found in {label_dir}. "
                f"Check that data_processing_gazecapture.py ran correctly."
            )

        print(
            f"[GazeCaptureDataset] Loaded {len(self.samples)} samples "
            f"from split='{split}'"
        )

    def __len__(self):
        return len(self.samples)

    def _load_image(self, path: Path) -> np.ndarray:
        """Load an image with OpenCV and convert BGR -> RGB."""
        img = cv2.imread(str(path))
        if img is None:
            raise FileNotFoundError(f"Failed to read image: {path}")
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        # resize to (image_size, image_size)
        img = cv2.resize(img, (self.image_size, self.image_size), interpolation=cv2.INTER_AREA)
        return img

    def __getitem__(self, idx: int):
        sample = self.samples[idx]

        # For now, just use the FACE image
        img_path = sample["face_path"]
        img = self._load_image(img_path)

        if self.transform is not None:
            # e.g. albumentations: transform(image=img)["image"]
            transformed = self.transform(image=img)
            img = transformed["image"]
        else:
            # Default: convert to tensor [C,H,W] in range [0,1]
            img = img.astype(np.float32) / 255.0
            img = np.transpose(img, (2, 0, 1))  # HWC -> CHW
            img = torch.from_numpy(img)

        # Target: camera-space coordinates (XCam, YCam)
        target = torch.tensor(
            [sample["x_cam"], sample["y_cam"]], dtype=torch.float32
        )

        return img, target


if __name__ == "__main__":
    # Test the dataset
    print("Testing GazeCaptureDataset...")
    print(f"Looking for data in: {GAZE_CAPTURE_PROCESSED_ROOT}")
    
    try:
        dataset = GazeCaptureDataset(split="train", image_size=224)
        print(f"Dataset size: {len(dataset)}")
        
        # Try loading one sample
        if len(dataset) > 0:
            img, target = dataset[0]
            print(f"Sample image shape: {img.shape}")
            print(f"Sample target: {target}")
    except FileNotFoundError as e:
        print(f"Error: {e}")
    except RuntimeError as e:
        print(f"Error: {e}")
