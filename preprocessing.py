"""Shared data loading and preprocessing for the PneumoniaMNIST project.

Supported resolutions: 28, 64, 128, 224.
The resolution extension uses 28, 64 and 128 by default.
"""
import os
import random

import cv2
import numpy as np

SEED = 42
DATA_DIR = "data"
CONFIGS = ["original", "clahe", "he"]
SUPPORTED_SIZES = (28, 64, 128, 224)

# CLAHE parameters are selected on validation data by run_svm.py.
# Keeping the same tile-grid candidates at each resolution makes the number
# of local regions comparable; the pixel size of each tile scales with image size.
CLAHE_CLIP_LIMITS = [1.0, 2.0, 3.0, 4.0]
CLAHE_TILE_GRIDS = [(2, 2), (4, 4), (7, 7)]


def set_seed(seed: int = SEED) -> None:
    """Set random seeds for Python, NumPy and PyTorch (when installed)."""
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
        if hasattr(torch.backends, "cudnn"):
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False
    except ImportError:
        pass


def load_data(root: str = DATA_DIR, size: int = 28):
    """Load official PneumoniaMNIST splits at the requested resolution.

    Returns:
        {"train": (X, y), "val": (X, y), "test": (X, y)}
        X is uint8 with shape (N, size, size), values 0..255.
        y is int with 0=Normal and 1=Pneumonia.
    """
    if size not in SUPPORTED_SIZES:
        raise ValueError(
            f"Unsupported size={size}. Choose one of {SUPPORTED_SIZES}."
        )

    try:
        from medmnist import PneumoniaMNIST
    except ImportError as exc:
        raise ImportError(
            "medmnist is not installed. Install it with: pip install -U medmnist"
        ) from exc

    os.makedirs(root, exist_ok=True)
    splits = {}
    for split_name in ("train", "val", "test"):
        ds = PneumoniaMNIST(
            split=split_name,
            download=True,
            root=root,
            size=size,
        )
        X = np.asarray(ds.imgs, dtype=np.uint8)
        # Be tolerant if a package version returns a singleton channel dimension.
        if X.ndim == 4 and X.shape[-1] == 1:
            X = X[..., 0]
        if X.ndim != 3 or X.shape[1:] != (size, size):
            raise ValueError(
                f"Unexpected image shape for {split_name}, size={size}: {X.shape}"
            )

        y = np.asarray(ds.labels).reshape(-1).astype(int)
        if len(X) != len(y):
            raise ValueError(f"Image/label count mismatch in split '{split_name}'.")
        splits[split_name] = (X, y)

    return splits


# ------------------------------------------------------------------ processing
def apply_clahe(
    imgs: np.ndarray,
    clip_limit: float = 2.0,
    tile_grid=(4, 4),
) -> np.ndarray:
    """Apply CLAHE to a batch of uint8 grayscale images (N, H, W)."""
    clahe = cv2.createCLAHE(
        clipLimit=float(clip_limit),
        tileGridSize=tuple(tile_grid),
    )
    return np.stack([clahe.apply(im) for im in imgs]).astype(np.uint8)


def apply_he(imgs: np.ndarray) -> np.ndarray:
    """Apply global histogram equalization to uint8 grayscale images."""
    return np.stack([cv2.equalizeHist(im) for im in imgs]).astype(np.uint8)


def preprocess(imgs: np.ndarray, method: str = "original", **params) -> np.ndarray:
    """Apply one preprocessing configuration; return uint8 images."""
    if method == "original":
        return imgs.copy()
    if method == "clahe":
        return apply_clahe(imgs, **params)
    if method == "he":
        return apply_he(imgs)
    raise ValueError(f"Unknown preprocessing method: {method}")


def normalize(imgs: np.ndarray) -> np.ndarray:
    """Convert uint8 intensities to float32 in [0, 1]."""
    return imgs.astype(np.float32) / 255.0


def get_features_ready(imgs: np.ndarray, method: str = "original", **params):
    """Apply preprocessing and normalization; output shape is (N, H, W)."""
    return normalize(preprocess(imgs, method, **params))
