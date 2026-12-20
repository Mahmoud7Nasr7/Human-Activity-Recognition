"""Loading utilities for the UCI HAR Inertial Signals dataset."""
from pathlib import Path
import numpy as np

SIGNALS = [
    "body_acc_x", "body_acc_y", "body_acc_z",
    "body_gyro_x", "body_gyro_y", "body_gyro_z",
    "total_acc_x", "total_acc_y", "total_acc_z",
]
ACTIVITY_NAMES = {
    1: "WALKING", 2: "WALKING_UPSTAIRS", 3: "WALKING_DOWNSTAIRS",
    4: "SITTING", 5: "STANDING", 6: "LAYING",
}

def _read_vector(path):
    return np.loadtxt(path, dtype=np.float32)

def load_split(dataset_dir, split):
    """Return X [N,128,9], y [N] (zero-based), subject [N]."""
    base = Path(dataset_dir) / split
    signal_dir = base / "Inertial Signals"
    arrays = [_read_vector(signal_dir / f"{name}_{split}.txt") for name in SIGNALS]
    # Each signal file has [N, 128]. Stack channels on the last axis.
    X = np.stack(arrays, axis=-1).astype(np.float32)
    y = _read_vector(base / f"y_{split}.txt").astype(np.int64) - 1
    subjects = _read_vector(base / f"subject_{split}.txt").astype(np.int64)
    if X.ndim != 3 or X.shape[1:] != (128, 9):
        raise ValueError(f"Expected X shape [N,128,9], got {X.shape}")
    if not (len(X) == len(y) == len(subjects)):
        raise ValueError("Mismatch between signal, label, and subject counts.")
    return X, y, subjects

def load_uci_har(dataset_dir):
    X_train, y_train, s_train = load_split(dataset_dir, "train")
    X_test, y_test, s_test = load_split(dataset_dir, "test")
    return (X_train, y_train, s_train), (X_test, y_test, s_test)
