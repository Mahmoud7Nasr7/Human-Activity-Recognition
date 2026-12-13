import os
import numpy as np

SIGNAL_FILES = [
    "body_acc_x", "body_acc_y", "body_acc_z",
    "body_gyro_x", "body_gyro_y", "body_gyro_z",
    "total_acc_x", "total_acc_y", "total_acc_z",
]

ACTIVITY_LABELS = {
    0: "Walking",
    1: "Walking Upstairs",
    2: "Walking Downstairs",
    3: "Sitting",
    4: "Standing",
    5: "Laying",
}


def _load_signals(dataset_path: str, subset: str) -> np.ndarray:
    """Load the 9 inertial signal files for 'train' or 'test' -> (N, 128, 9)."""
    signals_dir = os.path.join(dataset_path, subset, "Inertial Signals")
    loaded_signals = []

    for signal in SIGNAL_FILES:
        file_path = os.path.join(signals_dir, f"{signal}_{subset}.txt")
        data = np.loadtxt(file_path, dtype=np.float32)
        loaded_signals.append(data)

    # loaded_signals shape: (9, N, 128) -> transpose to (N, 128, 9)
    return np.transpose(np.array(loaded_signals, dtype=np.float32), (1, 2, 0))


def load_uci_har_dataset(dataset_path: str = "data/UCI HAR Dataset"):
    """Load raw time-series sequences, 0-indexed labels, and subject IDs."""
    X_train = _load_signals(dataset_path, "train")
    X_test = _load_signals(dataset_path, "test")

    # Shift labels from 1..6 to 0..5
    y_train = np.loadtxt(os.path.join(dataset_path, "train", "y_train.txt"), dtype=np.int32) - 1
    y_test = np.loadtxt(os.path.join(dataset_path, "test", "y_test.txt"), dtype=np.int32) - 1

    subjects_train = np.loadtxt(os.path.join(dataset_path, "train", "subject_train.txt"), dtype=np.int32)
    subjects_test = np.loadtxt(os.path.join(dataset_path, "test", "subject_test.txt"), dtype=np.int32)

    return X_train, y_train, subjects_train, X_test, y_test, subjects_test


if __name__ == "__main__":
    X_tr, y_tr, sub_tr, X_te, y_te, sub_te = load_uci_har_dataset()
    print("X_train shape:", X_tr.shape, "| y_train shape:", y_tr.shape)
    print("X_test shape: ", X_te.shape, "| y_test shape: ", y_te.shape)
    print("Unique labels:", np.unique(y_tr))
    print("Missing values (train/test):", np.isnan(X_tr).sum(), np.isnan(X_te).sum())