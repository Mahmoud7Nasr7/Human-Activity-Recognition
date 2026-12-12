"""Member 1: Data Loader for UCI HAR Inertial Signals -> (N, 128, 9)"""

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


def load_uci_har_dataset(dataset_path: str = "data/UCI HAR Dataset"):
    """TODO (Member 1): Return X_train, y_train, subjects_train, X_test, y_test, subjects_test."""
    raise NotImplementedError("TODO: Implement in feature/data-eda")
