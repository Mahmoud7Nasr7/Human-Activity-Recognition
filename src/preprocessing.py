import numpy as np
from sklearn.model_selection import GroupShuffleSplit
from sklearn.preprocessing import StandardScaler


def split_train_val_by_subject(
    X_train: np.ndarray,
    y_train: np.ndarray,
    subjects_train: np.ndarray,
    val_size: float = 0.2,
    random_state: int = 42,
):
    """Split train set into train and validation sets with zero subject overlap."""
    gss = GroupShuffleSplit(n_splits=1, test_size=val_size, random_state=random_state)
    train_idx, val_idx = next(gss.split(X_train, y_train, groups=subjects_train))

    return (
        X_train[train_idx],
        y_train[train_idx],
        subjects_train[train_idx],
        X_train[val_idx],
        y_train[val_idx],
        subjects_train[val_idx],
    )


def scale_time_series(
    X_train: np.ndarray,
    X_val: np.ndarray,
    X_test: np.ndarray,
):
    
    n_channels = X_train.shape[2]  #fit scaler per channel
    scaler = StandardScaler()

   
    X_train_2d = X_train.reshape(-1, n_channels)  #reshape to 2D for scaling
    X_val_2d = X_val.reshape(-1, n_channels) 
    X_test_2d = X_test.reshape(-1, n_channels)

    X_train_scaled = scaler.fit_transform(X_train_2d).reshape(X_train.shape).astype(np.float32)
    X_val_scaled = scaler.transform(X_val_2d).reshape(X_val.shape).astype(np.float32)
    X_test_scaled = scaler.transform(X_test_2d).reshape(X_test.shape).astype(np.float32)

    return X_train_scaled, X_val_scaled, X_test_scaled, scaler


def preprocess_dataset(
    X_train: np.ndarray,
    y_train: np.ndarray,
    subjects_train: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    val_size: float = 0.2,
    random_state: int = 42,
):
    
    X_tr, y_tr, sub_tr, X_val, y_val, sub_val = split_train_val_by_subject(
        X_train,
        y_train,
        subjects_train,
        val_size=val_size,
        random_state=random_state,
    )

    X_tr_s, X_val_s, X_te_s, scaler = scale_time_series(X_tr, X_val, X_test)

    return {
        "X_train": X_tr_s,
        "y_train": y_tr,
        "subjects_train": sub_tr,
        "X_val": X_val_s,
        "y_val": y_val,
        "subjects_val": sub_val,
        "X_test": X_te_s,
        "y_test": y_test,
        "scaler": scaler,
    }


if __name__ == "__main__":
    from src.data_loader import load_uci_har_dataset

    X_tr, y_tr, sub_tr, X_te, y_te, _ = load_uci_har_dataset()
    data = preprocess_dataset(X_tr, y_tr, sub_tr, X_te, y_te)

    overlap = set(data["subjects_train"]).intersection(set(data["subjects_val"]))
    assert len(overlap) == 0, f"Subject leakage detected: {overlap}"

    print("X_train:", data["X_train"].shape, "| y_train:", data["y_train"].shape)
    print("X_val:  ", data["X_val"].shape,   "| y_val:  ", data["y_val"].shape)
    print("X_test: ", data["X_test"].shape,  "| y_test: ", data["y_test"].shape)
    print("Subject overlap (train vs val):", len(overlap))
    print("Train channel means (approx 0):", np.round(data["X_train"].mean(axis=(0, 1)), 4))
    print("Train channel stds  (approx 1):", np.round(data["X_train"].std(axis=(0, 1)), 4))