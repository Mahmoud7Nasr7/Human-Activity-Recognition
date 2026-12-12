"""Member 2: Leak-Free Split & Scaling"""


def split_train_validation(X_train, y_train, subjects_train=None, val_size=0.2, random_state=42):
    """TODO (Member 2): Split Train/Val BEFORE scaling."""
    raise NotImplementedError("TODO: Implement in feature/preprocessing")


def scale_time_series(X_train, X_val, X_test):
    """TODO (Member 2): Fit StandardScaler on X_train ONLY, transform Val & Test."""
    raise NotImplementedError("TODO: Implement in feature/preprocessing")
