"""Subject-aware splitting and train-only channel standardization."""
import numpy as np
from sklearn.model_selection import GroupShuffleSplit

class ChannelStandardizer:
    def __init__(self, eps=1e-8):
        self.mean_ = None
        self.std_ = None
        self.eps = eps

    def fit(self, X):
        
        self.mean_ = X.mean(axis=(0, 1), keepdims=True)
        self.std_ = X.std(axis=(0, 1), keepdims=True)
        self.std_ = np.maximum(self.std_, self.eps)
        return self

    def transform(self, X):
        if self.mean_ is None:
            raise RuntimeError("Call fit before transform.")
        return ((X - self.mean_) / self.std_).astype(np.float32)

    def fit_transform(self, X):
        return self.fit(X).transform(X)

def subject_train_val_split(X, y, subjects, val_size=0.2, random_state=42):
    """Split training data by subject, so a subject cannot occur in both sets."""
    splitter = GroupShuffleSplit(n_splits=1, test_size=val_size, random_state=random_state)
    train_idx, val_idx = next(splitter.split(X, y, groups=subjects))
    return (X[train_idx], y[train_idx], subjects[train_idx]), (X[val_idx], y[val_idx], subjects[val_idx])
