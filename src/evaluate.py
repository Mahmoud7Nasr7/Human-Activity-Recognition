"""Member 5: Evaluation, Confusion Matrix & Error Analysis"""


def plot_learning_curves(history, title="Learning Curves", save_path=None):
    """TODO (Member 5): Plot train/val loss & accuracy."""
    raise NotImplementedError("TODO: Implement in feature/evaluation")


def evaluate_model(model, X_test, y_test, save_cm_path=None):
    """TODO (Member 5): Evaluate on test set & plot Confusion Matrix."""
    raise NotImplementedError("TODO: Implement in feature/evaluation")


def analyze_most_confused(cm, top_k=5):
    """TODO (Member 5): Print top confused activity pairs."""
    raise NotImplementedError("TODO: Implement in feature/evaluation")
