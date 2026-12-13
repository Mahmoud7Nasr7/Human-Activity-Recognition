import os
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report,
)

CLASS_NAMES = [
    "Walking",
    "Walking Upstairs",
    "Walking Downstairs",
    "Sitting",
    "Standing",
    "Laying",
]


def _safe_slug(exp_name: str) -> str:
    return (
        exp_name.lower()
        .replace(":", "")
        .replace("(", "")
        .replace(")", "")
        .replace("+", "plus")
        .replace("-", "_")
        .replace(" ", "_")
    )


def compute_metrics(y_true, y_pred):
    """Compute all required multi-class classification metrics."""
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision_macro": float(precision_score(y_true, y_pred, average="macro", zero_division=0)),
        "recall_macro": float(recall_score(y_true, y_pred, average="macro", zero_division=0)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "confusion_matrix": confusion_matrix(y_true, y_pred).tolist(),
    }


def plot_training_curves(history, exp_name, save_dir="results"):
    """Plot and save Training & Validation Loss and Accuracy curves."""
    os.makedirs(save_dir, exist_ok=True)
    hist = history.history if hasattr(history, "history") else history

    fig, axes = plt.subplots(1, 2, figsize=(12, 4))

    axes[0].plot(hist.get("loss", []), label="Train Loss", linewidth=2)
    axes[0].plot(hist.get("val_loss", []), label="Val Loss", linewidth=2)
    axes[0].set_title(f"{exp_name} — Loss")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    axes[1].plot(hist.get("accuracy", []), label="Train Accuracy", linewidth=2)
    axes[1].plot(hist.get("val_accuracy", []), label="Val Accuracy", linewidth=2)
    axes[1].set_title(f"{exp_name} — Accuracy")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Accuracy")
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    plt.tight_layout()
    out_path = os.path.join(save_dir, f"{_safe_slug(exp_name)}_curves.png")
    plt.savefig(out_path, dpi=150)
    plt.close()
    return out_path


def plot_confusion_matrix(y_true, y_pred, exp_name, class_names=CLASS_NAMES, save_dir="results"):
    """Plot and save Confusion Matrix heatmap."""
    os.makedirs(save_dir, exist_ok=True)
    cm = confusion_matrix(y_true, y_pred)

    plt.figure(figsize=(8, 6))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=class_names,
        yticklabels=class_names,
    )
    plt.title(f"{exp_name} — Confusion Matrix")
    plt.xlabel("Predicted Activity")
    plt.ylabel("Actual Activity")
    plt.tight_layout()

    out_path = os.path.join(save_dir, f"{_safe_slug(exp_name)}_cm.png")
    plt.savefig(out_path, dpi=150)
    plt.close()
    return out_path


def evaluate_model(model, history, X_test, y_test, exp_name, class_names=CLASS_NAMES, save_dir="results"):
    """Full evaluation pipeline for a single trained model."""
    os.makedirs(save_dir, exist_ok=True)

    y_probs = model.predict(X_test, verbose=0)
    y_pred = np.argmax(y_probs, axis=1)
    metrics = compute_metrics(y_test, y_pred)
    per_class_f1 = f1_score(y_test, y_pred, average=None, zero_division=0)

    curves_path = plot_training_curves(history, exp_name, save_dir=save_dir)
    cm_path = plot_confusion_matrix(y_test, y_pred, exp_name, class_names=class_names, save_dir=save_dir)

    print(f"\n==================== {exp_name} ====================")
    print(f"Parameters : {model.count_params():,}")
    print(f"Accuracy   : {metrics['accuracy']:.4f}")
    print(f"Precision  : {metrics['precision_macro']:.4f}")
    print(f"Recall     : {metrics['recall_macro']:.4f}")
    print(f"Macro F1   : {metrics['macro_f1']:.4f}\n")
    print(classification_report(y_test, y_pred, target_names=class_names, zero_division=0))

    result_record = {
        "Experiment": exp_name,
        "Params": int(model.count_params()),
        "Accuracy": round(metrics["accuracy"], 4),
        "Precision (Macro)": round(metrics["precision_macro"], 4),
        "Recall (Macro)": round(metrics["recall_macro"], 4),
        "Macro F1": round(metrics["macro_f1"], 4),
        "per_class_f1": {
            class_names[i]: round(float(per_class_f1[i]), 4) for i in range(len(class_names))
        },
        "confusion_matrix": metrics["confusion_matrix"],
        "curves_path": curves_path,
        "cm_path": cm_path,
    }

    with open(os.path.join(save_dir, f"{_safe_slug(exp_name)}_metrics.json"), "w", encoding="utf-8") as f:
        json.dump(result_record, f, indent=2)

    return result_record


def compare_experiments(results_list, class_names=CLASS_NAMES, save_dir="results"):
    """Compare all 4 experiments (CNN, LSTM, CNN-LSTM, Improved) and print top confusions."""
    os.makedirs(save_dir, exist_ok=True)

    exclude_keys = {"confusion_matrix", "per_class_f1", "curves_path", "cm_path"}
    rows = [{k: v for k, v in r.items() if k not in exclude_keys} for r in results_list]
    df = pd.DataFrame(rows)

    print("\n==================== FINAL 4-MODEL COMPARISON ====================")
    print(df.to_string(index=False))
    df.to_csv(os.path.join(save_dir, "comparison_table.csv"), index=False)

    # Save per-activity F1 breakdown table
    per_class_rows = []
    for r in results_list:
        row = {"Experiment": r["Experiment"]}
        row.update(r.get("per_class_f1", {}))
        per_class_rows.append(row)
    df_per_class = pd.DataFrame(per_class_rows)
    df_per_class.to_csv(os.path.join(save_dir, "per_class_f1_table.csv"), index=False)

    ax = df.set_index("Experiment")[["Accuracy", "Precision (Macro)", "Recall (Macro)", "Macro F1"]].plot(
        kind="bar", figsize=(11, 5), rot=15
    )
    ax.set_ylim(0, 1.12)
    ax.set_ylabel("Score")
    ax.set_title("HAR Models Performance Comparison (Test Set)")
    ax.grid(axis="y", alpha=0.3)
    for container in ax.containers:
        ax.bar_label(container, fmt="%.3f", fontsize=8, padding=2, rotation=90)
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, "models_comparison.png"), dpi=150)
    plt.close()

    print("\n==================== PER-ACTIVITY F1-SCORE BREAKDOWN ====================")
    print(df_per_class.to_string(index=False))

    print("\n==================== ERROR ANALYSIS (TOP CONFUSIONS) ====================")
    for r in results_list:
        cm = np.array(r["confusion_matrix"])
        np.fill_diagonal(cm, 0)
        pairs = []
        for i in range(cm.shape[0]):
            for j in range(cm.shape[1]):
                if cm[i, j] > 0:
                    pairs.append((int(cm[i, j]), class_names[i], class_names[j]))
        pairs.sort(reverse=True)
        print(f"\n{r['Experiment']}:")
        for count, actual, pred in pairs[:4]:
            print(f"  - Actual: {actual:20s} -> Predicted: {pred:20s} ({count} errors)")

    return df
