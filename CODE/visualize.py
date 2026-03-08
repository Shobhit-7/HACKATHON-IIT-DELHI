import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import roc_curve, confusion_matrix, roc_auc_score
import os


def plot_training_history(history, save_path="models/training_history.png"):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

    ax1.plot(history["train_loss"], label="Train Loss", color="#ff6b6b")
    ax1.plot(history["val_loss"], label="Val Loss", color="#4ecdc4")
    ax1.set_title("Loss Curves")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Loss")
    ax1.legend()
    ax1.grid(True, alpha=0.3)

    ax2.plot(history["val_acc"], label="Val Accuracy", color="#45b7d1")
    ax2.set_title("Validation Accuracy")
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Accuracy")
    ax2.legend()
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {save_path}")


def plot_confusion_matrix(y_true, y_pred, labels=None,
                          save_path="models/confusion_matrix.png"):
    labels = labels or ["Authentic", "Spoofed"]
    cm = confusion_matrix(y_true, y_pred)

    fig, ax = plt.subplots(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=labels, yticklabels=labels, ax=ax)
    ax.set_title("Confusion Matrix")
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {save_path}")


def plot_roc_curve(y_true, y_proba, save_path="models/roc_curve.png"):
    fpr, tpr, _ = roc_curve(y_true, y_proba)
    auc = roc_auc_score(y_true, y_proba)

    fig, ax = plt.subplots(figsize=(8, 6))
    ax.plot(fpr, tpr, color="#ff6b6b", lw=2, label=f"AUC = {auc:.4f}")
    ax.plot([0, 1], [0, 1], "k--", alpha=0.5)
    ax.set_title("ROC Curve")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.legend()
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {save_path}")


def plot_feature_importance(importance_dict, top_n=15,
                            save_path="models/feature_importance.png"):
    sorted_feats = sorted(importance_dict.items(), key=lambda x: -x[1])[:top_n]
    names, values = zip(*sorted_feats)

    fig, ax = plt.subplots(figsize=(10, 6))
    ax.barh(range(len(names)), values, color="#4ecdc4")
    ax.set_yticks(range(len(names)))
    ax.set_yticklabels(names)
    ax.set_title(f"Top {top_n} Feature Importances")
    ax.set_xlabel("Importance")
    ax.invert_yaxis()
    ax.grid(True, alpha=0.3, axis="x")

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {save_path}")


def plot_spoofing_timeline(epochs, spoof_scores, labels,
                           save_path="models/spoof_timeline.png"):
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(14, 6), sharex=True)

    ax1.plot(epochs, spoof_scores, color="#ff6b6b", lw=1.5)
    ax1.axhline(0.5, color="yellow", ls="--", alpha=0.7, label="Threshold")
    ax1.fill_between(epochs, spoof_scores, alpha=0.3, color="#ff6b6b")
    ax1.set_ylabel("Spoof Score")
    ax1.set_title("Spoofing Detection Timeline")
    ax1.legend()
    ax1.grid(True, alpha=0.3)

    ax2.fill_between(epochs, labels, alpha=0.5, color="#e74c3c", label="Ground Truth")
    ax2.set_ylabel("Label (1=Spoofed)")
    ax2.set_xlabel("Epoch")
    ax2.legend()
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {save_path}")