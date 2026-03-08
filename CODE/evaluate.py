import numpy as np
from sklearn.metrics import (
    classification_report, confusion_matrix, roc_auc_score,
    precision_recall_curve, roc_curve, f1_score
)
from config import LABEL_NAMES


def full_evaluation(y_true, y_proba, threshold=0.5):
    y_pred = (y_proba > threshold).astype(int)

    report = classification_report(
        y_true, y_pred, target_names=LABEL_NAMES, output_dict=True
    )
    cm = confusion_matrix(y_true, y_pred)
    auc = roc_auc_score(y_true, y_proba)
    f1 = f1_score(y_true, y_pred)

    latency = compute_detection_latency(y_true, y_pred)

    tn, fp, fn, tp = cm.ravel()
    fpr = fp / (fp + tn) if (fp + tn) > 0 else 0
    fnr = fn / (fn + tp) if (fn + tp) > 0 else 0

    results = {
        "accuracy": report["accuracy"],
        "precision_spoofed": report["Spoofed"]["precision"],
        "recall_spoofed": report["Spoofed"]["recall"],
        "f1_spoofed": report["Spoofed"]["f1-score"],
        "auc_roc": auc,
        "false_positive_rate": fpr,
        "false_negative_rate": fnr,
        "detection_latency_epochs": latency,
        "confusion_matrix": cm,
        "classification_report": report,
    }

    print("\n" + "=" * 60)
    print("  SPOOFSHIELD EVALUATION REPORT")
    print("=" * 60)
    print(classification_report(y_true, y_pred, target_names=LABEL_NAMES))
    print(f"  AUC-ROC:             {auc:.4f}")
    print(f"  False Positive Rate: {fpr:.4f}")
    print(f"  False Negative Rate: {fnr:.4f}")
    print(f"  Detection Latency:   {latency:.1f} epochs")
    print("=" * 60)

    return results


def compute_detection_latency(y_true, y_pred):
    latencies = []
    in_attack = False
    attack_start = 0

    for i in range(len(y_true)):
        if y_true[i] == 1 and not in_attack:
            in_attack = True
            attack_start = i
        elif y_true[i] == 0 and in_attack:
            in_attack = False

        if in_attack and y_pred[i] == 1:
            latencies.append(i - attack_start)
            in_attack = False

    return np.mean(latencies) if latencies else float("inf")


def find_optimal_threshold(y_true, y_proba):
    best_f1, best_t = 0, 0.5
    for t in np.arange(0.1, 0.9, 0.01):
        f1 = f1_score(y_true, (y_proba > t).astype(int))
        if f1 > best_f1:
            best_f1, best_t = f1, t
    return best_t, best_f1