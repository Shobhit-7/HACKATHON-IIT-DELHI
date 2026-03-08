import sys
import os
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import joblib

from config import (
    MODELS_DIR, NUM_SCENARIOS, EPOCHS_PER_SCENARIO,
    TIME_SERIES_FEATURES, WINDOW_SIZE, DEEP_BATCH_SIZE,
    TEST_SIZE, RANDOM_SEED
)
from utils import set_seed, print_banner, save_results, get_device
from spoof_simulator import GNSSSpoofSimulator
from feature_engine import GNSSFeatureEngine
from baseline_xgb import XGBSpoofDetector
from evaluate import full_evaluation, find_optimal_threshold
from visualize import (
    plot_training_history, plot_confusion_matrix,
    plot_roc_curve, plot_feature_importance, plot_spoofing_timeline
)
from demo_data_generator import generate_demo_json


def run_pipeline(quick_mode=False):
    set_seed(RANDOM_SEED)

    print_banner("STEP 1: GENERATING TRAINING DATA")
    simulator = GNSSSpoofSimulator()
    n_sc = 10 if quick_mode else NUM_SCENARIOS
    n_ep = 900 if quick_mode else EPOCHS_PER_SCENARIO
    positions, satellites, labels = simulator.generate_full_dataset(n_sc, n_ep)

    print_banner("STEP 2: EXTRACTING FEATURES")
    engine = GNSSFeatureEngine()
    feature_df = engine.extract_epoch_features(positions, satellites)
    feature_cols = engine.get_feature_columns()

    min_len = min(len(feature_df), len(labels))
    feature_df = feature_df.iloc[:min_len]
    labels = labels[:min_len]

    available_cols = [c for c in feature_cols if c in feature_df.columns]
    X = feature_df[available_cols].values
    y = labels

    print(f"  Features: {len(available_cols)}")
    print(f"  Samples:  {len(X)}")

    print_banner("STEP 3: TRAIN/TEST SPLIT")
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, stratify=y, random_state=RANDOM_SEED
    )
    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_test_s = scaler.transform(X_test)

    joblib.dump(scaler, os.path.join(MODELS_DIR, "scaler.pkl"))
    print(f"  Train: {len(X_train)} | Test: {len(X_test)}")

    print_banner("STEP 4A: TRAINING XGBOOST BASELINE")
    xgb_model = XGBSpoofDetector()
    xgb_model.train(X_train_s, y_train, X_test_s, y_test, available_cols)
    xgb_results = xgb_model.evaluate(X_test_s, y_test)

    xgb_proba = xgb_model.predict_proba(X_test_s)
    xgb_pred = xgb_model.predict(X_test_s)

    plot_confusion_matrix(y_test, xgb_pred)
    plot_roc_curve(y_test, xgb_proba)
    plot_feature_importance(xgb_results["importance"])

    joblib.dump(xgb_model.model, os.path.join(MODELS_DIR, "xgb_model.pkl"))

    if not quick_mode:
        print_banner("STEP 4B: TRAINING DEEP MODEL")
        try:
            import torch
            from torch.utils.data import DataLoader
            from deep_model import SpoofShieldNet, Trainer, GNSSDataset

            ts_cols = [c for c in TIME_SERIES_FEATURES if c in feature_df.columns]
            ts_data = feature_df[ts_cols].values[:min_len]

            ts_scaler = StandardScaler()
            ts_scaled = ts_scaler.fit_transform(ts_data)

            ws = WINDOW_SIZE
            ts_windows, static_feats, win_labels = [], [], []
            all_X_scaled = scaler.transform(X)

            for i in range(ws, len(ts_scaled)):
                ts_windows.append(ts_scaled[i - ws:i])
                static_feats.append(all_X_scaled[i])
                win_labels.append(y[i])

            ts_windows = np.array(ts_windows)
            static_feats = np.array(static_feats)
            win_labels = np.array(win_labels)

            split = int(0.8 * len(ts_windows))
            train_ds = GNSSDataset(
                ts_windows[:split], static_feats[:split], win_labels[:split]
            )
            val_ds = GNSSDataset(
                ts_windows[split:], static_feats[split:], win_labels[split:]
            )

            train_dl = DataLoader(train_ds, batch_size=DEEP_BATCH_SIZE, shuffle=True)
            val_dl = DataLoader(val_ds, batch_size=DEEP_BATCH_SIZE)

            model = SpoofShieldNet(
                ts_dim=len(ts_cols),
                static_dim=len(available_cols),
                window=ws,
            )
            trainer = Trainer(model, device=get_device())
            history = trainer.fit(train_dl, val_dl)

            plot_training_history(history)

            deep_metrics = trainer.evaluate(val_dl)
            print(f"\n  Deep Model Accuracy: {deep_metrics['accuracy']:.4f}")

            torch.save(model.state_dict(), os.path.join(MODELS_DIR, "deep_model.pth"))
            joblib.dump(ts_scaler, os.path.join(MODELS_DIR, "ts_scaler.pkl"))

        except ImportError:
            print("  PyTorch not available -- skipping deep model.")

    print_banner("STEP 5: FINAL EVALUATION")
    eval_results = full_evaluation(y_test, xgb_proba)
    save_results(eval_results, "evaluation_results.json")

    all_proba = xgb_model.predict_proba(scaler.transform(X))
    plot_spoofing_timeline(np.arange(len(y)), all_proba, y)

    print_banner("GENERATING HTML DEMO DATA")
    generate_demo_json()

    print_banner("PIPELINE COMPLETE")
    print(f"  XGBoost AUC-ROC: {xgb_results['auc_roc']:.4f}")
    print(f"  All outputs saved to: {MODELS_DIR}/")
    print(f"  Open index.html in browser for the prototype dashboard!")


if __name__ == "__main__":
    quick = "--quick" in sys.argv
    demo = "--demo" in sys.argv

    if demo:
        generate_demo_json()
        print("Open index.html in your browser!")
    else:
        run_pipeline(quick_mode=quick)