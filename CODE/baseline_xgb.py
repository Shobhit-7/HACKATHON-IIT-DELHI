import xgboost as xgb
import numpy as np
from sklearn.metrics import classification_report, roc_auc_score, confusion_matrix
from sklearn.model_selection import StratifiedKFold
from config import (
    XGB_N_ESTIMATORS, XGB_MAX_DEPTH, XGB_LEARNING_RATE,
    XGB_SUBSAMPLE, XGB_COLSAMPLE, XGB_SCALE_POS_WEIGHT,
    RANDOM_SEED, CV_FOLDS, LABEL_NAMES
)


class XGBSpoofDetector:
    def __init__(self):
        self.model = xgb.XGBClassifier(
            n_estimators=XGB_N_ESTIMATORS,
            max_depth=XGB_MAX_DEPTH,
            learning_rate=XGB_LEARNING_RATE,
            subsample=XGB_SUBSAMPLE,
            colsample_bytree=XGB_COLSAMPLE,
            scale_pos_weight=XGB_SCALE_POS_WEIGHT,
            eval_metric="logloss",
            use_label_encoder=False,
            random_state=RANDOM_SEED,
            n_jobs=-1,
        )
        self.feature_names = None

    def train(self, X_train, y_train, X_val=None, y_val=None, feature_names=None):
        self.feature_names = feature_names
        eval_set = [(X_train, y_train)]
        if X_val is not None:
            eval_set.append((X_val, y_val))
        self.model.fit(X_train, y_train, eval_set=eval_set, verbose=20)

    def predict(self, X):
        return self.model.predict(X)

    def predict_proba(self, X):
        return self.model.predict_proba(X)[:, 1]

    def evaluate(self, X_test, y_test):
        y_pred = self.predict(X_test)
        y_proba = self.predict_proba(X_test)

        report = classification_report(
            y_test, y_pred, target_names=LABEL_NAMES, output_dict=True
        )
        auc = roc_auc_score(y_test, y_proba)
        cm = confusion_matrix(y_test, y_pred)

        importance = dict(zip(
            self.feature_names or [f"f{i}" for i in range(X_test.shape[1])],
            self.model.feature_importances_,
        ))

        print("\n" + "=" * 50)
        print("  XGBOOST BASELINE RESULTS")
        print("=" * 50)
        print(classification_report(y_test, y_pred, target_names=LABEL_NAMES))
        print(f"  AUC-ROC: {auc:.4f}")
        print(f"\n  Top 5 Features:")
        for name, imp in sorted(importance.items(), key=lambda x: -x[1])[:5]:
            print(f"    {name}: {imp:.4f}")

        return {"report": report, "auc_roc": auc, "cm": cm, "importance": importance}

    def cross_validate(self, X, y, n_folds=CV_FOLDS):
        skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=RANDOM_SEED)
        scores = []
        for fold, (ti, vi) in enumerate(skf.split(X, y)):
            m = xgb.XGBClassifier(**self.model.get_params())
            m.fit(X[ti], y[ti], eval_set=[(X[vi], y[vi])], verbose=0)
            auc = roc_auc_score(y[vi], m.predict_proba(X[vi])[:, 1])
            scores.append(auc)
            print(f"    Fold {fold + 1}: AUC = {auc:.4f}")
        print(f"    Mean: {np.mean(scores):.4f} +/- {np.std(scores):.4f}")
        return scores