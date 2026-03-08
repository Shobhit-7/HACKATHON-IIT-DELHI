import numpy as np


class SpoofShieldEnsemble:
    def __init__(self, xgb_model, deep_model, deep_trainer,
                 xgb_weight=0.4, deep_weight=0.6):
        self.xgb = xgb_model
        self.deep = deep_model
        self.trainer = deep_trainer
        self.w_xgb = xgb_weight
        self.w_deep = deep_weight

    def predict_proba(self, X_static, ts_loader=None):
        xgb_proba = self.xgb.predict_proba(X_static)

        if ts_loader is not None:
            deep_metrics = self.trainer.evaluate(ts_loader)
            deep_proba = deep_metrics["predictions"]
            min_len = min(len(xgb_proba), len(deep_proba))
            combined = (
                self.w_xgb * xgb_proba[:min_len] +
                self.w_deep * deep_proba[:min_len]
            )
        else:
            combined = xgb_proba

        return combined

    def predict(self, X_static, ts_loader=None, threshold=0.5):
        proba = self.predict_proba(X_static, ts_loader)
        return (proba > threshold).astype(int)