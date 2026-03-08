import numpy as np
import pandas as pd
from scipy import stats
from config import (
    WINDOW_SIZE, CN0_SIMILAR_THRESHOLD,
    POSITION_JUMP_THRESHOLD_M, CN0_STEP_THRESHOLD_DB
)


class GNSSFeatureEngine:
    def __init__(self, window_size=WINDOW_SIZE):
        self.window_size = window_size

    def extract_epoch_features(self, positions, satellites):
        records = []
        epochs = positions["epoch"].unique()

        for epoch in epochs:
            ep_sats = satellites[satellites["epoch"] == epoch]
            ep_pos = positions[positions["epoch"] == epoch]

            if len(ep_pos) == 0:
                continue

            ep_pos = ep_pos.iloc[0]
            cn0 = ep_sats["cn0"].values if len(ep_sats) > 0 else np.array([0])
            elev = ep_sats["elevation"].values if len(ep_sats) > 0 else np.array([0])
            azim = ep_sats["azimuth"].values if len(ep_sats) > 0 else np.array([0])

            feat = {
                "epoch": epoch,
                "cn0_mean": np.mean(cn0),
                "cn0_variance": np.var(cn0),
                "cn0_std": np.std(cn0),
                "cn0_spread": np.ptp(cn0),
                "cn0_max": np.max(cn0),
                "cn0_min": np.min(cn0),
                "cn0_median": np.median(cn0),
                "cn0_similar_count": self._count_similar(cn0, CN0_SIMILAR_THRESHOLD),
                "num_sats": len(ep_sats),
                "elevation_mean": np.mean(elev),
                "elevation_std": np.std(elev),
                "elevation_entropy": self._entropy(elev, 9),
                "azimuth_entropy": self._entropy(azim, 12),
                "elevation_spread": np.ptp(elev),
                "low_elev_ratio": np.mean(elev < 15) if len(elev) > 0 else 0,
                "hdop": ep_pos.get("hdop", 2.0),
                "vdop": ep_pos.get("vdop", 3.0),
                "latitude": ep_pos.get("latitude", 0),
                "longitude": ep_pos.get("longitude", 0),
                "altitude": ep_pos.get("altitude", 0),
                "speed_mps": ep_pos.get("speed_mps", 0),
                "course_deg": ep_pos.get("course_deg", 0),
                "n_constellations": ep_sats["constellation"].nunique()
                    if "constellation" in ep_sats.columns and len(ep_sats) > 0 else 1,
                "single_constellation": int(
                    ep_sats["constellation"].nunique() == 1
                ) if "constellation" in ep_sats.columns and len(ep_sats) > 0 else 0,
                "cn0_kurtosis": stats.kurtosis(cn0) if len(cn0) > 3 else 0,
                "cn0_skewness": stats.skew(cn0) if len(cn0) > 2 else 0,
                "cn0_avg_deviation": np.mean(np.abs(cn0 - np.mean(cn0))),
            }
            records.append(feat)

        df = pd.DataFrame(records)
        df = self._add_temporal_features(df)
        return df.fillna(0)

    def _add_temporal_features(self, df):
        lat_diff = np.radians(df["latitude"].diff())
        lon_diff = np.radians(df["longitude"].diff())
        lat_rad = np.radians(df["latitude"])

        a = (np.sin(lat_diff / 2) ** 2 +
             np.cos(lat_rad.shift(1)) * np.cos(lat_rad) *
             np.sin(lon_diff / 2) ** 2)
        df["position_delta_m"] = 2 * 6371000 * np.arcsin(np.sqrt(a.clip(0, 1)))
        df["computed_speed"] = df["position_delta_m"]

        df["speed_consistency"] = np.abs(df["computed_speed"] - df["speed_mps"])
        df["position_jump_flag"] = (df["position_delta_m"] > POSITION_JUMP_THRESHOLD_M).astype(int)

        df["alt_diff"] = df["altitude"].diff().abs()
        df["alt_diff_flag"] = (df["alt_diff"] > 50).astype(int)

        df["speed_diff"] = df["speed_mps"].diff().abs()
        df["speed_jerk"] = df["speed_diff"].diff().abs()

        heading_diff = df["course_deg"].diff()
        heading_diff = heading_diff.apply(
            lambda x: x - 360 if x > 180 else (x + 360 if x < -180 else x)
            if pd.notna(x) else 0
        )
        df["heading_rate"] = heading_diff.abs()

        df["position_smoothness"] = df["position_delta_m"].rolling(10, min_periods=1).std()

        df["cn0_mean_rolling_std"] = df["cn0_mean"].rolling(self.window_size, min_periods=1).std()
        df["cn0_var_rolling_mean"] = df["cn0_variance"].rolling(self.window_size, min_periods=1).mean()
        df["cn0_step"] = df["cn0_mean"].diff().abs()
        df["cn0_step_flag"] = (df["cn0_step"] > CN0_STEP_THRESHOLD_DB).astype(int)

        df["speed_rolling_std"] = df["speed_mps"].rolling(10, min_periods=1).std()

        return df

    def get_feature_columns(self):
        return [
            "cn0_mean", "cn0_variance", "cn0_std", "cn0_spread",
            "cn0_max", "cn0_min", "cn0_median", "cn0_similar_count",
            "num_sats", "elevation_mean", "elevation_std",
            "elevation_entropy", "azimuth_entropy", "elevation_spread",
            "low_elev_ratio", "hdop", "vdop",
            "n_constellations", "single_constellation",
            "cn0_kurtosis", "cn0_skewness", "cn0_avg_deviation",
            "position_delta_m", "computed_speed", "speed_consistency",
            "position_jump_flag", "alt_diff", "alt_diff_flag",
            "speed_diff", "speed_jerk", "heading_rate",
            "position_smoothness",
            "cn0_mean_rolling_std", "cn0_var_rolling_mean",
            "cn0_step", "cn0_step_flag", "speed_rolling_std",
        ]

    def create_windows(self, features, cols, window=30):
        data = features[cols].values
        windows = []
        for i in range(window, len(data)):
            windows.append(data[i - window:i])
        return np.array(windows)

    @staticmethod
    def _count_similar(values, threshold):
        count = 0
        for i in range(len(values)):
            for j in range(i + 1, len(values)):
                if abs(values[i] - values[j]) < threshold:
                    count += 1
        return count

    @staticmethod
    def _entropy(values, bins):
        if len(values) < 2:
            return 0
        hist, _ = np.histogram(values, bins=bins, density=True)
        hist = hist[hist > 0]
        return stats.entropy(hist)