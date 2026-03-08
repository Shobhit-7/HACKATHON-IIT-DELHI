import numpy as np
import pandas as pd
from typing import Tuple
from config import BASE_LAT, BASE_LON, RANDOM_SEED


class GNSSSpoofSimulator:
    def __init__(self, seed=RANDOM_SEED):
        np.random.seed(seed)

    def generate_authentic(self, n_epochs=3600, n_sats=10):
        t = np.arange(n_epochs)
        speed = 12 + 3 * np.sin(t / 200)
        heading = np.cumsum(np.random.normal(0, 0.3, n_epochs))
        heading_rad = np.radians(heading)

        dx = np.cumsum(speed * np.cos(heading_rad))
        dy = np.cumsum(speed * np.sin(heading_rad))

        lat = BASE_LAT + dy / 111111
        lon = BASE_LON + dx / (111111 * np.cos(np.radians(BASE_LAT)))
        alt = 50 + 5 * np.sin(t / 300) + np.random.normal(0, 2, n_epochs)

        lat += np.random.normal(0, 2e-6, n_epochs)
        lon += np.random.normal(0, 2e-6, n_epochs)

        positions = pd.DataFrame({
            "epoch": t,
            "latitude": lat,
            "longitude": lon,
            "altitude": alt,
            "speed_mps": speed + np.random.normal(0, 0.5, n_epochs),
            "course_deg": np.degrees(heading_rad) % 360,
            "hdop": 1.2 + np.random.exponential(0.3, n_epochs),
            "vdop": 1.8 + np.random.exponential(0.4, n_epochs),
            "num_satellites": np.random.choice(range(7, 14), n_epochs),
            "fix_quality": 1,
        })

        sat_records = []
        for epoch in range(n_epochs):
            ns = positions.loc[epoch, "num_satellites"]
            for sid in range(ns):
                elev = np.random.uniform(10, 85)
                base_cn0 = 25 + 20 * np.sin(np.radians(elev))
                cn0 = np.clip(base_cn0 + np.random.normal(0, 3), 15, 50)
                sat_records.append({
                    "epoch": epoch,
                    "prn": sid + 1,
                    "elevation": elev,
                    "azimuth": np.random.uniform(0, 360),
                    "cn0": cn0,
                    "constellation": np.random.choice([1, 3, 5, 6]),
                })

        satellites = pd.DataFrame(sat_records)
        return positions, satellites

    def attack_position_offset(self, pos, sats, start=600,
                                offset_lat=0.005, offset_lon=0.003,
                                transition=5):
        pos = pos.copy()
        sats = sats.copy()
        labels = np.zeros(len(pos))

        mask = pos["epoch"] >= start
        labels[mask] = 1

        for i in range(transition):
            ep = start + i
            if ep < len(pos):
                frac = (i + 1) / transition
                pos.loc[pos["epoch"] == ep, "latitude"] += offset_lat * frac
                pos.loc[pos["epoch"] == ep, "longitude"] += offset_lon * frac

        full = pos["epoch"] >= (start + transition)
        pos.loc[full, "latitude"] += offset_lat
        pos.loc[full, "longitude"] += offset_lon

        spoofed = sats["epoch"] >= start
        mean_cn0 = sats.loc[spoofed, "cn0"].mean()
        sats.loc[spoofed, "cn0"] = mean_cn0 + np.random.normal(0, 1, spoofed.sum())

        onset = (sats["epoch"] >= start) & (sats["epoch"] < start + 10)
        sats.loc[onset, "cn0"] += 5
        sats.loc[spoofed, "constellation"] = 1

        return pos, sats, labels

    def attack_gradual_drift(self, pos, sats, start=300,
                              drift_rate=0.5, max_offset=500,
                              direction=45):
        pos = pos.copy()
        sats = sats.copy()
        labels = np.zeros(len(pos))
        dir_rad = np.radians(direction)

        for ep in range(start, len(pos)):
            drift_m = min(drift_rate * (ep - start), max_offset)
            pos.loc[ep, "latitude"] += drift_m * np.cos(dir_rad) / 111111
            pos.loc[ep, "longitude"] += drift_m * np.sin(dir_rad) / (
                111111 * np.cos(np.radians(pos.loc[ep, "latitude"]))
            )
            if drift_m > 10:
                labels[ep] = 1

        affected = sats["epoch"].isin(pos[labels == 1].index)
        if affected.sum() > 0:
            emean = sats.loc[affected].groupby("epoch")["cn0"].transform("mean")
            sats.loc[affected, "cn0"] = (
                0.7 * sats.loc[affected, "cn0"] + 0.3 * emean +
                np.random.normal(0, 0.5, affected.sum())
            )

        return pos, sats, labels

    def attack_trajectory_hijack(self, pos, sats, start=500,
                                  target_lat=37.8, target_lon=-122.5,
                                  speed=15):
        pos = pos.copy()
        sats = sats.copy()
        labels = np.zeros(len(pos))

        for ep in range(start, len(pos)):
            prev_lat = pos.loc[ep - 1, "latitude"] if ep > start else pos.loc[ep, "latitude"]
            prev_lon = pos.loc[ep - 1, "longitude"] if ep > start else pos.loc[ep, "longitude"]

            d = np.arctan2(target_lon - prev_lon, target_lat - prev_lat)
            pos.loc[ep, "latitude"] = prev_lat + speed * np.cos(d) / 111111
            pos.loc[ep, "longitude"] = prev_lon + speed * np.sin(d) / (
                111111 * np.cos(np.radians(prev_lat))
            )
            pos.loc[ep, "speed_mps"] = speed + np.random.normal(0, 0.3)
            labels[ep] = 1

        spoofed = sats["epoch"] >= start
        sats.loc[spoofed, "cn0"] = 38 + np.random.normal(0, 1.5, spoofed.sum())
        sats.loc[spoofed, "constellation"] = 1

        return pos, sats, labels

    def attack_sophisticated(self, pos, sats, start=400, offset_m=200):
        pos = pos.copy()
        sats = sats.copy()
        labels = np.zeros(len(pos))

        for ep in range(start, len(pos)):
            ramp = min((ep - start) / 300, 1.0)
            drift = offset_m * ramp / 111111
            pos.loc[ep, "latitude"] += drift
            pos.loc[ep, "longitude"] += drift * 0.7
            if ramp > 0.1:
                labels[ep] = 1

        spoofed = sats["epoch"] >= start
        if spoofed.sum() > 0:
            epoch_noise = {}
            for e in sats.loc[spoofed, "epoch"].unique():
                epoch_noise[e] = np.random.normal(0, 1)
            shared = sats.loc[spoofed, "epoch"].map(epoch_noise)
            sats.loc[spoofed, "cn0"] += shared * 0.5

        return pos, sats, labels

    def attack_meaconing(self, pos, sats, start=400, delay_m=300):
        pos = pos.copy()
        sats = sats.copy()
        labels = np.zeros(len(pos))

        replay_offset = 60
        for ep in range(start, len(pos)):
            src = max(0, ep - replay_offset)
            pos.loc[ep, "latitude"] = pos.loc[src, "latitude"]
            pos.loc[ep, "longitude"] = pos.loc[src, "longitude"]
            pos.loc[ep, "altitude"] = pos.loc[src, "altitude"]
            labels[ep] = 1

        spoofed = sats["epoch"] >= start
        sats.loc[spoofed, "cn0"] += 3
        mean_cn0 = sats.loc[spoofed, "cn0"].mean()
        sats.loc[spoofed, "cn0"] = (
            0.6 * sats.loc[spoofed, "cn0"] + 0.4 * mean_cn0
        )

        return pos, sats, labels

    def generate_full_dataset(self, n_scenarios=20, n_epochs=1800):
        all_pos, all_sats, all_labels = [], [], []
        offset = 0

        attacks = [
            self.attack_position_offset,
            self.attack_gradual_drift,
            self.attack_trajectory_hijack,
            self.attack_sophisticated,
            self.attack_meaconing,
        ]

        for i in range(n_scenarios):
            print(f"  Scenario {i + 1}/{n_scenarios}...", end=" ")
            pos, sats = self.generate_authentic(n_epochs, np.random.randint(7, 13))

            if i < n_scenarios // 2:
                labels = np.zeros(len(pos))
                print("authentic")
            else:
                attack_fn = attacks[i % len(attacks)]
                start_ep = np.random.randint(200, n_epochs // 2)
                pos, sats, labels = attack_fn(pos, sats, start=start_ep)
                print(f"attack: {attack_fn.__name__}")

            pos["epoch"] += offset
            sats["epoch"] += offset
            offset += n_epochs

            all_pos.append(pos)
            all_sats.append(sats)
            all_labels.append(labels)

        combined_pos = pd.concat(all_pos, ignore_index=True)
        combined_sats = pd.concat(all_sats, ignore_index=True)
        combined_labels = np.concatenate(all_labels)

        print(f"\n  Total epochs: {len(combined_pos)}")
        print(f"  Authentic: {(combined_labels == 0).sum()}")
        print(f"  Spoofed:   {(combined_labels == 1).sum()}")
        print(f"  Ratio:     {combined_labels.mean():.1%}")

        return combined_pos, combined_sats, combined_labels