import numpy as np
import json
import os


def generate_demo_json(output_path="demo_data.json"):
    np.random.seed(42)
    n = 600
    attack_start = 200
    attack_end = 450

    t = np.arange(n)

    base_lat, base_lon = 37.7749, -122.4194
    auth_lat = base_lat + np.cumsum(np.random.normal(3e-6, 1e-6, n))
    auth_lon = base_lon + np.cumsum(np.random.normal(2e-6, 1e-6, n))

    rep_lat = auth_lat.copy()
    rep_lon = auth_lon.copy()
    for i in range(attack_start, attack_end):
        drift = (i - attack_start) * 0.00001
        rep_lat[i] += drift
        rep_lon[i] += drift * 0.7
    rep_lat[attack_end:] += (attack_end - attack_start) * 0.00001
    rep_lon[attack_end:] += (attack_end - attack_start) * 0.00001 * 0.7

    cn0_mean = (38 + np.random.normal(0, 2, n)).tolist()
    cn0_var = 25 + np.random.normal(0, 3, n)
    cn0_var[attack_start:attack_end] = 5 + np.random.normal(0, 1, attack_end - attack_start)
    cn0_var = cn0_var.tolist()

    score = np.random.uniform(0.01, 0.15, n)
    attack_len = attack_end - attack_start + 7
    ramp = 0.6 + 0.3 * np.sin(np.linspace(0, np.pi, attack_len))
    score[attack_start - 2:attack_end + 5] = np.clip(
        ramp + np.random.normal(0, 0.05, attack_len), 0, 1
    )
    score = score.tolist()

    labels = np.zeros(n)
    labels[attack_start:attack_end] = 1

    num_sats = np.random.randint(8, 13, n).tolist()
    hdop = (1.2 + np.random.exponential(0.3, n)).tolist()
    speed = (15 + np.random.normal(0, 1, n)).tolist()
    alt = 100 + np.random.normal(0, 5, n)
    alt[attack_start:attack_end] += np.random.normal(0, 15, attack_end - attack_start)
    alt = alt.tolist()

    pos_dev = np.sqrt(
        (rep_lat - auth_lat) ** 2 + (rep_lon - auth_lon) ** 2
    ) * 111111

    data = {
        "n_epochs": n,
        "attack_start": attack_start,
        "attack_end": attack_end,
        "detected_epoch": attack_start + 3,
        "time": t.tolist(),
        "auth_lat": auth_lat.tolist(),
        "auth_lon": auth_lon.tolist(),
        "rep_lat": rep_lat.tolist(),
        "rep_lon": rep_lon.tolist(),
        "cn0_mean": cn0_mean,
        "cn0_variance": cn0_var,
        "spoof_score": score,
        "labels": labels.tolist(),
        "num_sats": num_sats,
        "hdop": hdop,
        "speed": speed,
        "altitude": alt,
        "position_deviation_m": pos_dev.tolist(),
    }

    with open(output_path, "w") as f:
        json.dump(data, f)

    print(f"  Demo data saved to {output_path}")
    return data


if __name__ == "__main__":
    generate_demo_json()
    