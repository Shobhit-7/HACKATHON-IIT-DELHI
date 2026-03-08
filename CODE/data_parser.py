import pynmea2
import pandas as pd
import numpy as np
from typing import Dict


class NMEAParser:
    def __init__(self):
        self.positions = []
        self.satellites = []
        self.dop_data = []

    def parse_file(self, filepath):
        with open(filepath, "r") as f:
            for line_num, line in enumerate(f):
                line = line.strip()
                if not line:
                    continue
                try:
                    msg = pynmea2.parse(line)
                    self._route_message(msg, line_num)
                except pynmea2.ParseError:
                    continue

        return {
            "positions": pd.DataFrame(self.positions),
            "satellites": pd.DataFrame(self.satellites),
            "dop": pd.DataFrame(self.dop_data),
        }

    def _route_message(self, msg, line_num):
        if isinstance(msg, pynmea2.GGA):
            self._parse_gga(msg, line_num)
        elif isinstance(msg, pynmea2.GSV):
            self._parse_gsv(msg, line_num)
        elif isinstance(msg, pynmea2.GSA):
            self._parse_gsa(msg, line_num)
        elif isinstance(msg, pynmea2.RMC):
            self._parse_rmc(msg, line_num)

    def _parse_gga(self, msg, line_num):
        try:
            self.positions.append({
                "line": line_num,
                "timestamp": str(msg.timestamp) if msg.timestamp else None,
                "latitude": msg.latitude if msg.latitude else np.nan,
                "longitude": msg.longitude if msg.longitude else np.nan,
                "altitude": float(msg.altitude) if msg.altitude else np.nan,
                "fix_quality": int(msg.gps_qual) if msg.gps_qual else 0,
                "num_satellites": int(msg.num_sats) if msg.num_sats else 0,
                "hdop": float(msg.horizontal_dil) if msg.horizontal_dil else np.nan,
            })
        except (ValueError, AttributeError):
            pass

    def _parse_gsv(self, msg, line_num):
        try:
            for i in range(1, 5):
                prn = getattr(msg, f"sv_prn_num_{i}", None)
                if prn:
                    self.satellites.append({
                        "line": line_num,
                        "prn": int(prn),
                        "elevation": float(getattr(msg, f"elevation_deg_{i}", 0) or 0),
                        "azimuth": float(getattr(msg, f"azimuth_{i}", 0) or 0),
                        "cn0": float(getattr(msg, f"snr_{i}", 0) or 0),
                    })
        except (ValueError, AttributeError):
            pass

    def _parse_gsa(self, msg, line_num):
        try:
            self.dop_data.append({
                "line": line_num,
                "fix_mode": int(msg.mode_fix_type) if msg.mode_fix_type else 0,
                "pdop": float(msg.pdop) if msg.pdop else np.nan,
                "hdop": float(msg.hdop) if msg.hdop else np.nan,
                "vdop": float(msg.vdop) if msg.vdop else np.nan,
            })
        except (ValueError, AttributeError):
            pass

    def _parse_rmc(self, msg, line_num):
        try:
            speed_knots = float(msg.spd_over_grnd) if msg.spd_over_grnd else 0
            speed_mps = speed_knots * 0.514444
            course = float(msg.true_course) if msg.true_course else 0
            if self.positions:
                self.positions[-1]["speed_mps"] = speed_mps
                self.positions[-1]["course_deg"] = course
        except (ValueError, AttributeError):
            pass


class AndroidGNSSParser:
    def parse_file(self, filepath):
        measurements = []
        with open(filepath, "r") as f:
            for line in f:
                if line.startswith("Raw,"):
                    parts = line.strip().split(",")
                    if len(parts) >= 29:
                        try:
                            measurements.append({
                                "utc_time_ms": int(parts[1]),
                                "time_nanos": int(parts[2]),
                                "svid": int(parts[11]),
                                "constellation": int(parts[10]),
                                "cn0_dbhz": float(parts[15]),
                                "pseudorange_rate_mps": float(parts[16]),
                                "accumulated_delta_range": float(parts[20]),
                                "carrier_freq_hz": float(parts[24]) if parts[24] else 0,
                                "agc_db": float(parts[26]) if len(parts) > 26 and parts[26] else 0,
                            })
                        except (ValueError, IndexError):
                            continue
        return pd.DataFrame(measurements)