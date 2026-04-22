from __future__ import annotations

from pathlib import Path

import pandas as pd
from pandas.errors import EmptyDataError

from config import RAW_DIR


EXPECTED_FILES = {
    "fastf1_laps.csv": ["year", "round", "Driver", "LapNumber", "LapTime"],
    "openf1_stints.csv": ["session_key", "driver_number"],
    "openf1_pit.csv": ["session_key", "driver_number"],
    "openf1_position.csv": ["session_key"],
    "openf1_intervals.csv": ["session_key"],
    "openf1_race_control.csv": ["session_key"],
    "openf1_weather.csv": ["session_key"],
    "ergast_results.csv": ["year", "round"],
}


def check_sources() -> None:
    print(f"Checking raw sources in: {RAW_DIR}")
    for filename, required_cols in EXPECTED_FILES.items():
        path = RAW_DIR / filename
        if not path.exists():
            print(f"[MISSING] {filename}")
            continue

        try:
            df = pd.read_csv(path, nrows=5)
        except EmptyDataError:
            print(f"[WARN] {filename} is empty")
            continue
        missing_cols = [c for c in required_cols if c not in df.columns]
        if missing_cols:
            print(f"[WARN] {filename} missing columns: {missing_cols}")
        else:
            print(f"[OK] {filename}")


if __name__ == "__main__":
    check_sources()

