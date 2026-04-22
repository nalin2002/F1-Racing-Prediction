from __future__ import annotations

from pathlib import Path

import pandas as pd
from pandas.errors import EmptyDataError

from config import PROCESSED_DIR, RAW_DIR


def _to_seconds(series: pd.Series) -> pd.Series:
    timed = pd.to_timedelta(series, errors="coerce")
    return timed.dt.total_seconds()


def _load_csv(path: Path) -> pd.DataFrame:
    if not path.exists():
        return pd.DataFrame()
    try:
        return pd.read_csv(path, low_memory=False)
    except EmptyDataError:
        return pd.DataFrame()


def load_raw_sources() -> dict[str, pd.DataFrame]:
    return {
        "laps": _load_csv(RAW_DIR / "fastf1_laps.csv"),
        "stints": _load_csv(RAW_DIR / "openf1_stints.csv"),
        "pit": _load_csv(RAW_DIR / "openf1_pit.csv"),
        "position": _load_csv(RAW_DIR / "openf1_position.csv"),
        "intervals": _load_csv(RAW_DIR / "openf1_intervals.csv"),
        "race_control": _load_csv(RAW_DIR / "openf1_race_control.csv"),
        "weather": _load_csv(RAW_DIR / "openf1_weather.csv"),
        "ergast_results": _load_csv(RAW_DIR / "ergast_results.csv"),
    }


def clean_fastf1_laps(laps: pd.DataFrame) -> pd.DataFrame:
    if laps.empty:
        return laps
    out = laps.copy()

    # Keep race-pace rows useful for strategy learning.
    out = out[out["IsAccurate"].fillna(False)]
    out["LapTimeSec"] = _to_seconds(out["LapTime"])
    out["Sector1TimeSec"] = _to_seconds(out["Sector1Time"])
    out["Sector2TimeSec"] = _to_seconds(out["Sector2Time"])
    out["Sector3TimeSec"] = _to_seconds(out["Sector3Time"])
    out["PitOutTimeSec"] = _to_seconds(out.get("PitOutTime"))
    out["PitInTimeSec"] = _to_seconds(out.get("PitInTime"))

    out = out.dropna(subset=["Driver", "LapNumber", "LapTimeSec", "year", "round"])
    out = out.sort_values(["year", "round", "Driver", "LapNumber"]).reset_index(drop=True)
    return out


def merge_strategy_sources(sources: dict[str, pd.DataFrame]) -> pd.DataFrame:
    laps = clean_fastf1_laps(sources["laps"])
    if laps.empty:
        return laps

    data = laps.copy()

    stints = sources["stints"]
    if not stints.empty and {"driver_number", "session_key", "lap_start", "lap_end"}.issubset(
        stints.columns
    ):
        stints = stints.rename(columns={"driver_number": "DriverNumber"})
        stints["lap_start"] = pd.to_numeric(stints["lap_start"], errors="coerce")
        stints["lap_end"] = pd.to_numeric(stints["lap_end"], errors="coerce")
        data["DriverNumber"] = pd.to_numeric(data["DriverNumber"], errors="coerce")
        data = data.merge(
            stints[
                ["session_key", "DriverNumber", "lap_start", "lap_end", "compound", "stint_number"]
            ],
            on=["session_key", "DriverNumber"],
            how="left",
        )
        in_stint = data["LapNumber"].between(data["lap_start"], data["lap_end"], inclusive="both")
        data = data[in_stint | data["lap_start"].isna()].copy()
        data = data.drop(columns=["lap_start", "lap_end"], errors="ignore")

    pits = sources["pit"]
    if not pits.empty and {"session_key", "driver_number", "lap_number"}.issubset(pits.columns):
        pits = pits.rename(columns={"driver_number": "DriverNumber", "lap_number": "LapNumber"})
        pits["pit_event"] = 1
        data = data.merge(
            pits[["session_key", "DriverNumber", "LapNumber", "pit_event"]],
            on=["session_key", "DriverNumber", "LapNumber"],
            how="left",
        )
    data["pit_event"] = data.get("pit_event", 0).fillna(0).astype(int)

    ergast = sources["ergast_results"]
    if not ergast.empty:
        data = data.merge(
            ergast[["year", "round", "Driver.code", "status"]],
            left_on=["year", "round", "Driver"],
            right_on=["year", "round", "Driver.code"],
            how="left",
        ).drop(columns=["Driver.code"], errors="ignore")

    data["lap_time_delta"] = data.groupby(["year", "round", "Driver"])["LapTimeSec"].diff()
    data["lap_time_rolling3"] = (
        data.groupby(["year", "round", "Driver"])["LapTimeSec"]
        .rolling(3, min_periods=1)
        .mean()
        .reset_index(level=[0, 1, 2], drop=True)
    )

    return data


def run_preparation() -> pd.DataFrame:
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    sources = load_raw_sources()
    merged = merge_strategy_sources(sources)
    merged.to_csv(PROCESSED_DIR / "lap_level_strategy_dataset.csv", index=False)
    print(f"Prepared dataset written to: {PROCESSED_DIR / 'lap_level_strategy_dataset.csv'}")
    return merged


if __name__ == "__main__":
    run_preparation()

