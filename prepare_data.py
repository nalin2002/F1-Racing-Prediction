from __future__ import annotations

from pathlib import Path

import numpy as np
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


def _pit_stop_schedule(sources: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Return raw pit stop laps keyed by OpenF1/FastF1 session and driver."""
    chunks: list[pd.DataFrame] = []

    openf1_pit = sources["pit"]
    if not openf1_pit.empty and {"session_key", "driver_number", "lap_number"}.issubset(
        openf1_pit.columns
    ):
        pit = openf1_pit.rename(
            columns={"driver_number": "DriverNumber", "lap_number": "pit_lap"}
        ).copy()
        keep_cols = ["session_key", "DriverNumber", "pit_lap"]
        for optional_col in ["pit_duration", "lane_duration", "stop_duration"]:
            if optional_col in pit.columns:
                keep_cols.append(optional_col)
        pit = pit[keep_cols]
        pit["pit_source"] = "openf1"
        chunks.append(pit)

    raw_laps = sources["laps"]
    if not raw_laps.empty and {"session_key", "DriverNumber", "LapNumber", "PitInTime"}.issubset(
        raw_laps.columns
    ):
        fastf1_pit = raw_laps[raw_laps["PitInTime"].notna()].copy()
        if not fastf1_pit.empty:
            fastf1_pit = fastf1_pit.rename(columns={"LapNumber": "pit_lap"})
            fastf1_pit = fastf1_pit[["session_key", "DriverNumber", "pit_lap"]]
            fastf1_pit["pit_source"] = "fastf1"
            chunks.append(fastf1_pit)

    if not chunks:
        return pd.DataFrame(columns=["session_key", "DriverNumber", "pit_lap", "pit_source"])

    schedule = pd.concat(chunks, ignore_index=True, sort=False)
    schedule["session_key"] = pd.to_numeric(schedule["session_key"], errors="coerce")
    schedule["DriverNumber"] = pd.to_numeric(schedule["DriverNumber"], errors="coerce")
    schedule["pit_lap"] = pd.to_numeric(schedule["pit_lap"], errors="coerce")
    schedule = schedule.dropna(subset=["session_key", "DriverNumber", "pit_lap"])
    schedule = schedule.sort_values(["session_key", "DriverNumber", "pit_lap", "pit_source"])
    return schedule.drop_duplicates(["session_key", "DriverNumber", "pit_lap"], keep="first")


def _add_pit_targets(data: pd.DataFrame, pit_schedule: pd.DataFrame) -> pd.DataFrame:
    out = data.copy()
    out["next_pit_lap"] = np.nan
    out["laps_to_next_pit"] = np.nan
    out["pit_event"] = 0
    out["pit_stop_after_lap"] = 0

    if pit_schedule.empty:
        out["target_pit_next_3_laps"] = 0
        return out

    exact_pits = pit_schedule.assign(pit_event=1).rename(columns={"pit_lap": "LapNumber"})
    out = out.merge(
        exact_pits[["session_key", "DriverNumber", "LapNumber", "pit_event"]],
        on=["session_key", "DriverNumber", "LapNumber"],
        how="left",
        suffixes=("", "_raw"),
    )
    out["pit_event"] = out["pit_event_raw"].fillna(out["pit_event"]).fillna(0).astype(int)
    out = out.drop(columns=["pit_event_raw"], errors="ignore")

    for (session_key, driver_number), index in out.groupby(
        ["session_key", "DriverNumber"], dropna=False
    ).groups.items():
        driver_pits = pit_schedule[
            (pit_schedule["session_key"] == session_key)
            & (pit_schedule["DriverNumber"] == driver_number)
        ]["pit_lap"].dropna()
        if driver_pits.empty:
            continue

        pit_laps = np.sort(driver_pits.unique())
        lap_numbers = out.loc[index, "LapNumber"].to_numpy(dtype=float)
        next_idx = np.searchsorted(pit_laps, lap_numbers, side="right")
        has_next = next_idx < len(pit_laps)
        next_laps = np.full(len(lap_numbers), np.nan)
        next_laps[has_next] = pit_laps[next_idx[has_next]]
        out.loc[index, "next_pit_lap"] = next_laps

    out["laps_to_next_pit"] = out["next_pit_lap"] - out["LapNumber"]
    out["pit_stop_after_lap"] = out["laps_to_next_pit"].eq(1).fillna(False).astype(int)
    out["target_pit_next_3_laps"] = (
        out["laps_to_next_pit"].between(1, 3, inclusive="both").fillna(False).astype(int)
    )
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

    data["Compound"] = data["Compound"].fillna(data.get("compound"))
    data["Stint"] = data["Stint"].fillna(data.get("stint_number"))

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

    data = _add_pit_targets(data, _pit_stop_schedule(sources))

    # Week 7 tire target: next-lap pace change within the same stint.
    group_cols = ["year", "round", "Driver", "Stint"]
    data["next_lap_time_sec"] = data.groupby(group_cols)["LapTimeSec"].shift(-1)
    data["target_tire_deg_next_lap_delta"] = data["next_lap_time_sec"] - data["LapTimeSec"]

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
