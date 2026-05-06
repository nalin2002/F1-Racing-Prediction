from __future__ import annotations

from typing import Dict, Iterable, List

import fastf1
import pandas as pd
import requests
import time
from tqdm import tqdm

from config import ERGAST_BASE_URL, OPENF1_BASE_URL, RAW_DIR, SEASONS, SESSION_TYPE


OPENF1_ENDPOINTS = {
    "stints": "stints",
    "pit": "pit",
    "position": "position",
    "intervals": "intervals",
    "race_control": "race_control_messages",
    "weather": "weather",
}


def _ensure_dirs() -> None:
    RAW_DIR.mkdir(parents=True, exist_ok=True)


def _safe_get_json(url: str, params: Dict | None = None) -> List[Dict]:
    max_retries = 5
    backoff_seconds = 2

    for attempt in range(max_retries):
        try:
            response = requests.get(url, params=params, timeout=30)

            if response.status_code == 404:
                # Some OpenF1 session/endpoint combinations are legitimately absent.
                return []

            if response.status_code in {429, 500, 502, 503, 504}:
                if attempt < max_retries - 1:
                    sleep_for = backoff_seconds * (2**attempt)
                    time.sleep(sleep_for)
                    continue
                response.raise_for_status()

            response.raise_for_status()
            data = response.json()
            if isinstance(data, dict):
                return [data]
            return data
        except requests.RequestException:
            if attempt < max_retries - 1:
                sleep_for = backoff_seconds * (2**attempt)
                time.sleep(sleep_for)
                continue
            raise

    return []


def _fetch_openf1_endpoint(endpoint: str, session_key: int) -> pd.DataFrame:
    url = f"{OPENF1_BASE_URL}/{endpoint}"
    rows = _safe_get_json(url, params={"session_key": session_key})
    return pd.DataFrame(rows)


def _fetch_ergast_results(year: int, round_num: int) -> pd.DataFrame:
    url = f"{ERGAST_BASE_URL}/{year}/{round_num}/results.json"
    payload = _safe_get_json(url)
    mr_data = payload[0].get("MRData", {})
    race_table = mr_data.get("RaceTable", {})
    races = race_table.get("Races", [])
    if not races:
        return pd.DataFrame()
    results = races[0].get("Results", [])
    if not results:
        return pd.DataFrame()
    out = pd.json_normalize(results)
    out["year"] = year
    out["round"] = round_num
    return out


def _fastf1_laps_for_event(year: int, round_num: int) -> pd.DataFrame:
    session = fastf1.get_session(year, round_num, SESSION_TYPE)
    session.load(laps=True, telemetry=False, weather=False, messages=False)
    laps = session.laps.copy()
    laps["year"] = year
    laps["round"] = round_num
    laps["event_name"] = session.event["EventName"]
    laps["session_key"] = session.session_info.get("Key")
    laps["meeting_key"] = session.session_info.get("Meeting")
    return laps


def extract_fastf1_laps(seasons: Iterable[int] = SEASONS) -> pd.DataFrame:
    all_laps: List[pd.DataFrame] = []

    for year in seasons:
        schedule = fastf1.get_event_schedule(year, include_testing=False)
        race_rows = schedule[schedule["EventFormat"].notna()]
        rounds = race_rows["RoundNumber"].dropna().astype(int).tolist()
        for round_num in tqdm(rounds, desc=f"FastF1 extraction {year}"):
            try:
                laps = _fastf1_laps_for_event(year, round_num)
                all_laps.append(laps)
            except Exception as exc:
                print(f"[WARN] Failed FastF1 load {year} round {round_num}: {exc}")

    if not all_laps:
        return pd.DataFrame()

    combined = pd.concat(all_laps, ignore_index=True)
    combined.to_csv(RAW_DIR / "fastf1_laps.csv", index=False)
    return combined


def extract_openf1_enrichment(fastf1_laps: pd.DataFrame) -> Dict[str, pd.DataFrame]:
    if fastf1_laps.empty or "session_key" not in fastf1_laps.columns:
        return {name: pd.DataFrame() for name in OPENF1_ENDPOINTS}

    session_keys = (
        fastf1_laps["session_key"].dropna().astype("Int64").drop_duplicates().tolist()
    )
    extracted = {name: [] for name in OPENF1_ENDPOINTS}

    for session_key in tqdm(session_keys, desc="OpenF1 extraction"):
        for name, endpoint in OPENF1_ENDPOINTS.items():
            try:
                df = _fetch_openf1_endpoint(endpoint, int(session_key))
                if not df.empty:
                    df["session_key"] = session_key
                    extracted[name].append(df)
            except Exception as exc:
                print(f"[WARN] OpenF1 {name} failed for {session_key}: {exc}")

    merged: Dict[str, pd.DataFrame] = {}
    for name, chunks in extracted.items():
        merged[name] = pd.concat(chunks, ignore_index=True) if chunks else pd.DataFrame()
        merged[name].to_csv(RAW_DIR / f"openf1_{name}.csv", index=False)
    return merged


def extract_ergast_backfill(fastf1_laps: pd.DataFrame) -> pd.DataFrame:
    if fastf1_laps.empty:
        return pd.DataFrame()
    race_keys = (
        fastf1_laps[["year", "round"]]
        .dropna()
        .drop_duplicates()
        .astype({"year": int, "round": int})
        .to_dict("records")
    )

    rows: List[pd.DataFrame] = []
    for item in tqdm(race_keys, desc="Ergast extraction"):
        try:
            rows.append(_fetch_ergast_results(item["year"], item["round"]))
        except Exception as exc:
            print(
                f"[WARN] Ergast failed for year {item['year']} round {item['round']}: {exc}"
            )

    out = pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()
    out.to_csv(RAW_DIR / "ergast_results.csv", index=False)
    return out


def run_extraction() -> None:
    _ensure_dirs()
    cache_dir = RAW_DIR / "fastf1_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    fastf1.Cache.enable_cache(str(cache_dir))

    laps = extract_fastf1_laps()
    extract_openf1_enrichment(laps)
    extract_ergast_backfill(laps)


if __name__ == "__main__":
    run_extraction()

