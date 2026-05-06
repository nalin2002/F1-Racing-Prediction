# F1 Tire Degradation and Pit Strategy Optimization

This project builds a lap-level Formula 1 race strategy dataset and starter machine learning models for tire degradation and pit timing.

## Checkpoint Status

| Checkpoint | Status | What is completed |
| --- | --- | --- |
| Week 5 | Complete | Raw data extraction, source checks, merged lap-level dataset, and train/test split. |
| Week 7 | Complete starter version | Tire degradation regression model, pit timing classification model, baselines, saved metrics, and grouped evaluation by race/driver/circuit. |
| Final Checkpoint | Next step | Improve model performance and add better race-context features. Planned next steps are listed in the updated PDF. |

Supporting files:

- `RESULTS.md` - current model results and interpretation
- `PROJECT_FILES.md` - explanation of each project file
- `reflection_week7.md` - Week 7 reflection
- `F1 Strategy Optimization.pdf` - updated project PDF with final checkpoint next steps

## Week 5: Data Pipeline

The Week 5 checkpoint includes:

- Extract data from FastF1, OpenF1, and Ergast
- Merge into a clean lap-level strategy dataset
- Split train and test datasets by year:
  - Train: 2023-2024
  - Test: 2025

## File Structure

- `extract_data.py` - pulls raw data from all required sources
- `prepare_data.py` - cleans and merges sources into one driver-lap table
- `split_data.py` - creates train/test files by year
- `check_sources.py` - verifies required raw source files and columns
- `run_week5_checkpoint.py` - runs extraction -> preparation -> split in sequence

## Install

```bash
pip install -r requirements.txt
```

## Run Step-by-Step

```bash
python extract_data.py
python check_sources.py
python prepare_data.py
python split_data.py
```

## Run End-to-End

```bash
python run_week5_checkpoint.py
```

## Output Files

- `data/raw/fastf1_laps.csv`
- `data/raw/openf1_*.csv`
- `data/raw/ergast_results.csv`
- `data/processed/lap_level_strategy_dataset.csv`
- `data/processed/train_2023_2024.csv`
- `data/processed/test_2025.csv`

## Week 7: Tire Degradation + Pit Timing Models

The Week 7 scripts train both models:

- `train_tire_degradation_model.py` - trains a starter Random Forest regressor and baseline
- `train_pit_timing_model.py` - trains a starter Random Forest classifier and baseline
- `run_week7_checkpoint.py` - Week 7 runner (both models)

The starter models are intentionally basic for the first Week 7 pass. The metrics files include
overall results plus evaluation by race, circuit round, and driver.

### Tire Degradation Model

#### Input Features

- `year`, `round`, `LapNumber`, `TyreLife`, `Stint`, `Compound`, `TrackStatus`
- `Position`, `Sector1TimeSec`, `Sector2TimeSec`, `Sector3TimeSec`
- `lap_time_rolling3`, `lap_time_delta`, `Driver`, `Team`, `event_name`

#### Output Feature (Target)

- `target_tire_deg_next_lap_delta`
- Defined as: `next_lap_time_sec - current_lap_time_sec` within the same stint

### Pit Timing Model

#### Input Features

- `year`, `round`, `LapNumber`, `TyreLife`, `Stint`, `Compound`
- `TrackStatus`, `Position`, `lap_time_rolling3`, `lap_time_delta`
- `Driver`, `Team`, `event_name`

#### Output Feature (Target)

- `target_pit_next_3_laps`
- Defined as: `1` if driver pits within next 3 laps, else `0`
- Built from the raw OpenF1/FastF1 pit-stop schedule so labels are still valid even
  when pit laps are removed from the clean lap table.

### Run Week 7

```bash
python run_week7_checkpoint.py
```

### Week 7 Outputs

- `data/processed/models/tire_degradation_model.joblib`
- `data/processed/models/tire_degradation_metrics.json`
- `data/processed/models/tire_degradation_feature_spec.json`
- `data/processed/models/pit_timing_model.joblib`
- `data/processed/models/pit_timing_metrics.json`
- `data/processed/models/pit_timing_feature_spec.json`
