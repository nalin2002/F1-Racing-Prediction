# Project File Guide

This file explains what each main file in the project is doing.

## Main Project Files

| File | What it does |
| --- | --- |
| `F1 Strategy Optimization.pdf` | The original project/problem statement. It describes the goal of building tire degradation and pit strategy models. |
| `README.md` | Main project overview with setup instructions, pipeline steps, and Week 7 model information. |
| `reflection_week7.md` | My short reflection for the Week 7 checkpoint. |
| `RESULTS.md` | Summary of the current model results and interpretation. |
| `PROJECT_FILES.md` | This file. It explains the role of each project file. |
| `requirements.txt` | Python packages needed to run the project. |

## Data Pipeline Scripts

| File | What it does |
| --- | --- |
| `config.py` | Stores common project settings such as data folder paths, train/test years, seasons, and API base URLs. |
| `extract_data.py` | Downloads raw race/lap data from FastF1 and enrichment data from OpenF1/Ergast. It writes the raw CSV files into `data/raw/`. |
| `check_sources.py` | Checks whether the expected raw data files exist and whether they contain the required columns. |
| `prepare_data.py` | Cleans and merges the raw sources into one lap-level strategy dataset. It also creates useful model features and target columns. |
| `split_data.py` | Splits the processed dataset into train data from 2023-2024 and test data from 2025. |
| `run_week5_checkpoint.py` | Runs the Week 5 pipeline end to end: extraction, source checking, preparation, and train/test split. |

## Week 7 Model Scripts

| File | What it does |
| --- | --- |
| `train_tire_degradation_model.py` | Trains the starter tire degradation regression model. It predicts next-lap pace change using a basic Random Forest regressor and compares it with a median baseline. |
| `train_pit_timing_model.py` | Trains the starter pit timing classification model. It predicts whether a driver will pit within the next 3 laps using a basic Random Forest classifier and compares it with a most-frequent baseline. |
| `run_week7_checkpoint.py` | Runs both Week 7 model training scripts together. |

## Raw Data Files

| File | What it contains |
| --- | --- |
| `data/raw/fastf1_laps.csv` | Raw FastF1 lap-level race data, including lap times, sector times, tire compound, stint, position, and track status. |
| `data/raw/openf1_stints.csv` | OpenF1 stint information, including tire compound and lap ranges for each stint. |
| `data/raw/openf1_pit.csv` | OpenF1 pit stop data. This is used to create the pit timing labels. |
| `data/raw/openf1_position.csv` | OpenF1 position data. |
| `data/raw/openf1_intervals.csv` | OpenF1 interval/gap data. This can be useful later for traffic and gap-based strategy features. |
| `data/raw/openf1_race_control.csv` | OpenF1 race control messages, such as safety car or flag information when available. |
| `data/raw/openf1_weather.csv` | OpenF1 weather data. This can be useful later for rain/temperature strategy features. |
| `data/raw/ergast_results.csv` | Ergast result metadata/backfill file. |

## Processed Data Files

| File | What it contains |
| --- | --- |
| `data/processed/lap_level_strategy_dataset.csv` | The main cleaned and merged lap-level dataset used for modeling. |
| `data/processed/train_2023_2024.csv` | Training split created from 2023 and 2024 data. |
| `data/processed/test_2025.csv` | Test split created from 2025 data available locally. |

## Model Output Files

| File | What it contains |
| --- | --- |
| `data/processed/models/tire_degradation_model.joblib` | Saved trained tire degradation model. |
| `data/processed/models/tire_degradation_metrics.json` | Detailed tire degradation results, including overall metrics and grouped race/driver/circuit metrics. |
| `data/processed/models/tire_degradation_feature_spec.json` | Tire degradation model inputs, output target, train/test years, and model type. |
| `data/processed/models/pit_timing_model.joblib` | Saved trained pit timing model. |
| `data/processed/models/pit_timing_metrics.json` | Detailed pit timing results, including overall metrics and grouped race/driver/circuit metrics. |
| `data/processed/models/pit_timing_feature_spec.json` | Pit timing model inputs, output target, train/test years, and model type. |
