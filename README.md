# F1 Week 5 Checkpoint Pipeline

This project implements the Week 5 checkpoint from the provided PDF:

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

