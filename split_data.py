from __future__ import annotations

import pandas as pd

from config import PROCESSED_DIR, TEST_YEARS, TRAIN_YEARS


def split_train_test(dataset: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    data = dataset.copy()
    data["year"] = pd.to_numeric(data["year"], errors="coerce").astype("Int64")
    train_df = data[data["year"].isin(TRAIN_YEARS)].copy()
    test_df = data[data["year"].isin(TEST_YEARS)].copy()
    return train_df, test_df


def run_split() -> None:
    input_path = PROCESSED_DIR / "lap_level_strategy_dataset.csv"
    if not input_path.exists():
        raise FileNotFoundError(
            f"Missing prepared dataset: {input_path}. Run prepare_data.py first."
        )

    data = pd.read_csv(input_path)
    train_df, test_df = split_train_test(data)

    train_path = PROCESSED_DIR / "train_2023_2024.csv"
    test_path = PROCESSED_DIR / "test_2025.csv"
    train_df.to_csv(train_path, index=False)
    test_df.to_csv(test_path, index=False)

    print(f"Train rows (2023-2024): {len(train_df)} -> {train_path}")
    print(f"Test rows (2025): {len(test_df)} -> {test_path}")


if __name__ == "__main__":
    run_split()

