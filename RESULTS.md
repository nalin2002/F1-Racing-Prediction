# Week 7 Model Results

This file summarizes the current results from the starter Week 7 models. The full detailed metrics are saved in `data/processed/models/`.

## Dataset Split

- Training data: 2023-2024 races
- Test data: 2025 races available in the local processed dataset
- Tire degradation training rows: 42,496
- Tire degradation test rows: 8,020
- Pit timing training rows: 44,840
- Pit timing test rows: 8,460
- Pit timing positive rate in train data: 9.84%
- Pit timing positive rate in test data: 9.59%

## Tire Degradation Model

The tire degradation model predicts how much the next lap time changes compared to the current lap, within the same stint.

- Model used: basic `RandomForestRegressor`
- Baseline used: median `DummyRegressor`
- Target: `target_tire_deg_next_lap_delta`
- Target meaning: `next_lap_time_sec - current_lap_time_sec`

### Overall Results

| Model | MAE | RMSE | R2 |
| --- | ---: | ---: | ---: |
| Baseline median | 0.451 | 0.831 | -0.000 |
| Random Forest | 0.435 | 0.802 | 0.069 |

The Random Forest performs slightly better than the baseline. The R2 is still low, which means this is a reasonable starter model but not a final high-performance model yet.

### Race-Level Notes

The model was evaluated by race, driver, and circuit round. The hardest races by RMSE were:

| Race | Rows | MAE | RMSE | R2 |
| --- | ---: | ---: | ---: | ---: |
| Australian Grand Prix | 581 | 0.839 | 1.592 | -0.127 |
| Monaco Grand Prix | 1,218 | 0.745 | 1.051 | 0.085 |
| Miami Grand Prix | 828 | 0.351 | 1.027 | 0.062 |

## Pit Timing Model

The pit timing model predicts whether a driver will pit within the next three laps.

- Model used: basic `RandomForestClassifier`
- Baseline used: most-frequent `DummyClassifier`
- Target: `target_pit_next_3_laps`
- Target meaning: `1` if the driver pits within the next 3 laps, otherwise `0`

### Overall Results

| Model | Accuracy | Precision | Recall | F1 | ROC AUC |
| --- | ---: | ---: | ---: | ---: | ---: |
| Baseline most frequent | 0.904 | 0.000 | 0.000 | 0.000 | 0.500 |
| Random Forest | 0.789 | 0.251 | 0.603 | 0.354 | 0.760 |

The baseline has higher accuracy because most laps are not pit-window laps. However, it never predicts a pit window, so its precision, recall, and F1 are all zero. The Random Forest is more useful because it identifies many actual pit-window laps, shown by the recall of 0.603 and ROC AUC of 0.760.

### Race-Level Notes

The model was evaluated by race, driver, and circuit round. Some race-level F1 scores were:

| Race | Rows | Accuracy | Precision | Recall | F1 | ROC AUC |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Monaco Grand Prix | 1,271 | 0.908 | 0.200 | 0.028 | 0.049 | 0.706 |
| Miami Grand Prix | 861 | 0.705 | 0.093 | 0.426 | 0.153 | 0.678 |
| Japanese Grand Prix | 997 | 0.697 | 0.167 | 0.952 | 0.284 | 0.889 |

