from pathlib import Path


ROOT_DIR = Path(__file__).resolve().parent
DATA_DIR = ROOT_DIR / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"

SEASONS = [2023, 2024, 2025]
TRAIN_YEARS = [2023, 2024]
TEST_YEARS = [2025]
SESSION_TYPE = "R"

OPENF1_BASE_URL = "https://api.openf1.org/v1"
ERGAST_BASE_URL = "https://ergast.com/api/f1"

