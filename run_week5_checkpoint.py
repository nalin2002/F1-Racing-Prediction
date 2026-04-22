from extract_data import run_extraction
from prepare_data import run_preparation
from split_data import run_split


def main() -> None:
    run_extraction()
    run_preparation()
    run_split()


if __name__ == "__main__":
    main()

