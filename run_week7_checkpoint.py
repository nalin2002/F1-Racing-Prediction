from train_tire_degradation_model import run_tire_degradation_training
from train_pit_timing_model import run_pit_timing_training


def main() -> None:
    run_tire_degradation_training()
    run_pit_timing_training()


if __name__ == "__main__":
    main()

