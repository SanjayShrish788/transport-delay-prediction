"""Run the full pipeline: clean data -> EDA figures -> train & evaluate models."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

import data_prep
import eda
import train


def main() -> None:
    print("=== 1/3 Cleaning data ===")
    data_prep.main()

    print("\n=== 2/3 Running EDA ===")
    eda.main()

    print("\n=== 3/3 Training models ===")
    train.main()


if __name__ == "__main__":
    main()
