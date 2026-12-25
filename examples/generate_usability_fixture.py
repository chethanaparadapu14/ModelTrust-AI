"""Generate a synthetic CSV for usability testing."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "output",
        type=Path,
    )

    args = parser.parse_args()

    rng = np.random.default_rng(42)

    groups = np.repeat(
        np.arange(60),
        6,
    )

    labels = np.tile(
        [0, 1, 0, 1, 0, 1],
        60,
    )

    features = rng.normal(
        size=(360, 6)
    )

    features[:, 0] += labels * 1.5
    features[:, 1] += labels * 0.8

    frame = pd.DataFrame(
        features,
        columns=[
            f"feature_{i}"
            for i in range(6)
        ],
    )

    frame["target"] = labels
    frame["group_id"] = groups

    frame.to_csv(
        args.output,
        index=False,
        mode="x",
    )

    print("Synthetic dataset:", args.output)
    print("Samples:", len(frame))
    print("Groups:", frame["group_id"].nunique())
    print("Classes:", frame["target"].nunique())


if __name__ == "__main__":
    main()
