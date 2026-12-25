"""Class and group distribution analysis."""

from dataclasses import dataclass, asdict

import pandas as pd

from modeltrust.validation import ValidatedDataset


@dataclass(frozen=True)
class ClassDistribution:
    label: str
    samples: int
    proportion: float
    groups: int


@dataclass(frozen=True)
class DistributionProfile:
    classes: tuple[ClassDistribution, ...]
    imbalance_ratio: float
    majority_baseline_accuracy: float
    majority_baseline_balanced_accuracy: float
    single_class_groups: int
    mixed_class_groups: int
    classes_in_single_group: tuple[str, ...]
    min_groups_per_class: int
    necessary_group_coverage_met: bool

    def to_dict(self) -> dict:
        return asdict(self)


def analyze_distribution(
    dataset: ValidatedDataset,
) -> DistributionProfile:
    """Describe class balance and independent group coverage."""

    if not isinstance(dataset, ValidatedDataset):
        raise TypeError("Expected a ValidatedDataset.")

    frame = pd.DataFrame({
        "label": dataset.y.reset_index(drop=True),
        "group": dataset.groups.reset_index(drop=True),
    })

    class_summary = frame.groupby(
        "label",
        sort=False,
        observed=True,
    ).agg(
        samples=("label", "size"),
        groups=("group", "nunique"),
    )

    group_summary = frame.groupby(
        "group",
        sort=False,
        observed=True,
    )["label"].nunique()

    classes = tuple(
        ClassDistribution(
            label=str(label),
            samples=int(row["samples"]),
            proportion=(
                int(row["samples"]) / dataset.n_samples
            ),
            groups=int(row["groups"]),
        )
        for label, row in class_summary.iterrows()
    )

    largest_class = int(class_summary["samples"].max())
    smallest_class = int(class_summary["samples"].min())

    minimum_groups = int(class_summary["groups"].min())

    single_group_classes = tuple(
        str(label)
        for label in class_summary.index[
            class_summary["groups"] == 1
        ]
    )

    return DistributionProfile(
        classes=classes,
        imbalance_ratio=largest_class / smallest_class,
        majority_baseline_accuracy=(
            largest_class / dataset.n_samples
        ),
        majority_baseline_balanced_accuracy=(
            1.0 / dataset.n_classes
        ),
        single_class_groups=int(
            (group_summary == 1).sum()
        ),
        mixed_class_groups=int(
            (group_summary > 1).sum()
        ),
        classes_in_single_group=single_group_classes,
        min_groups_per_class=minimum_groups,
        necessary_group_coverage_met=(
            minimum_groups >= 2
        ),
    )
