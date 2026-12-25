"""Dataset profiling for deployment-aware ML evaluation."""

from dataclasses import dataclass, asdict

from modeltrust.validation import ValidatedDataset


@dataclass(frozen=True)
class DatasetProfile:
    """Descriptive characteristics of a validated dataset."""

    n_samples: int
    n_features: int
    n_classes: int
    n_groups: int
    feature_to_sample_ratio: float
    constant_features: tuple[str, ...]
    min_group_size: int
    max_group_size: int
    mean_group_size: float
    median_group_size: float
    singleton_groups: int

    def to_dict(self) -> dict:
        """Return profile as a dictionary."""
        return asdict(self)


def profile_dataset(
    dataset: ValidatedDataset,
) -> DatasetProfile:
    """Profile validated data without modifying it."""

    if not isinstance(dataset, ValidatedDataset):
        raise TypeError(
            "Expected a ValidatedDataset. "
            "Call validate_dataset first."
        )

    group_sizes = dataset.groups.value_counts(sort=False)

    group_sizes = group_sizes[group_sizes > 0]

    constant_features = tuple(
        column
        for column in dataset.X.columns
        if dataset.X[column].nunique() == 1
    )

    return DatasetProfile(
        n_samples=dataset.n_samples,
        n_features=dataset.n_features,
        n_classes=dataset.n_classes,
        n_groups=dataset.n_groups,
        feature_to_sample_ratio=(
            dataset.n_features / dataset.n_samples
        ),
        constant_features=constant_features,
        min_group_size=int(group_sizes.min()),
        max_group_size=int(group_sizes.max()),
        mean_group_size=float(group_sizes.mean()),
        median_group_size=float(group_sizes.median()),
        singleton_groups=int((group_sizes == 1).sum()),
    )
