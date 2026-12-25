"""Descriptive model ranking and ranking stability analysis."""

from dataclasses import asdict, dataclass
from itertools import combinations, product
from math import isfinite
from numbers import Integral, Real
from statistics import fmean

from .experiments import ExperimentResult
from .matched_experiments import MatchedExperimentResult


TIE_TOLERANCE = 1e-12

METRICS = (
    "accuracy",
    "balanced_accuracy",
)

REGULAR_PROTOCOLS = (
    "stratified_random_row",
    "group_separated",
)

MATCHED_PROTOCOLS = (
    "clean",
    "overlap",
)


class RankingError(ValueError):
    """Invalid ranking input."""


@dataclass(frozen=True)
class ModelRank:
    model_name: str
    score: float
    rank: int


@dataclass(frozen=True)
class PairwiseDifference:
    model_a: str
    model_b: str
    difference_pp: float
    direction: str


@dataclass(frozen=True)
class ProtocolRanking:
    protocol: str
    rankings: tuple[ModelRank, ...]
    top_models: tuple[str, ...]
    pairwise: tuple[PairwiseDifference, ...]


@dataclass(frozen=True)
class PairwiseChange:
    model_a: str
    model_b: str
    first_difference_pp: float
    second_difference_pp: float
    first_direction: str
    second_direction: str
    classification: str


@dataclass(frozen=True)
class SeedRanking:
    random_state: int
    metric_name: str
    first: ProtocolRanking
    second: ProtocolRanking
    top_set_change: str
    pairwise_changes: tuple[PairwiseChange, ...]


@dataclass(frozen=True)
class ModelFrequency:
    model_name: str
    top_rank_count: int
    top_rank_fraction: float


@dataclass(frozen=True)
class ProtocolSummary:
    protocol: str
    mean_ranking: ProtocolRanking
    top_frequencies: tuple[ModelFrequency, ...]


@dataclass(frozen=True)
class PairwiseSummary:
    model_a: str
    model_b: str
    n_seeds: int
    reversal_count: int
    reversal_fraction: float
    tie_transition_count: int
    unchanged_count: int


@dataclass(frozen=True)
class MetricSummary:
    metric_name: str
    n_seeds: int
    first: ProtocolSummary
    second: ProtocolSummary
    unchanged_top_sets: int
    partial_top_set_changes: int
    disjoint_top_sets: int
    pairwise: tuple[PairwiseSummary, ...]


@dataclass(frozen=True)
class RankingResult:
    family: str
    models: tuple[str, ...]
    seeds: tuple[int, ...]
    protocols: tuple[str, ...]
    tie_tolerance: float
    seed_rankings: tuple[SeedRanking, ...]
    summaries: tuple[MetricSummary, ...]
    additional_model_fits: int = 0
    additional_predictions: int = 0

    def to_dict(self):
        return asdict(self)


def _require(condition, message):
    if not condition:
        raise RankingError(message)


def _score(value, context):
    _require(
        isinstance(value, Real)
        and not isinstance(value, bool),
        f"{context}: invalid score type",
    )

    value = float(value)

    _require(
        isfinite(value) and 0 <= value <= 1,
        f"{context}: score must be finite and in [0, 1]",
    )

    return value


def _configuration(config):
    try:
        models = tuple(config.models)
        seeds = tuple(config.seeds)
    except TypeError as exc:
        raise RankingError(
            "Invalid configuration sequences"
        ) from exc

    _require(
        len(models) >= 2,
        "At least two models required",
    )

    _require(
        all(
            isinstance(m, str) and m.strip()
            for m in models
        ),
        "Invalid model names",
    )

    _require(
        len(set(models)) == len(models),
        "Duplicate models",
    )

    _require(bool(seeds), "At least one seed required")

    _require(
        all(
            isinstance(s, Integral)
            and not isinstance(s, bool)
            and 0 <= s <= 2**32 - 1
            for s in seeds
        ),
        "Invalid seeds",
    )

    seeds = tuple(int(s) for s in seeds)

    _require(
        len(set(seeds)) == len(seeds),
        "Duplicate seeds",
    )

    return models, seeds


def _indices(values, context, n_samples):
    try:
        values = tuple(values)
    except TypeError as exc:
        raise RankingError(
            f"{context}: invalid indices"
        ) from exc

    _require(
        all(
            isinstance(i, Integral)
            and not isinstance(i, bool)
            and 0 <= i < n_samples
            for i in values
        ),
        f"{context}: invalid row indices",
    )

    _require(
        len(set(values)) == len(values),
        f"{context}: duplicate indices",
    )

    return values


def _direction(difference):
    if difference > TIE_TOLERANCE:
        return "a_ahead"

    if difference < -TIE_TOLERANCE:
        return "b_ahead"

    return "tie"


def _rank_protocol(protocol, models, scores):
    """Create deterministic anchored competition ranks."""

    ordered = sorted(
        models,
        key=lambda model: -scores[model],
    )

    ranks = []
    anchor = None
    rank = 0

    for position, model in enumerate(ordered, start=1):

        value = scores[model]

        if (
            anchor is None
            or anchor - value > TIE_TOLERANCE
        ):
            anchor = value
            rank = position

        ranks.append(
            ModelRank(model, value, rank)
        )

    top = tuple(
        r.model_name
        for r in ranks
        if r.rank == 1
    )

    pairwise = []

    for a, b in combinations(models, 2):
        diff = scores[a] - scores[b]

        pairwise.append(
            PairwiseDifference(
                model_a=a,
                model_b=b,
                difference_pp=diff * 100,
                direction=_direction(diff),
            )
        )

    return ProtocolRanking(
        protocol=protocol,
        rankings=tuple(ranks),
        top_models=top,
        pairwise=tuple(pairwise),
    )


def _compare_rankings(first, second):
    first_top = set(first.top_models)
    second_top = set(second.top_models)

    if first_top == second_top:
        top_change = "unchanged"
    elif first_top.isdisjoint(second_top):
        top_change = "disjoint"
    else:
        top_change = "partial_change"

    changes = []

    for a, b in zip(first.pairwise, second.pairwise):

        _require(
            (a.model_a, a.model_b)
            == (b.model_a, b.model_b),
            "Pairwise model identity mismatch",
        )

        if a.direction == b.direction:
            classification = "unchanged"

        elif "tie" in (a.direction, b.direction):
            classification = "tie_transition"

        else:
            classification = "strict_reversal"

        changes.append(
            PairwiseChange(
                model_a=a.model_a,
                model_b=a.model_b,
                first_difference_pp=a.difference_pp,
                second_difference_pp=b.difference_pp,
                first_direction=a.direction,
                second_direction=b.direction,
                classification=classification,
            )
        )

    return top_change, tuple(changes)


def _regular_scores(result, models, seeds):
    protocols = REGULAR_PROTOCOLS

    configured = tuple(result.config.strategies)

    _require(
        len(configured) == 2
        and set(configured) == set(protocols),
        "Invalid regular protocol configuration",
    )

    expected = set(product(seeds, protocols, models))

    runs = {}

    for run in result.runs:

        key = (
            run.random_state,
            run.strategy,
            run.model_name,
        )

        _require(key in expected, f"Unexpected run: {key}")
        _require(key not in runs, f"Duplicate run: {key}")

        runs[key] = run

    _require(
        set(runs) == expected,
        "Missing regular experiment runs",
    )

    scores = {}

    for seed, protocol in product(seeds, protocols):

        reference = None

        for model in models:

            run = runs[seed, protocol, model]

            context = f"{seed}/{protocol}/{model}"

            train = _indices(
                run.train_indices,
                context,
                result.n_samples,
            )

            test = _indices(
                run.test_indices,
                context,
                result.n_samples,
            )

            _require(
                bool(train) and bool(test),
                f"{context}: empty partition",
            )

            _require(
                not set(train) & set(test),
                f"{context}: row overlap",
            )

            _require(
                len(train) + len(test) == result.n_samples,
                f"{context}: incomplete partition",
            )

            _require(
                len(train) == run.train_samples
                and len(test) == run.test_samples,
                f"{context}: partition size mismatch",
            )

            if protocol == "group_separated":
                _require(
                    run.overlapping_groups == 0,
                    f"{context}: unexpected group overlap",
                )

            if reference is None:
                reference = (train, test)

            _require(
                reference == (train, test),
                f"{context}: model partition mismatch",
            )

            evaluation = run.evaluation

            _require(
                evaluation.model_name == model
                and evaluation.strategy == protocol
                and evaluation.random_state == seed,
                f"{context}: evaluation identity mismatch",
            )

            for metric in METRICS:
                scores[seed, protocol, model, metric] = _score(
                    getattr(evaluation, metric),
                    f"{context}/{metric}",
                )

    return protocols, scores


def _matched_scores(result, models, seeds):
    protocols = MATCHED_PROTOCOLS

    partitions = {}

    for partition in result.partitions:

        seed = partition.random_state

        _require(
            seed in seeds,
            f"Unexpected matched partition: {seed}",
        )

        _require(
            seed not in partitions,
            f"Duplicate matched partition: {seed}",
        )

        partitions[seed] = partition

    _require(
        set(partitions) == set(seeds),
        "Missing matched partitions",
    )

    expected = set(product(seeds, models))
    pairs = {}

    for pair in result.comparisons:

        key = (pair.random_state, pair.model_name)

        _require(
            key in expected,
            f"Unexpected matched comparison: {key}",
        )

        _require(
            key not in pairs,
            f"Duplicate matched comparison: {key}",
        )

        pairs[key] = pair

    _require(
        set(pairs) == expected,
        "Missing matched comparisons",
    )

    scores = {}

    for seed in seeds:

        partition = partitions[seed]
        n_samples = partition.n_samples

        fixed = _indices(
            partition.fixed_test_indices,
            f"{seed}/fixed_test",
            n_samples,
        )

        _require(bool(fixed), "Empty fixed test partition")

        _require(
            partition.clean_overlap_groups == 0,
            "Clean partition contains group overlap",
        )

        _require(
            len(partition.clean_train_indices)
            == len(partition.overlap_train_indices),
            "Matched training sizes differ",
        )

        fixed_set = set(fixed)
        test_reference = None

        for protocol in protocols:

            source_train = _indices(
                getattr(
                    partition,
                    f"{protocol}_train_indices",
                ),
                f"{seed}/{protocol}/train",
                n_samples,
            )

            _require(
                bool(source_train),
                "Empty matched training partition",
            )

            _require(
                not set(source_train) & fixed_set,
                "Matched train/test row overlap",
            )

            source_reference = None

            for model in models:

                pair = pairs[seed, model]
                run = getattr(pair, protocol)

                context = f"{seed}/{protocol}/{model}"

                _require(
                    run.condition == protocol,
                    f"{context}: condition mismatch",
                )

                test = _indices(
                    run.source_test_indices,
                    context,
                    n_samples,
                )

                source = _indices(
                    run.source_indices,
                    context,
                    n_samples,
                )

                local = _indices(
                    run.local_test_indices,
                    context,
                    len(source),
                )

                _require(
                    set(test) == fixed_set,
                    f"{context}: fixed test mismatch",
                )

                _require(
                    set(source) == set(source_train) | fixed_set,
                    f"{context}: incorrect source mapping",
                )

                _require(
                    tuple(source[i] for i in local) == test,
                    f"{context}: local row mapping mismatch",
                )

                y_true = tuple(run.y_true)
                y_pred = tuple(run.y_pred)
                groups = tuple(run.test_groups)

                _require(
                    len(y_true)
                    == len(y_pred)
                    == len(groups)
                    == len(test),
                    f"{context}: prediction length mismatch",
                )

                alignment = (source, local, test)

                if source_reference is None:
                    source_reference = alignment

                _require(
                    source_reference == alignment,
                    f"{context}: model partition mismatch",
                )

                test_identity = (test, y_true, groups)

                if test_reference is None:
                    test_reference = test_identity

                _require(
                    test_reference == test_identity,
                    f"{context}: fixed test identity mismatch",
                )

                for metric in METRICS:

                    _require(
                        metric in run.evaluation,
                        f"{context}: missing {metric}",
                    )

                    scores[seed, protocol, model, metric] = _score(
                        run.evaluation[metric],
                        f"{context}/{metric}",
                    )

    return protocols, scores


def _protocol_summary(protocol, models, rankings):
    n = len(rankings)

    means = {
        model: fmean(
            next(
                r.score
                for r in ranking.rankings
                if r.model_name == model
            )
            for ranking in rankings
        )
        for model in models
    }

    frequencies = []

    for model in models:

        count = sum(
            model in ranking.top_models
            for ranking in rankings
        )

        frequencies.append(
            ModelFrequency(
                model_name=model,
                top_rank_count=count,
                top_rank_fraction=count / n,
            )
        )

    return ProtocolSummary(
        protocol=protocol,
        mean_ranking=_rank_protocol(
            protocol,
            models,
            means,
        ),
        top_frequencies=tuple(frequencies),
    )


def _metric_summary(metric, models, rows):
    n = len(rows)

    first = _protocol_summary(
        rows[0].first.protocol,
        models,
        [r.first for r in rows],
    )

    second = _protocol_summary(
        rows[0].second.protocol,
        models,
        [r.second for r in rows],
    )

    summaries = []

    for index, (a, b) in enumerate(combinations(models, 2)):

        changes = [
            r.pairwise_changes[index]
            for r in rows
        ]

        reversals = sum(
            c.classification == "strict_reversal"
            for c in changes
        )

        transitions = sum(
            c.classification == "tie_transition"
            for c in changes
        )

        summaries.append(
            PairwiseSummary(
                model_a=a,
                model_b=b,
                n_seeds=n,
                reversal_count=reversals,
                reversal_fraction=reversals / n,
                tie_transition_count=transitions,
                unchanged_count=n - reversals - transitions,
            )
        )

    return MetricSummary(
        metric_name=metric,
        n_seeds=n,
        first=first,
        second=second,
        unchanged_top_sets=sum(
            r.top_set_change == "unchanged"
            for r in rows
        ),
        partial_top_set_changes=sum(
            r.top_set_change == "partial_change"
            for r in rows
        ),
        disjoint_top_sets=sum(
            r.top_set_change == "disjoint"
            for r in rows
        ),
        pairwise=tuple(summaries),
    )


def analyze_ranking(result):
    """Analyze observed rankings without additional model fits."""

    _require(
        isinstance(
            result,
            (ExperimentResult, MatchedExperimentResult),
        ),
        "Expected ExperimentResult or MatchedExperimentResult",
    )

    models, seeds = _configuration(result.config)

    if isinstance(result, ExperimentResult):

        family = "regular"
        protocols, scores = _regular_scores(
            result,
            models,
            seeds,
        )

    else:

        family = "matched"
        protocols, scores = _matched_scores(
            result,
            models,
            seeds,
        )

    rows = []
    summaries = []

    for metric in METRICS:

        metric_rows = []

        for seed in seeds:

            rankings = []

            for protocol in protocols:

                values = {
                    model: scores[seed, protocol, model, metric]
                    for model in models
                }

                rankings.append(
                    _rank_protocol(
                        protocol,
                        models,
                        values,
                    )
                )

            first, second = rankings

            top_change, pair_changes = _compare_rankings(
                first,
                second,
            )

            row = SeedRanking(
                random_state=seed,
                metric_name=metric,
                first=first,
                second=second,
                top_set_change=top_change,
                pairwise_changes=pair_changes,
            )

            metric_rows.append(row)
            rows.append(row)

        summaries.append(
            _metric_summary(
                metric,
                models,
                metric_rows,
            )
        )

    return RankingResult(
        family=family,
        models=models,
        seeds=seeds,
        protocols=protocols,
        tie_tolerance=TIE_TOLERANCE,
        seed_rankings=tuple(rows),
        summaries=tuple(summaries),
    )
