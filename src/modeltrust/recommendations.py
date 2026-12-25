"""Evidence-based deployment recommendations."""

from collections import Counter
from dataclasses import asdict, dataclass
from itertools import product
from math import isclose
from statistics import fmean

from .validation import ValidatedDataset
from .profiling import profile_dataset
from .duplicates import analyze_duplicates
from .distribution import analyze_distribution
from .experiments import ExperimentResult
from .matched_experiments import MatchedExperimentResult
from .uncertainty import UncertaintyResult
from .sensitivity import analyze_sensitivity, SensitivityError
from .ranking import analyze_ranking, RankingError


SUPPORTED_OBJECTIVE = "unseen_groups"

METRICS = (
    "accuracy",
    "balanced_accuracy",
)

TOLERANCE = 1e-10


class RecommendationError(ValueError):
    """Invalid or inconsistent recommendation evidence."""


@dataclass(frozen=True)
class EvidenceItem:
    name: str
    value: str | int | float | bool


@dataclass(frozen=True)
class Finding:
    rule_id: str
    category: str
    level: str
    evidence: tuple[EvidenceItem, ...]
    interpretation: str
    recommended_action: str


@dataclass(frozen=True)
class RecommendationResult:
    objective: str
    recommended_protocol: str
    provenance_confirmed: bool
    available_evidence: tuple[str, ...]
    missing_evidence: tuple[str, ...]
    findings: tuple[Finding, ...]
    additional_model_fits: int = 0
    additional_predictions: int = 0
    additional_bootstrap_draws: int = 0

    def to_dict(self):
        return asdict(self)


def _require(condition, message):
    if not condition:
        raise RecommendationError(message)


def _close(first, second):

    try:
        return isclose(
            first,
            second,
            rel_tol=0,
            abs_tol=TOLERANCE,
        )

    except (TypeError, ValueError):
        return False


def _values(series, indices):
    return tuple(
        str(value)
        for value in series.iloc[list(indices)]
    )


def _validate_inputs(
    dataset,
    experiment,
    matched,
    uncertainty,
    provenance_confirmed,
):

    _require(
        isinstance(dataset, ValidatedDataset),
        "Expected ValidatedDataset",
    )

    _require(
        dataset.objective == SUPPORTED_OBJECTIVE,
        f"Unsupported deployment objective: {dataset.objective}",
    )

    _require(
        isinstance(provenance_confirmed, bool),
        "provenance_confirmed must be boolean",
    )

    _require(
        experiment is None
        or isinstance(experiment, ExperimentResult),
        "Invalid regular experiment evidence",
    )

    _require(
        matched is None
        or isinstance(matched, MatchedExperimentResult),
        "Invalid matched experiment evidence",
    )

    _require(
        uncertainty is None
        or isinstance(uncertainty, UncertaintyResult),
        "Invalid uncertainty evidence",
    )

    _require(
        matched is None or experiment is not None,
        "Matched evidence requires regular experiment evidence",
    )

    _require(
        uncertainty is None or matched is not None,
        "Uncertainty requires matched experiment evidence",
    )


def _validate_regular(dataset, profile, experiment):

    _require(
        experiment.objective == dataset.objective,
        "Experiment objective does not match dataset",
    )

    for field in (
        "n_samples",
        "n_features",
        "n_classes",
        "n_groups",
    ):

        _require(
            getattr(profile, field)
            == getattr(experiment, field),
            f"Experiment dataset mismatch: {field}",
        )

    try:
        sensitivity = analyze_sensitivity(experiment)
        ranking = analyze_ranking(experiment)
    except (SensitivityError, RankingError) as exc:
        raise RecommendationError(
            f'Invalid regular evidence: {exc}'
        ) from exc

    for run in experiment.runs:

        context = (
            f"{run.model_name}/"
            f"{run.strategy}/"
            f"{run.random_state}"
        )

        train_groups = set(
            _values(dataset.groups, run.train_indices)
        )

        test_groups = set(
            _values(dataset.groups, run.test_indices)
        )

        overlap = train_groups & test_groups

        _require(
            len(train_groups) == run.train_groups,
            f"{context}: training group count mismatch",
        )

        _require(
            len(test_groups) == run.test_groups,
            f"{context}: test group count mismatch",
        )

        _require(
            len(overlap) == run.overlapping_groups,
            f"{context}: group overlap mismatch",
        )

        _require(
            bool(test_groups),
            f"{context}: empty test groups",
        )

        _require(
            _close(
                len(overlap) / len(test_groups),
                run.test_group_overlap_fraction,
            ),
            f"{context}: overlap fraction mismatch",
        )

        evaluation = run.evaluation

        _require(
            len(evaluation.class_labels)
            == len(evaluation.class_support),
            f"{context}: invalid class support",
        )

        observed_support = Counter(
            _values(dataset.y, run.test_indices)
        )

        reported_support = {
            str(label): count
            for label, count in zip(
                evaluation.class_labels,
                evaluation.class_support,
            )
        }

        _require(
            observed_support == reported_support,
            f"{context}: test class support mismatch",
        )

    return sensitivity, ranking


def _validate_matched(dataset, experiment, matched):

    for field in ("models", "seeds"):

        _require(
            tuple(getattr(experiment.config, field))
            == tuple(getattr(matched.config, field)),
            f"Matched configuration mismatch: {field}",
        )

    _require(
        _close(
            experiment.config.test_size,
            matched.config.test_size,
        ),
        "Matched test size configuration mismatch",
    )

    _require(
        experiment.config.n_candidates
        == matched.config.n_candidates,
        "Matched candidate configuration mismatch",
    )

    try:
        ranking = analyze_ranking(matched)
    except RankingError as exc:
        raise RecommendationError(
            f'Invalid matched evidence: {exc}'
        ) from exc

    for partition in matched.partitions:

        seed = partition.random_state

        _require(
            partition.n_samples == len(dataset.X),
            f"Seed {seed}: matched dataset size mismatch",
        )

        test_groups = set(
            _values(
                dataset.groups,
                partition.fixed_test_indices,
            )
        )

        clean_groups = set(
            _values(
                dataset.groups,
                partition.clean_train_indices,
            )
        )

        overlap_groups = set(
            _values(
                dataset.groups,
                partition.overlap_train_indices,
            )
        )

        _require(
            len(test_groups) == partition.fixed_test_groups,
            f"Seed {seed}: fixed test group mismatch",
        )

        _require(
            len(clean_groups & test_groups)
            == partition.clean_overlap_groups,
            f"Seed {seed}: clean group overlap mismatch",
        )

        _require(
            len(overlap_groups & test_groups)
            == partition.overlap_overlap_groups,
            f"Seed {seed}: overlap group count mismatch",
        )

        clean_labels = Counter(
            _values(
                dataset.y,
                partition.clean_train_indices,
            )
        )

        overlap_labels = Counter(
            _values(
                dataset.y,
                partition.overlap_train_indices,
            )
        )

        _require(
            clean_labels == overlap_labels,
            f"Seed {seed}: matched class composition mismatch",
        )

    for comparison in matched.comparisons:

        for condition in ("clean", "overlap"):

            run = getattr(comparison, condition)

            expected_labels = _values(
                dataset.y,
                run.source_test_indices,
            )

            expected_groups = _values(
                dataset.groups,
                run.source_test_indices,
            )

            _require(
                tuple(map(str, run.y_true))
                == expected_labels,
                "Matched fixed test label mismatch",
            )

            _require(
                tuple(map(str, run.test_groups))
                == expected_groups,
                "Matched fixed test group mismatch",
            )

        for metric in METRICS:

            clean = comparison.clean.evaluation[metric]
            overlap = comparison.overlap.evaluation[metric]

            gap = (overlap - clean) * 100

            _require(
                _close(
                    gap,
                    getattr(comparison, f"{metric}_gap_pp"),
                ),
                "Matched observed gap mismatch",
            )

    _validate_matched_summaries(matched)

    return ranking


def _validate_matched_summaries(matched):

    expected = set(
        product(matched.config.models, METRICS)
    )

    summaries = {}

    for summary in matched.summaries:

        key = (summary.model_name, summary.metric_name)

        _require(
            key in expected and key not in summaries,
            f"Invalid matched summary: {key}",
        )

        summaries[key] = summary

    _require(
        set(summaries) == expected,
        "Incomplete matched summaries",
    )

    for model, metric in expected:

        summary = summaries[model, metric]

        rows = [
            row for row in matched.comparisons
            if row.model_name == model
        ]

        _require(
            len(rows) == summary.n_seeds,
            "Matched summary count mismatch",
        )

        clean_mean = fmean(
            row.clean.evaluation[metric]
            for row in rows
        )

        overlap_mean = fmean(
            row.overlap.evaluation[metric]
            for row in rows
        )

        _require(
            _close(clean_mean, summary.mean_clean),
            "Matched clean mean mismatch",
        )

        _require(
            _close(overlap_mean, summary.mean_overlap),
            "Matched overlap mean mismatch",
        )

        _require(
            _close(
                (overlap_mean - clean_mean) * 100,
                summary.mean_gap_pp,
            ),
            "Matched mean gap mismatch",
        )


def _validate_uncertainty(matched, uncertainty):

    pairs = {
        (row.random_state, row.model_name): row
        for row in matched.comparisons
    }

    expected = {
        (seed, model, metric)
        for seed, model in pairs
        for metric in METRICS
    }

    seen = set()

    _require(
        uncertainty.n_comparisons == len(pairs),
        "Uncertainty comparison count mismatch",
    )

    _require(
        uncertainty.n_metric_estimates == len(expected),
        "Uncertainty estimate count mismatch",
    )

    for estimate in uncertainty.estimates:

        key = (
            estimate.random_state,
            estimate.model_name,
            estimate.metric_name,
        )

        _require(
            key in expected and key not in seen,
            f"Invalid uncertainty identity: {key}",
        )

        seen.add(key)

        pair = pairs[key[0], key[1]]
        metric = key[2]

        clean = pair.clean.evaluation[metric]
        overlap = pair.overlap.evaluation[metric]

        _require(
            _close(clean, estimate.observed_clean),
            f"{key}: uncertainty clean score mismatch",
        )

        _require(
            _close(overlap, estimate.observed_overlap),
            f"{key}: uncertainty overlap score mismatch",
        )

        _require(
            _close(
                (overlap - clean) * 100,
                estimate.observed_gap_pp,
            ),
            f"{key}: uncertainty gap mismatch",
        )

        _require(
            estimate.test_samples
            == len(pair.clean.y_true),
            f"{key}: uncertainty sample count mismatch",
        )

        _require(
            estimate.test_groups
            == len(set(pair.clean.test_groups)),
            f"{key}: uncertainty group count mismatch",
        )

        _require(
            estimate.valid_repetitions
            + estimate.invalid_repetitions
            == estimate.requested_repetitions,
            f"{key}: bootstrap count mismatch",
        )

        status = estimate.interpretation

        _require(
            status in (
                "positive_conditional_gap",
                "negative_conditional_gap",
            )
            or (
                isinstance(status, str)
                and status.startswith("inconclusive")
            ),
            f"{key}: unknown uncertainty interpretation",
        )

    _require(
        seen == expected,
        "Incomplete uncertainty evidence",
    )


def _finding(
    rule_id,
    category,
    level,
    interpretation,
    action,
    /,
    **evidence,
):

    _require(
        level in ("information", "review", "warning"),
        "Invalid finding level",
    )

    return Finding(
        rule_id=rule_id,
        category=category,
        level=level,
        evidence=tuple(
            EvidenceItem(name, value)
            for name, value in evidence.items()
        ),
        interpretation=interpretation,
        recommended_action=action,
    )


def _dataset_findings(profile, duplicates, distribution):

    findings = []

    findings.append(
        _finding(
            "PROTOCOL_001",
            "evaluation_protocol",
            "information",
            "The deployment objective requires generalization "
            "to previously unseen groups.",
            "Prioritize group-separated evaluation. Retain "
            "random-row evaluation as a diagnostic comparison.",
            objective=SUPPORTED_OBJECTIVE,
            recommended_protocol="group_separated",
        )
    )

    findings.append(
        _finding(
            "DATASET_001",
            "dataset",
            "information",
            "Dataset dimensions and group structure describe "
            "the available evaluation population.",
            "Review whether the groups represent the intended "
            "independent deployment units.",
            samples=int(profile.n_samples),
            features=int(profile.n_features),
            classes=int(profile.n_classes),
            groups=int(profile.n_groups),
            singleton_groups=int(profile.singleton_groups),
            feature_to_sample_ratio=float(
                profile.feature_to_sample_ratio
            ),
        )
    )

    if profile.constant_features:

        findings.append(
            _finding(
                "DATASET_002",
                "dataset",
                "review",
                "Constant features were identified.",
                "Investigate their origin and consider removal "
                "through an appropriate training-only pipeline.",
                constant_features=len(profile.constant_features),
                feature_names=" | ".join(
                    map(str, profile.constant_features)
                ),
            )
        )

    if duplicates.repeated_observation_rows:

        findings.append(
            _finding(
                "DUPLICATE_001",
                "duplicates",
                "review",
                "Repeated observations are present.",
                "Investigate whether repetitions represent "
                "legitimate measurements or redundant records. "
                "Do not delete records automatically.",
                repeated_rows=int(
                    duplicates.repeated_observation_rows
                ),
                redundant_rows=int(
                    duplicates.redundant_observation_rows
                ),
            )
        )

    if duplicates.duplicate_feature_rows:

        findings.append(
            _finding(
                "DUPLICATE_002",
                "duplicates",
                "review",
                "Identical feature patterns were observed.",
                "Investigate their measurement and preprocessing "
                "origins before changing the dataset.",
                duplicate_feature_rows=int(
                    duplicates.duplicate_feature_rows
                ),
                redundant_feature_rows=int(
                    duplicates.redundant_feature_rows
                ),
            )
        )

    if duplicates.cross_group_patterns:

        findings.append(
            _finding(
                "DUPLICATE_003",
                "duplicates",
                "review",
                "Identical feature patterns exist across groups.",
                "Investigate shared sources, duplicated records "
                "and legitimate repeated measurement patterns.",
                cross_group_patterns=int(
                    duplicates.cross_group_patterns
                ),
                cross_group_rows=int(
                    duplicates.cross_group_rows
                ),
            )
        )

    if duplicates.conflicting_label_patterns:

        findings.append(
            _finding(
                "DUPLICATE_004",
                "duplicates",
                "warning",
                "Identical features have conflicting labels.",
                "Review data quality, label consistency and "
                "whether the available features distinguish classes.",
                conflicting_patterns=int(
                    duplicates.conflicting_label_patterns
                ),
                conflicting_rows=int(
                    duplicates.conflicting_label_rows
                ),
            )
        )

    findings.append(
        _finding(
            "DISTRIBUTION_001",
            "class_distribution",
            "information",
            "Accuracy should be interpreted alongside class "
            "distribution and baseline performance.",
            "Review balanced accuracy, per-class recall and "
            "majority-class baseline results.",
            imbalance_ratio=float(
                distribution.imbalance_ratio
            ),
            majority_baseline_accuracy=float(
                distribution.majority_baseline_accuracy
            ),
            majority_baseline_balanced_accuracy=float(
                distribution.majority_baseline_balanced_accuracy
            ),
            class_sample_counts=" | ".join(
                f"{c.label}: {c.samples}"
                for c in distribution.classes
            ),
        )
    )

    if not distribution.necessary_group_coverage_met:

        findings.append(
            _finding(
                "COVERAGE_001",
                "group_coverage",
                "warning",
                "Necessary class coverage across independent "
                "groups is not satisfied.",
                "Collect additional independent groups for "
                "underrepresented classes before relying on "
                "group-separated evaluation.",
                min_groups_per_class=int(
                    distribution.min_groups_per_class
                ),
                affected_classes=" | ".join(
                    map(str, distribution.classes_in_single_group)
                ),
            )
        )

    else:

        findings.append(
            _finding(
                "COVERAGE_002",
                "group_coverage",
                "information",
                "Necessary group coverage is present, but "
                "this alone does not guarantee feasible splits.",
                "Verify class coverage and zero group overlap "
                "in every deployed evaluation partition.",
                min_groups_per_class=int(
                    distribution.min_groups_per_class
                ),
            )
        )

    return findings


def _regular_findings(experiment, sensitivity):

    findings = []

    random_runs = [
        run for run in experiment.runs
        if run.strategy == "stratified_random_row"
        and run.model_name == experiment.config.models[0]
    ]

    overlap_counts = [
        run.overlapping_groups
        for run in random_runs
    ]

    overlap_seeds = sum(
        count > 0 for count in overlap_counts
    )

    findings.append(
        _finding(
            "OVERLAP_001",
            "group_overlap",
            "warning" if overlap_seeds else "information",
            (
                "Random-row evaluation shares groups between "
                "training and testing, which is misaligned with "
                "the unseen-group objective."
                if overlap_seeds else
                "No group overlap was observed in the selected "
                "random-row partitions."
            ),
            "Use explicitly group-separated validation and "
            "verify zero overlap rather than relying on chance.",
            evaluated_seeds=len(random_runs),
            seeds_with_overlap=int(overlap_seeds),
            min_overlapping_groups=int(min(overlap_counts)),
            max_overlapping_groups=int(max(overlap_counts)),
        )
    )

    for model in sensitivity.model_results:

        for metric in METRICS:

            result = getattr(model, metric)

            mean_gap_pp = (
                result.mean_random_row
                - result.mean_group_separated
            ) * 100

            findings.append(
                _finding(
                    "SENSITIVITY_001",
                    "split_sensitivity",
                    (
                        "review"
                        if result.positive_gap_count
                        or result.negative_gap_count
                        else "information"
                    ),
                    "Observed performance depends on the "
                    "evaluation protocol. Positive or negative "
                    "gaps are possible. Different test "
                    "populations limit interpretation.",
                    "Review signed gaps and seed variability. "
                    "Use deployment-aligned performance rather "
                    "than choosing a model solely by its gap.",
                    model=model.model_name,
                    metric=metric,
                    mean_random_row=float(
                        result.mean_random_row
                    ),
                    mean_group_separated=float(
                        result.mean_group_separated
                    ),
                    mean_gap_pp=float(mean_gap_pp),
                    evaluated_pairs=int(result.n_pairs),
                    positive_gaps=int(
                        result.positive_gap_count
                    ),
                    negative_gaps=int(
                        result.negative_gap_count
                    ),
                    numerical_zero_gaps=int(
                        result.zero_gap_count
                    ),
                )
            )

    return findings


def _matched_findings(matched):

    findings = []

    for summary in matched.summaries:

        findings.append(
            _finding(
                "MATCHED_001",
                "matched_evaluation",
                (
                    "review"
                    if summary.positive_gap_count
                    or summary.negative_gap_count
                    else "information"
                ),
                "The matched comparison controls test rows, "
                "training size and training class composition. "
                "Residual training composition differences "
                "remain, so the result is not causal evidence.",
                "Review clean and overlapping performance "
                "together and seek independent validation.",
                model=summary.model_name,
                metric=summary.metric_name,
                mean_clean=float(summary.mean_clean),
                mean_overlap=float(summary.mean_overlap),
                mean_gap_pp=float(summary.mean_gap_pp),
                gap_sd_pp=float(summary.gap_sd_pp),
                min_gap_pp=float(summary.min_gap_pp),
                max_gap_pp=float(summary.max_gap_pp),
                evaluated_seeds=int(summary.n_seeds),
                positive_gaps=int(
                    summary.positive_gap_count
                ),
                negative_gaps=int(
                    summary.negative_gap_count
                ),
                numerical_zero_gaps=int(
                    summary.zero_gap_count
                ),
            )
        )

    return findings


def _uncertainty_findings(uncertainty):

    findings = []

    for estimate in uncertainty.estimates:

        inconclusive = (
            estimate.interpretation.startswith("inconclusive")
        )

        evidence = {
            "model": estimate.model_name,
            "seed": int(estimate.random_state),
            "metric": estimate.metric_name,
            "interpretation": estimate.interpretation,
            "observed_gap_pp": float(
                estimate.observed_gap_pp
            ),
            "test_groups": int(estimate.test_groups),
            "min_groups_per_class": int(
                estimate.min_groups_per_class
            ),
            "valid_bootstrap_draws": int(
                estimate.valid_repetitions
            ),
            "confidence_level": float(
                estimate.confidence_level
            ),
            "ci_lower_pp": (
                float(estimate.ci_lower_pp)
                if estimate.ci_lower_pp is not None
                else "unavailable"
            ),
            "ci_upper_pp": (
                float(estimate.ci_upper_pp)
                if estimate.ci_upper_pp is not None
                else "unavailable"
            ),
            "upstream_warnings": " | ".join(
                estimate.warnings
            ),
        }

        findings.append(
            _finding(
                "UNCERTAINTY_001",
                "conditional_uncertainty",
                (
                    "review"
                    if inconclusive or estimate.warnings
                    else "information"
                ),
                (
                    "The conditional gap direction remains "
                    "inconclusive under upstream uncertainty rules."
                    if inconclusive else
                    "The upstream interval indicates a conditional "
                    "gap direction for the fixed fitted models."
                ),
                "Review independent-group support, confidence "
                "intervals and warnings. Obtain further independent "
                "validation when needed. This interval does not "
                "establish pairwise model superiority or account "
                "for all retraining uncertainty.",
                **evidence,
            )
        )

    return findings


def _ranking_findings(ranking):

    findings = []

    for summary in ranking.summaries:

        reversals = sum(
            item.reversal_count
            for item in summary.pairwise
        )

        ties = sum(
            item.tie_transition_count
            for item in summary.pairwise
        )

        comparisons = sum(
            item.n_seeds
            for item in summary.pairwise
        )

        findings.append(
            _finding(
                "RANKING_001",
                "ranking_stability",
                "review" if reversals or ties else "information",
                (
                    "Model ordering changed across evaluation "
                    "protocols for some observed comparisons."
                    if reversals or ties else
                    "No strict ranking reversals or tie transitions "
                    "were observed in the examined comparisons. "
                    "This does not guarantee future stability."
                ),
                "Review deployment-aligned model performance "
                "and seed-wise rankings alongside mean scores. "
                "Do not infer statistical superiority from "
                "descriptive reversal frequencies.",
                family=ranking.family,
                metric=summary.metric_name,
                evaluated_seeds=int(summary.n_seeds),
                pairwise_comparisons=int(comparisons),
                strict_reversals=int(reversals),
                tie_transitions=int(ties),
                disjoint_top_sets=int(
                    summary.disjoint_top_sets
                ),
                first_protocol=summary.first.protocol,
                second_protocol=summary.second.protocol,
                first_mean_top=" | ".join(
                    summary.first.mean_ranking.top_models
                ),
                second_mean_top=" | ".join(
                    summary.second.mean_ranking.top_models
                ),
            )
        )

    return findings


def generate_recommendations(
    dataset,
    *,
    experiment=None,
    matched=None,
    uncertainty=None,
    provenance_confirmed=False,
):
    """Generate deployment-aligned descriptive recommendations."""

    _validate_inputs(
        dataset,
        experiment,
        matched,
        uncertainty,
        provenance_confirmed,
    )

    profile = profile_dataset(dataset)
    duplicates = analyze_duplicates(dataset)
    distribution = analyze_distribution(dataset)

    sensitivity = None
    regular_ranking = None
    matched_ranking = None

    if experiment is not None:

        sensitivity, regular_ranking = _validate_regular(
            dataset,
            profile,
            experiment,
        )

    if matched is not None:

        matched_ranking = _validate_matched(
            dataset,
            experiment,
            matched,
        )

    if uncertainty is not None:

        _validate_uncertainty(
            matched,
            uncertainty,
        )

    findings = _dataset_findings(
        profile,
        duplicates,
        distribution,
    )

    available = [
        "dataset_profile",
        "duplicate_analysis",
        "class_distribution",
    ]

    missing = []

    if experiment is not None:

        findings.extend(
            _regular_findings(experiment, sensitivity)
        )

        findings.extend(
            _ranking_findings(regular_ranking)
        )

        available.extend([
            "regular_experiment",
            "split_sensitivity",
            "regular_ranking",
        ])

        findings.append(
            _finding(
                "PROVENANCE_001",
                "provenance",
                (
                    "information"
                    if provenance_confirmed else "warning"
                ),
                (
                    "The caller confirmed common dataset provenance."
                    if provenance_confirmed else
                    "Common dataset provenance has not been "
                    "confirmed by the caller."
                ),
                "Preserve dataset fingerprints and experiment "
                "configuration records. Structural consistency "
                "and caller confirmation do not independently "
                "prove identical training feature values.",
                caller_confirmed=provenance_confirmed,
                cryptographic_identity_verified=False,
            )
        )

    else:

        missing.append("regular_experiment")

        findings.append(
            _finding(
                "MISSING_001",
                "missing_evidence",
                "review",
                "Regular experiment evidence is unavailable.",
                "Perform verified random-row and "
                "group-separated evaluations.",
                evidence_available=False,
            )
        )

    if matched is not None:

        findings.extend(_matched_findings(matched))

        findings.extend(
            _ranking_findings(matched_ranking)
        )

        available.extend([
            "matched_experiment",
            "matched_ranking",
        ])

    else:

        missing.append("matched_experiment")

        findings.append(
            _finding(
                "MISSING_002",
                "missing_evidence",
                "review",
                "Matched fixed-test evidence is unavailable.",
                "Consider matched evaluation after regular "
                "validation when it is feasible and relevant.",
                evidence_available=False,
            )
        )

    if uncertainty is not None:

        findings.extend(
            _uncertainty_findings(uncertainty)
        )

        available.append("conditional_uncertainty")

    else:

        missing.append("conditional_uncertainty")

        findings.append(
            _finding(
                "MISSING_003",
                "missing_evidence",
                "review",
                "Conditional uncertainty evidence is unavailable.",
                "Consider paired whole-group uncertainty "
                "analysis when matched predictions and "
                "sufficient group support are available.",
                evidence_available=False,
            )
        )

    findings.append(
        _finding(
            "LIMITATION_001",
            "limitations",
            "information",
            "These recommendations describe available evidence "
            "for the supported evaluation objective. They do "
            "not certify production readiness.",
            "Conduct independent deployment-relevant testing "
            "and review operational and domain requirements.",
            production_certification=False,
            universal_model_selection=False,
        )
    )

    return RecommendationResult(
        objective=dataset.objective,
        recommended_protocol="group_separated",
        provenance_confirmed=provenance_confirmed,
        available_evidence=tuple(available),
        missing_evidence=tuple(missing),
        findings=tuple(findings),
    )
