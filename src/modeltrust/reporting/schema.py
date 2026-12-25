"""Validated, versioned ModelTrust report documents."""

from collections import Counter
from dataclasses import dataclass
from math import isfinite

from ..recommendations import (
    RecommendationResult,
    Finding,
    EvidenceItem,
)


SCHEMA_VERSION = "1.0"

LEVELS = (
    "information",
    "review",
    "warning",
)


class ReportError(ValueError):
    """Invalid report input."""


@dataclass(frozen=True)
class ReportDocument:

    schema_version: str
    dataset_name: str
    recommendation: RecommendationResult
    information_count: int
    review_count: int
    warning_count: int

    @property
    def total_findings(self):

        return (
            self.information_count
            + self.review_count
            + self.warning_count
        )

    def to_dict(self):

        return {
            "schema_version": self.schema_version,
            "dataset_name": self.dataset_name,
            "finding_counts": {
                "total": self.total_findings,
                "information": self.information_count,
                "review": self.review_count,
                "warning": self.warning_count,
            },
            "recommendation": self.recommendation.to_dict(),
        }


def _require(condition, message):

    if not condition:
        raise ReportError(message)


def _text(value, context):

    _require(
        isinstance(value, str) and bool(value.strip()),
        f"{context}: expected non-empty text",
    )


def _validate_evidence(item):

    _require(
        isinstance(item, EvidenceItem),
        "Invalid evidence item",
    )

    _text(item.name, "Evidence name")

    _require(
        type(item.value) in (str, int, float, bool),
        f"Unsupported evidence value: {item.name}",
    )

    if isinstance(item.value, float):

        _require(
            isfinite(item.value),
            f"Non-finite evidence value: {item.name}",
        )


def _validate_finding(finding):

    _require(
        isinstance(finding, Finding),
        "Invalid report finding",
    )

    _text(finding.rule_id, "Rule identifier")
    _text(finding.category, "Finding category")
    _text(finding.interpretation, "Finding interpretation")
    _text(finding.recommended_action, "Recommended action")

    _require(
        finding.level in LEVELS,
        "Unsupported finding level",
    )

    names = set()

    for item in finding.evidence:

        _validate_evidence(item)

        _require(
            item.name not in names,
            f"Duplicate evidence field: {item.name}",
        )

        names.add(item.name)


def build_report(recommendation, *, dataset_name):

    """Create a versioned document without altering evidence."""

    _require(
        isinstance(recommendation, RecommendationResult),
        "Expected RecommendationResult",
    )

    _text(dataset_name, "Dataset name")

    _require(
        recommendation.objective == "unseen_groups",
        "Unsupported report objective",
    )

    _require(
        recommendation.recommended_protocol
        == "group_separated",
        "Unsupported recommended protocol",
    )

    _require(
        isinstance(recommendation.provenance_confirmed, bool),
        "Invalid provenance confirmation",
    )

    available = recommendation.available_evidence
    missing = recommendation.missing_evidence

    for item in available + missing:
        _text(item, "Evidence availability")

    _require(
        len(set(available)) == len(available),
        "Duplicate available evidence",
    )

    _require(
        len(set(missing)) == len(missing),
        "Duplicate missing evidence",
    )

    _require(
        not set(available) & set(missing),
        "Contradictory evidence availability",
    )

    _require(
        bool(recommendation.findings),
        "Report requires at least one finding",
    )

    for finding in recommendation.findings:
        _validate_finding(finding)

    counts = Counter(
        finding.level
        for finding in recommendation.findings
    )

    return ReportDocument(
        schema_version=SCHEMA_VERSION,
        dataset_name=dataset_name.strip(),
        recommendation=recommendation,
        information_count=counts["information"],
        review_count=counts["review"],
        warning_count=counts["warning"],
    )


def validate_report(document):

    """Detect invalid or inconsistent manually constructed reports."""

    _require(
        isinstance(document, ReportDocument),
        "Expected ReportDocument",
    )

    expected = build_report(
        document.recommendation,
        dataset_name=document.dataset_name,
    )

    _require(
        expected == document,
        "Report document metadata or counts are inconsistent",
    )

    return document
