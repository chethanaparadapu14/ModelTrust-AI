"""Tests for ModelTrust HTML and JSON reporting."""

import json
from dataclasses import FrozenInstanceError, replace
from html.parser import HTMLParser

import pandas as pd
import pytest

from modeltrust.validation import validate_dataset

from modeltrust.recommendations import (
    generate_recommendations,
    Finding,
    EvidenceItem,
)

from modeltrust.reporting import (
    ReportError,
    ReportDocument,
    build_report,
    render_html,
    render_json,
    write_html_report,
    write_json_report,
)


@pytest.fixture
def recommendation():

    frame = pd.DataFrame([
        {
            "feature": group * 4 + index,
            "target": index % 2,
            "group_id": f"group_{group}",
        }
        for group in range(6)
        for index in range(4)
    ])

    dataset = validate_dataset(
        frame,
        target="target",
        group="group_id",
        objective="unseen_groups",
    )

    return generate_recommendations(dataset)


@pytest.fixture
def document(recommendation):

    return build_report(
        recommendation,
        dataset_name="Synthetic dataset",
    )


def finding(rule, category, **values):

    return Finding(
        rule_id=rule,
        category=category,
        level="review",
        evidence=tuple(
            EvidenceItem(name, value)
            for name, value in values.items()
        ),
        interpretation="Synthetic verification evidence.",
        recommended_action="Review evaluation results.",
    )


@pytest.fixture
def full_document(recommendation):

    extra = (
        finding(
            "SENSITIVITY_001",
            "split_sensitivity",
            model="logistic_regression",
            metric="balanced_accuracy",
            mean_random_row=0.91,
            mean_group_separated=0.82,
            mean_gap_pp=9.0,
        ),
        finding(
            "MATCHED_001",
            "matched_evaluation",
            model="knn",
            metric="accuracy",
            mean_overlap=0.75,
            mean_clean=0.80,
            mean_gap_pp=-5.0,
        ),
        finding(
            "UNCERTAINTY_001",
            "conditional_uncertainty",
            model="knn",
            metric="accuracy",
            seed=42,
            observed_gap_pp=-5.0,
            ci_lower_pp=-10.0,
            ci_upper_pp=1.0,
            confidence_level=0.95,
            test_groups=12,
            interpretation="inconclusive_interval_includes_zero",
        ),
        finding(
            "RANKING_001",
            "ranking_stability",
            family="regular",
            metric="accuracy",
            first_mean_top="knn",
            second_mean_top="logistic_regression",
            strict_reversals=2,
            tie_transitions=1,
            pairwise_comparisons=5,
        ),
    )

    result = replace(
        recommendation,
        findings=tuple(
            item for item in recommendation.findings
            if not item.rule_id.startswith("MISSING_")
        ) + extra,
        available_evidence=(
            recommendation.available_evidence
            + (
                "regular_experiment",
                "matched_experiment",
                "conditional_uncertainty",
            )
        ),
        missing_evidence=(),
    )

    return build_report(
        result,
        dataset_name="Complete synthetic report",
    )


class ReportParser(HTMLParser):

    def __init__(self):

        super().__init__()

        self.tags = []
        self.text = []

    def handle_starttag(self, tag, attrs):

        self.tags.append((tag, dict(attrs)))

    def handle_data(self, data):

        self.text.append(data)


def test_report_document(document):

    assert isinstance(document, ReportDocument)

    assert document.schema_version == "1.0"

    assert document.dataset_name == "Synthetic dataset"

    assert document.total_findings == len(
        document.recommendation.findings
    )


def test_finding_counts(document):

    levels = [
        item.level
        for item in document.recommendation.findings
    ]

    assert document.information_count == levels.count(
        "information"
    )

    assert document.review_count == levels.count("review")
    assert document.warning_count == levels.count("warning")


def test_json_preserves_evidence(document):

    actual = json.loads(render_json(document))

    expected = json.loads(
        json.dumps(document.recommendation.to_dict())
    )

    assert actual["recommendation"] == expected


@pytest.mark.parametrize("renderer", [render_html, render_json])
def test_deterministic_output(document, renderer):

    assert renderer(document) == renderer(document)


@pytest.mark.parametrize("name", [
    "",
    "   ",
    None,
    123,
])
def test_invalid_dataset_name(recommendation, name):

    with pytest.raises(ReportError):

        build_report(
            recommendation,
            dataset_name=name,
        )


@pytest.mark.parametrize("result", [
    None, {}, [], "result",
])
def test_invalid_recommendation(result):

    with pytest.raises(ReportError):

        build_report(
            result,
            dataset_name="Invalid",
        )


@pytest.mark.parametrize("changes", [
    {"objective": "known_groups"},
    {"recommended_protocol": "random_row"},
    {"provenance_confirmed": "yes"},
    {"findings": ()},
    {"available_evidence": ("same", "same")},
    {"missing_evidence": ("same", "same")},
    {
        "available_evidence": ("same",),
        "missing_evidence": ("same",),
    },
])
def test_invalid_recommendation_metadata(
    recommendation, changes,
):

    with pytest.raises(ReportError):

        build_report(
            replace(recommendation, **changes),
            dataset_name="Invalid metadata",
        )


@pytest.mark.parametrize("value", [
    float("nan"),
    float("inf"),
    float("-inf"),
    [],
    {},
    None,
])
def test_invalid_evidence_value(recommendation, value):

    original = recommendation.findings[0]

    invalid = replace(
        original,
        evidence=(EvidenceItem("invalid", value),),
    )

    result = replace(
        recommendation,
        findings=(invalid,) + recommendation.findings[1:],
    )

    with pytest.raises(ReportError):

        build_report(
            result,
            dataset_name="Invalid evidence",
        )


def test_duplicate_evidence_field(recommendation):

    invalid = replace(
        recommendation.findings[0],
        evidence=(
            EvidenceItem("same", 1),
            EvidenceItem("same", 2),
        ),
    )

    result = replace(
        recommendation,
        findings=(invalid,) + recommendation.findings[1:],
    )

    with pytest.raises(ReportError):

        build_report(
            result,
            dataset_name="Duplicate evidence",
        )


@pytest.mark.parametrize("level", [
    "critical", "unknown", "",
])
def test_invalid_finding_level(recommendation, level):

    invalid = replace(
        recommendation.findings[0],
        level=level,
    )

    result = replace(
        recommendation,
        findings=(invalid,) + recommendation.findings[1:],
    )

    with pytest.raises(ReportError):

        build_report(
            result,
            dataset_name="Invalid level",
        )


@pytest.mark.parametrize("renderer", [
    render_html, render_json,
])
def test_inconsistent_document_counts(document, renderer):

    invalid = replace(
        document,
        warning_count=document.warning_count + 1,
    )

    with pytest.raises(ReportError):
        renderer(invalid)


def test_invalid_schema_version(document):

    with pytest.raises(ReportError):

        render_json(
            replace(document, schema_version="999")
        )


def test_all_html_sections(document):

    parser = ReportParser()
    parser.feed(render_html(document))

    identifiers = {
        attrs.get("id")
        for _, attrs in parser.tags
    }

    assert {
        "overview",
        "performance",
        "uncertainty",
        "ranking",
        "findings",
    } <= identifiers


def test_missing_evidence_display(document):

    html = render_html(document)

    assert "Regular evaluation evidence unavailable" in html
    assert "Matched evaluation evidence unavailable" in html
    assert "Conditional uncertainty evidence unavailable" in html
    assert "Ranking stability evidence unavailable" in html


def test_full_report_scores_and_gaps(full_document):

    html = render_html(full_document)

    assert "91.00%" in html
    assert "82.00%" in html
    assert "+9.0000 pp" in html

    assert "75.00%" in html
    assert "80.00%" in html
    assert "-5.0000 pp" in html


def test_full_report_uncertainty(full_document):

    html = render_html(full_document)

    assert "95.00%" in html
    assert "-10.0000 pp" in html
    assert "+1.0000 pp" in html
    assert "Inconclusive interval includes zero" in html


def test_full_report_ranking(full_document):

    html = render_html(full_document)

    assert "2/5" in html
    assert "Tie transitions" in html
    assert "logistic_regression" in html


def test_all_findings_visible(full_document):

    parser = ReportParser()
    parser.feed(render_html(full_document))

    details = [
        attrs
        for tag, attrs in parser.tags
        if tag == "details"
    ]

    assert len(details) == full_document.total_findings

    assert all("open" in attrs for attrs in details)


def test_unavailable_interval(full_document):

    updated = []

    for item in full_document.recommendation.findings:

        if item.rule_id == "UNCERTAINTY_001":

            item = replace(
                item,
                evidence=tuple(
                    EvidenceItem(value.name, "unavailable")
                    if value.name in (
                        "ci_lower_pp",
                        "ci_upper_pp",
                    )
                    else value
                    for value in item.evidence
                ),
            )

        updated.append(item)

    result = replace(
        full_document.recommendation,
        findings=tuple(updated),
    )

    document = build_report(
        result,
        dataset_name="Unavailable interval",
    )

    assert "Unavailable to Unavailable" in render_html(document)


def test_html_injection_resistance(recommendation):

    payload = '<script>alert("test")</script>'

    malicious = Finding(
        rule_id=payload,
        category=payload,
        level="warning",
        evidence=(
            EvidenceItem(payload, payload),
        ),
        interpretation=payload,
        recommended_action=payload,
    )

    result = replace(
        recommendation,
        findings=recommendation.findings + (malicious,),
    )

    document = build_report(
        result,
        dataset_name=payload,
    )

    html = render_html(document)

    assert "<script>" not in html
    assert "&lt;script&gt;" in html

    parser = ReportParser()
    parser.feed(html)

    assert not any(
        tag == "script"
        for tag, _ in parser.tags
    )


def test_no_external_resources(full_document):

    parser = ReportParser()
    parser.feed(render_html(full_document))

    for tag, attrs in parser.tags:

        assert tag not in (
            "script",
            "iframe",
            "embed",
            "object",
            "link",
        )

        assert not any(
            key.lower().startswith("on")
            for key in attrs
        )

        if "href" in attrs:

            assert attrs["href"].startswith("#")

        assert "src" not in attrs


def test_accessibility_structure(full_document):

    parser = ReportParser()
    parser.feed(render_html(full_document))

    assert ("html", {"lang": "en"}) in parser.tags

    assert any(
        tag == "nav" and "aria-label" in attrs
        for tag, attrs in parser.tags
    )

    headers = [
        attrs
        for tag, attrs in parser.tags
        if tag == "th"
    ]

    assert headers

    assert all(
        attrs.get("scope") == "col"
        for attrs in headers
    )


@pytest.mark.parametrize("value", [-0.1, 1.1, "invalid"])
def test_invalid_performance_score(full_document, value):

    items = []

    for item in full_document.recommendation.findings:

        if item.rule_id == "SENSITIVITY_001":

            item = replace(
                item,
                evidence=tuple(
                    EvidenceItem(entry.name, value)
                    if entry.name == "mean_random_row"
                    else entry
                    for entry in item.evidence
                ),
            )

        items.append(item)

    result = replace(
        full_document.recommendation,
        findings=tuple(items),
    )

    document = build_report(
        result,
        dataset_name="Invalid score",
    )

    with pytest.raises(ReportError):
        render_html(document)


@pytest.mark.parametrize(
    "writer, renderer, filename",
    [
        (write_html_report, render_html, "report.html"),
        (write_json_report, render_json, "report.json"),
    ],
)
def test_file_export(
    document, tmp_path, writer, renderer, filename,
):

    path = tmp_path / filename

    assert writer(document, path) == path

    assert path.read_text(encoding="utf-8") == renderer(document)

    with pytest.raises(FileExistsError):
        writer(document, path)


def test_input_protection(full_document):

    before = json.dumps(
        full_document.recommendation.to_dict(),
        sort_keys=True,
    )

    render_html(full_document)
    render_json(full_document)

    after = json.dumps(
        full_document.recommendation.to_dict(),
        sort_keys=True,
    )

    assert before == after


def test_immutable_document(document):

    with pytest.raises(FrozenInstanceError):
        document.dataset_name = "Changed"


def test_no_raw_data_export(document):

    data = json.loads(render_json(document))

    recommendation = data["recommendation"]

    for field in (
        "X",
        "y",
        "groups",
        "train_indices",
        "test_indices",
        "y_pred",
        "raw_rows",
    ):

        assert field not in recommendation


def test_responsive_and_print_css(document):

    html = render_html(document)

    assert "@media (max-width: 650px)" in html
    assert "@media print" in html
    assert 'name="viewport"' in html
