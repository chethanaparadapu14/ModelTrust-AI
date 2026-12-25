"""Standalone, accessible HTML reports for ModelTrust AI."""

from html import escape
from pathlib import Path

from .schema import ReportError, validate_report


CSS = """
:root {
    color-scheme: light;
    --navy: #142c43;
    --ink: #172b3b;
    --muted: #4b6171;
    --line: #dbe4ea;
    --bg: #f2f6f8;
    --teal: #087f82;
}
* { box-sizing: border-box; }
html { scroll-behavior: smooth; }
body {
    margin: 0;
    font: 15px/1.6 system-ui, sans-serif;
    color: var(--ink);
    background: var(--bg);
}
main, .header-inner, nav div, footer div {
    max-width: 1180px;
    margin: auto;
    padding: 24px;
}
header {
    background: var(--navy);
    color: white;
    border-bottom: 5px solid var(--teal);
}
header p { color: #e1eaf1; }
.brand {
    font-size: 14px;
    letter-spacing: .08em;
    font-weight: 700;
}
h1 {
    font-size: clamp(27px, 4vw, 42px);
    line-height: 1.15;
    margin: 22px 0 10px;
}
h2 {
    font-size: 23px;
    line-height: 1.3;
    margin: 0 0 18px;
}
h3 { font-size: 17px; margin: 0 0 10px; }
p { margin: 8px 0; overflow-wrap: anywhere; }
nav {
    background: white;
    border-bottom: 1px solid var(--line);
}
nav div {
    display: flex;
    gap: 20px;
    flex-wrap: wrap;
    padding-top: 12px;
    padding-bottom: 12px;
}
nav a {
    color: var(--navy);
    font-size: 14px;
    font-weight: 600;
    text-decoration: underline;
    text-underline-offset: 4px;
}
a:focus-visible, [tabindex]:focus-visible {
    outline: 3px solid #087f82;
    outline-offset: 4px;
}
section {
    background: white;
    border: 1px solid var(--line);
    border-radius: 13px;
    padding: 26px;
    margin-bottom: 22px;
    scroll-margin-top: 16px;
}
.kpis {
    display: grid;
    grid-template-columns: repeat(4, minmax(0, 1fr));
    gap: 12px;
    margin: 18px 0;
}
.kpi {
    background: #f5f8fa;
    border: 1px solid var(--line);
    border-radius: 10px;
    padding: 14px;
}
.kpi strong {
    display: block;
    font-size: 26px;
    line-height: 1.3;
}
.kpi span { color: var(--muted); font-size: 13px; }
.muted { color: var(--muted); }
.callout {
    border-left: 4px solid var(--teal);
    background: #edf8f7;
    padding: 14px 16px;
    margin: 16px 0;
    border-radius: 4px;
}
.note {
    background: #fff8e8;
    border-left: 4px solid #92610c;
    padding: 12px 15px;
    margin: 16px 0;
}
.tags {
    display: flex;
    flex-wrap: wrap;
    gap: 8px;
    list-style: none;
    padding: 0;
}
.tags li {
    background: #eef3f6;
    border: 1px solid var(--line);
    border-radius: 6px;
    padding: 4px 9px;
    overflow-wrap: anywhere;
}
.level-counts {
    display: flex;
    flex-wrap: wrap;
    gap: 10px;
    margin: 18px 0;
}
.level {
    display: inline-block;
    border-radius: 5px;
    padding: 4px 9px;
    font-size: 12px;
    font-weight: 700;
}
.information { background: #e5effa; color: #214e79; }
.review { background: #fff0cf; color: #795000; }
.warning { background: #fde8e8; color: #9b2424; }
.comparison {
    border: 1px solid var(--line);
    background: #fbfcfd;
    border-radius: 9px;
    padding: 16px;
    margin: 12px 0;
    break-inside: avoid;
}
.bar-row {
    display: grid;
    grid-template-columns: 145px minmax(70px, 1fr) 90px;
    align-items: center;
    gap: 12px;
    margin: 10px 0;
}
.bar-track {
    background: #e4ebef;
    height: 13px;
    border-radius: 5px;
    overflow: hidden;
}
.bar {
    height: 100%;
    border-radius: 5px;
}
.first-bar { background: #486e94; }
.second-bar { background: #087f82; }
.value {
    font-variant-numeric: tabular-nums;
    text-align: right;
    font-weight: 650;
}
.gap {
    font-weight: 600;
    border-top: 1px solid var(--line);
    padding-top: 8px;
    margin-top: 12px;
}
.table-scroll {
    overflow-x: auto;
    border: 1px solid var(--line);
    border-radius: 8px;
}
table {
    border-collapse: collapse;
    width: 100%;
    font-size: 13px;
}
caption {
    text-align: left;
    padding: 12px;
    font-weight: 650;
}
th, td {
    text-align: left;
    vertical-align: top;
    padding: 12px;
    border-bottom: 1px solid var(--line);
    overflow-wrap: anywhere;
}
th { background: #ebf1f5; }
tbody tr:nth-child(even) { background: #f8fafb; }
.table-scroll table { min-width: 680px; }
.category-heading {
    margin: 25px 0 10px;
    padding-bottom: 8px;
    border-bottom: 1px solid var(--line);
}
.finding {
    padding: 18px 0;
    border-bottom: 1px solid var(--line);
}
.finding:last-child { border-bottom: 0; }
.finding-heading {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    gap: 10px;
}
.finding h3 { margin: 0; }
details { margin: 10px 0; }
summary {
    cursor: pointer;
    color: #23566f;
    font-weight: 600;
}
dl {
    display: grid;
    grid-template-columns: minmax(120px, 1fr) 2fr;
    gap: 5px 12px;
    background: #f5f8fa;
    border-radius: 8px;
    padding: 12px;
}
dt { color: var(--muted); overflow-wrap: anywhere; }
dd { margin: 0; overflow-wrap: anywhere; }
footer { color: var(--muted); font-size: 13px; }
@media (max-width: 650px) {
    main, .header-inner, nav div, footer div { padding: 14px; }
    section { padding: 17px; }
    .kpis { grid-template-columns: repeat(2, minmax(0, 1fr)); }
    .bar-row {
        grid-template-columns: minmax(0, 1fr) 76px;
        gap: 5px 8px;
    }
    .bar-row .bar-label { grid-column: 1 / -1; }
    dl { grid-template-columns: 1fr; }
    dd { margin-bottom: 7px; }
}
@media print {
    body { background: white; font-size: 11pt; }
    header { background: white; color: black; }
    header p { color: black; }
    nav { display: none; }
    main, .header-inner, footer div { padding: 0; }
    section { border: 0; padding: 10px 0; }
    h2, h3 { break-after: avoid; }
    .table-scroll { overflow: visible; }
    .table-scroll table { min-width: 0; font-size: 9pt; }
    th, td { padding: 6px; }
    .bar, .level, .bar-track {
        print-color-adjust: exact;
        -webkit-print-color-adjust: exact;
    }
    .finding { break-inside: avoid; }
}
"""


SCORE_FIELDS = {
    "mean_random_row",
    "mean_group_separated",
    "mean_clean",
    "mean_overlap",
    "majority_baseline_accuracy",
    "majority_baseline_balanced_accuracy",
    "confidence_level",
}


def _escape(value):

    return escape(str(value), quote=True)


def _label(value):

    text = str(value).replace("_", " ")

    return text[:1].upper() + text[1:]


def _evidence(finding):

    return {
        item.name: item.value
        for item in finding.evidence
    }


def _select(document, rule):

    return [
        _evidence(finding)
        for finding in document.recommendation.findings
        if finding.rule_id == rule
    ]


def _number(value, field):

    if type(value) not in (int, float):
        raise ReportError(f"Invalid numeric report field: {field}")

    return float(value)


def _score(value):

    number = _number(value, "score")

    if not 0 <= number <= 1:
        raise ReportError("Performance score outside [0, 1]")

    return f"{number * 100:.2f}%"


def _pp(value):

    if value is None or value == "unavailable":

        return "Unavailable"

    return f"{_number(value, 'gap'):+.4f} pp"


def _display(name, value):

    if isinstance(value, bool):
        return "Yes" if value else "No"

    if name in SCORE_FIELDS:
        return _score(value)

    if name.endswith("_pp"):
        return _pp(value)

    if isinstance(value, float):
        return f"{value:.6g}"

    if value == "":
        return "None reported"

    return str(value)


def _kpi(title, value):

    return (
        '<div class="kpi">'
        f'<span>{_escape(title)}</span>'
        f'<strong>{_escape(value)}</strong>'
        '</div>'
    )


def _tags(values):

    return (
        '<ul class="tags">'
        + "".join(
            f'<li>{_escape(_label(value))}</li>'
            for value in values
        )
        + '</ul>'
    )


def _section(identifier, title, content):

    return (
        f'<section id="{identifier}">'
        f'<h2>{_escape(title)}</h2>'
        f'{content}'
        '</section>'
    )


def _overview(document):

    recommendation = document.recommendation

    profiles = _select(document, "DATASET_001")

    profile = profiles[0] if profiles else {}

    kpis = "".join([
        _kpi("Samples", profile.get("samples", "Unavailable")),
        _kpi("Features", profile.get("features", "Unavailable")),
        _kpi("Groups", profile.get("groups", "Unavailable")),
        _kpi("Findings", document.total_findings),
    ])

    counts = (
        '<div class="level-counts">'
        f'<span class="level information">'
        f'{document.information_count} Information</span>'
        f'<span class="level review">'
        f'{document.review_count} Review</span>'
        f'<span class="level warning">'
        f'{document.warning_count} Warning</span>'
        '</div>'
    )

    missing = (
        _tags(recommendation.missing_evidence)
        if recommendation.missing_evidence
        else '<p>No missing evidence in the supplied bundle.</p>'
    )

    provenance = (
        "Caller confirmed common dataset provenance."
        if recommendation.provenance_confirmed
        else "Common experiment provenance has not been confirmed "
             "by the caller."
    )

    content = (
        f'<div class="kpis">{kpis}</div>'
        f'{counts}'
        '<p class="muted">Finding levels describe attention, '
        'not calibrated deployment risk.</p>'
        '<div class="callout">'
        '<h3>Recommended evaluation protocol</h3>'
        f'<strong>{_escape(_label(recommendation.recommended_protocol))}'
        '</strong>'
        '<p>Aligned with evaluation on previously unseen groups.</p>'
        '</div>'
        '<h3>Available evidence</h3>'
        f'{_tags(recommendation.available_evidence)}'
        '<h3>Missing evidence</h3>'
        f'{missing}'
        '<h3>Evidence provenance</h3>'
        f'<p>{_escape(provenance)} Structural consistency and '
        'caller confirmation do not prove identical training '
        'feature values.</p>'
    )

    return _section("overview", "Evaluation overview", content)


def _bar(label, value, style):

    score = _score(value)

    width = f"{float(value) * 100:.8f}"

    return (
        '<div class="bar-row">'
        f'<span class="bar-label">{_escape(label)}</span>'
        '<div class="bar-track" aria-hidden="true">'
        f'<div class="bar {style}" style="width:{width}%"></div>'
        '</div>'
        f'<span class="value">{score}</span>'
        '</div>'
    )


def _comparison(item, first, second, first_key, second_key):

    model = _escape(item.get("model", "Unavailable"))

    metric = _escape(
        _label(item.get("metric", "Unavailable"))
    )

    gap = _escape(
        _pp(item.get("mean_gap_pp"))
    )

    return (
        '<article class="comparison">'
        f'<h3>{model} · {metric}</h3>'
        + _bar(first, item.get(first_key), "first-bar")
        + _bar(second, item.get(second_key), "second-bar")
        + f'<p class="gap">{_escape(first)} minus '
          f'{_escape(second)}: {gap}</p>'
        '</article>'
    )


def _performance(document):

    regular = _select(document, "SENSITIVITY_001")
    matched = _select(document, "MATCHED_001")

    parts = [
        '<h3>Random-row versus group-separated</h3>',
    ]

    if regular:

        for item in regular:

            parts.append(
                _comparison(
                    item,
                    "Random-row",
                    "Group-separated",
                    "mean_random_row",
                    "mean_group_separated",
                )
            )

        parts.append(
            '<p class="note">Different test populations may '
            'contribute to the observed gaps. They are not '
            'causal estimates of group overlap.</p>'
        )

    else:
        parts.append('<p>Regular evaluation evidence unavailable.</p>')

    parts.append('<h3>Matched fixed-test evaluation</h3>')

    if matched:

        for item in matched:

            parts.append(
                _comparison(
                    item,
                    "Overlap",
                    "Clean",
                    "mean_overlap",
                    "mean_clean",
                )
            )

        parts.append(
            '<p class="note">Identical test rows, training sizes '
            'and training class composition are controlled. '
            'Other composition differences remain.</p>'
        )

    else:
        parts.append('<p>Matched evaluation evidence unavailable.</p>')

    return _section(
        "performance",
        "Model performance and signed gaps",
        "".join(parts),
    )


def _table(headers, rows, caption):

    heading = "".join(
        f'<th scope="col">{_escape(item)}</th>'
        for item in headers
    )

    body = "".join(
        '<tr>'
        + "".join(f'<td>{_escape(cell)}</td>' for cell in row)
        + '</tr>'
        for row in rows
    )

    return (
        '<div class="table-scroll" tabindex="0" '
        f'role="region" aria-label="{_escape(caption)}">'
        '<table>'
        f'<caption>{_escape(caption)}</caption>'
        f'<thead><tr>{heading}</tr></thead>'
        f'<tbody>{body}</tbody>'
        '</table></div>'
    )


def _uncertainty(document):

    items = _select(document, "UNCERTAINTY_001")

    if not items:

        return _section(
            "uncertainty",
            "Conditional uncertainty",
            '<p>Conditional uncertainty evidence unavailable.</p>',
        )

    rows = []

    for item in items:

        lower = _pp(item.get("ci_lower_pp"))
        upper = _pp(item.get("ci_upper_pp"))

        confidence = _score(item["confidence_level"])

        rows.append([
            item["model"],
            item["metric"],
            item["seed"],
            _pp(item["observed_gap_pp"]),
            f"{confidence}: {lower} to {upper}",
            item["test_groups"],
            _label(item["interpretation"]),
        ])

    content = _table(
        (
            "Model",
            "Metric",
            "Seed",
            "Observed gap",
            "Conditional interval",
            "Test groups",
            "Interpretation",
        ),
        rows,
        "Paired whole-group bootstrap results",
    )

    content += (
        '<p class="note">Intervals are conditional on fixed '
        'fitted models. They do not establish pairwise model '
        'superiority or include all retraining uncertainty. '
        'See individual findings for upstream warnings.</p>'
    )

    return _section(
        "uncertainty",
        "Conditional uncertainty",
        content,
    )


def _ranking(document):

    items = _select(document, "RANKING_001")

    if not items:

        return _section(
            "ranking",
            "Ranking stability",
            '<p>Ranking stability evidence unavailable.</p>',
        )

    rows = []

    for item in items:

        rows.append([
            _label(item["family"]),
            _label(item["metric"]),
            item["first_mean_top"],
            item["second_mean_top"],
            f"{item['strict_reversals']}/"
            f"{item['pairwise_comparisons']}",
            item["tie_transitions"],
        ])

    content = _table(
        (
            "Protocol family",
            "Metric",
            "First protocol mean top",
            "Second protocol mean top",
            "Strict reversals",
            "Tie transitions",
        ),
        rows,
        "Observed model-selection stability",
    )

    content += (
        '<p class="note">Reversal frequencies are descriptive '
        'for the selected comparisons. Zero observed reversals '
        'do not guarantee future stability.</p>'
    )

    return _section(
        "ranking",
        "Ranking stability",
        content,
    )


def _findings(document):

    grouped = {}

    for finding in document.recommendation.findings:

        grouped.setdefault(
            finding.category, []
        ).append(finding)

    parts = []

    for category, findings in grouped.items():

        parts.append(
            '<h3 class="category-heading">'
            f'{_escape(_label(category))}</h3>'
        )

        for finding in findings:

            items = "".join(
                f'<dt>{_escape(_label(item.name))}</dt>'
                f'<dd>{_escape(_display(item.name, item.value))}</dd>'
                for item in finding.evidence
            )

            parts.append(
                '<article class="finding">'
                '<div class="finding-heading">'
                f'<h3>{_escape(finding.rule_id)}</h3>'
                f'<span class="level {finding.level}">'
                f'{_escape(_label(finding.level))}</span>'
                '</div>'
                f'<p>{_escape(finding.interpretation)}</p>'
                '<p><strong>Recommended action:</strong> '
                f'{_escape(finding.recommended_action)}</p>'
                '<details open><summary>Supporting evidence</summary>'
                f'<dl>{items}</dl>'
                '</details></article>'
            )

    return _section(
        "findings",
        "Evidence and recommended actions",
        "".join(parts),
    )


def render_html(document):

    """Render a complete local report without external assets."""

    validate_report(document)

    dataset = _escape(document.dataset_name)

    objective = _escape(
        _label(document.recommendation.objective)
    )

    navigation = (
        '<nav aria-label="Report sections"><div>'
        '<a href="#overview">Overview</a>'
        '<a href="#performance">Performance</a>'
        '<a href="#uncertainty">Uncertainty</a>'
        '<a href="#ranking">Ranking</a>'
        '<a href="#findings">Findings and actions</a>'
        '</div></nav>'
    )

    content = "".join([
        _overview(document),
        _performance(document),
        _uncertainty(document),
        _ranking(document),
        _findings(document),
    ])

    return (
        '<!DOCTYPE html>\n'
        '<html lang="en"><head>'
        '<meta charset="utf-8">'
        '<meta name="viewport" content="width=device-width, initial-scale=1">'
        '<meta http-equiv="Content-Security-Policy" '
        'content="default-src \'none\'; style-src \'unsafe-inline\'; '
        'base-uri \'none\'; form-action \'none\'">'
        f'<title>ModelTrust AI — {dataset}</title>'
        f'<style>{CSS}</style>'
        '</head><body>'
        '<header><div class="header-inner">'
        '<div class="brand">MODELTRUST AI</div>'
        '<h1>ML evaluation and reliability report</h1>'
        f'<p><strong>{dataset}</strong> · Objective: {objective}</p>'
        '</div></header>'
        f'{navigation}<main id="main">{content}</main>'
        '<footer><div>'
        f'<p>Report schema {_escape(document.schema_version)}. '
        'Descriptive evaluation support, not production certification.</p>'
        '<p>Review metadata and evidence before public sharing.</p>'
        '</div></footer></body></html>\n'
    )


def write_html_report(document, path):

    content = render_html(document)

    destination = Path(path)

    with destination.open("x", encoding="utf-8") as output:
        output.write(content)

    return destination
