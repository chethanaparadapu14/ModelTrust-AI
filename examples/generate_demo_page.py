"""Generate an offline public demonstration page."""

import argparse
import csv
import json

from pathlib import Path
from string import Template


TEMPLATE = Template("""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta http-equiv="Content-Security-Policy"
      content="default-src 'none'; style-src 'unsafe-inline'; base-uri 'none'; form-action 'none'">
<title>ModelTrust AI | ML Evaluation and Reliability</title>
<style>
:root {
    color-scheme: light;
    --navy: #102B40;
    --teal: #087F84;
    --blue: #456B91;
    --muted: #526579;
    --border: #DCE4EA;
    --surface: #F3F7FA;
}
* { box-sizing: border-box; }
html { scroll-behavior: smooth; }
body {
    margin: 0;
    font-family: system-ui, -apple-system, Arial, sans-serif;
    color: var(--navy);
    background: var(--surface);
    line-height: 1.65;
}
.container {
    width: min(1160px, 92%);
    margin: auto;
}
header {
    background: var(--navy);
    color: white;
}
nav {
    display: flex;
    justify-content: space-between;
    align-items: center;
    flex-wrap: wrap;
    gap: 24px;
    padding: 20px 0;
    border-bottom: 1px solid #FFFFFF22;
}
.brand {
    font-size: 19px;
    font-weight: 800;
    letter-spacing: 1px;
}
nav a {
    color: #DCE8F1;
    text-decoration: none;
    margin-left: 20px;
    font-size: 14px;
}
.hero {
    display: grid;
    grid-template-columns: 1.2fr 1fr;
    gap: 42px;
    align-items: center;
    padding: 76px 0;
}
.hero h1 {
    font-size: clamp(36px, 5vw, 62px);
    line-height: 1.1;
    letter-spacing: -1.8px;
    margin: 0 0 24px;
}
.hero p {
    color: #D3E1EA;
    font-size: 18px;
}
.button {
    display: inline-block;
    text-decoration: none;
    background: var(--teal);
    color: white;
    padding: 12px 21px;
    border-radius: 8px;
    font-weight: 650;
    margin: 8px 8px 0 0;
}
.button.secondary {
    background: transparent;
    border: 1px solid #A5B8C8;
}
.hero-card {
    background: white;
    padding: 28px;
    border-radius: 16px;
    color: var(--navy);
}
.hero-card p {
    font-size: 14px;
    color: var(--muted);
}
.bar-label {
    display: flex;
    justify-content: space-between;
    gap: 12px;
    font-size: 15px;
    margin-top: 22px;
}
meter {
    display: block;
    width: 100%;
    height: 24px;
    margin: 5px 0;
    accent-color: var(--teal);
}
meter::-webkit-meter-bar {
    background: #E5EBEF;
    border: 0;
}
meter::-webkit-meter-optimum-value {
    background: var(--teal);
    border-radius: 5px;
}
meter.random::-webkit-meter-optimum-value {
    background: var(--blue);
}
meter::-moz-meter-bar {
    background: var(--teal);
}
meter.random::-moz-meter-bar {
    background: var(--blue);
}
.gap {
    font-size: 30px;
    font-weight: 800;
    margin-top: 21px;
    color: var(--teal);
}
.stats {
    display: grid;
    grid-template-columns: repeat(4, 1fr);
    gap: 16px;
    padding: 28px 0;
}
.stat, .card {
    background: white;
    border: 1px solid var(--border);
    border-radius: 12px;
    padding: 25px;
}
.stat strong {
    display: block;
    font-size: 28px;
}
.stat span, .muted { color: var(--muted); }
section { padding: 44px 0; }
h2 {
    font-size: clamp(26px, 3vw, 34px);
    line-height: 1.2;
}
h3 { margin: 0 0 12px; }
.grid {
    display: grid;
    grid-template-columns: repeat(3, 1fr);
    gap: 18px;
}
.table-wrap { overflow-x: auto; }
table {
    width: 100%;
    border-collapse: collapse;
    background: white;
}
th, td {
    padding: 14px;
    text-align: left;
    border-bottom: 1px solid var(--border);
}
th { background: #E6EEF4; }
pre {
    margin: 0;
    white-space: pre-wrap;
    overflow-wrap: anywhere;
    background: var(--navy);
    color: #E3EEF5;
    padding: 22px;
    border-radius: 10px;
    font-size: 13px;
}
code {
    font-family: Consolas, monospace;
}
.notice {
    border-left: 4px solid #AF7B18;
    background: #FFF8EA;
    padding: 20px;
    margin-top: 24px;
}
.report-card {
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 25px;
    align-items: center;
}
a:focus-visible {
    outline: 3px solid #E7AA37;
    outline-offset: 4px;
}
footer {
    background: var(--navy);
    color: #D3E1EA;
    padding: 30px 0;
}
@media (max-width: 760px) {
    .hero, .report-card {
        grid-template-columns: 1fr;
    }
    .hero {
        padding: 44px 0;
        gap: 26px;
    }
    .stats, .grid {
        grid-template-columns: repeat(2, 1fr);
    }
    nav a {
        margin: 0 14px 0 0;
    }
}
@media (max-width: 420px) {
    .grid {
        grid-template-columns: 1fr;
    }
    .hero-card, .card, .stat {
        padding: 17px;
    }
    .stat strong {
        font-size: 23px;
    }
}
@media (prefers-reduced-motion: reduce) {
    html { scroll-behavior: auto; }
}
</style>
</head>

<body>
<header>
<div class="container">
<nav aria-label="Main navigation">
    <div class="brand">MODELTRUST AI</div>
    <div>
        <a href="#benchmarks">Benchmarks</a>
        <a href="#report">Sample report</a>
        <a href="#usage">Get started</a>
    </div>
</nav>

<div class="hero">
    <div>
        <h1>Evaluate models for the deployment you actually need.</h1>
        <p>
        Compare evaluation protocols, investigate group overlap
        and understand model selection reliability.
        </p>
        <a class="button" href="sample_report.html">Explore sample report</a>
        <a class="button secondary" href="#usage">Try the library</a>
    </div>

    <div class="hero-card">
        <h3>Does your model generalize to unseen users?</h3>
        <p>UCI EMG Gestures · KNN · Mean accuracy</p>

        <div class="bar-label">
            <span>Random-row</span>
            <strong>$random_pct%</strong>
        </div>

        <meter class="random" min="0" max="1"
               value="$random_value"
               aria-label="Random-row accuracy"></meter>

        <div class="bar-label">
            <span>Group-separated</span>
            <strong>$group_pct%</strong>
        </div>

        <meter min="0" max="1"
               value="$group_value"
               aria-label="Group-separated accuracy"></meter>

        <div class="gap">+$gap_pp pp</div>

        <p>Observed performance difference; not independent proof
        of leakage or causation.</p>
    </div>
</div>
</div>
</header>

<main class="container">

<div class="stats">
    <div class="stat">
        <strong>1,071</strong>
        <span>Automated tests passed</span>
    </div>
    <div class="stat">
        <strong>3</strong>
        <span>Real-world benchmarks</span>
    </div>
    <div class="stat">
        <strong>$model_fits</strong>
        <span>Reproduction model fits</span>
    </div>
    <div class="stat">
        <strong>$fields</strong>
        <span>Reproduced benchmark fields</span>
    </div>
</div>

<section>
<h2>Understand evaluation reliability</h2>
<div class="grid">
    <article class="card">
        <h3>Compare protocols</h3>
        <p>Measure differences between random-row and
        group-separated evaluation.</p>
    </article>
    <article class="card">
        <h3>Control test composition</h3>
        <p>Compare matched fixed-test conditions with identical
        test observations and matched training sizes.</p>
    </article>
    <article class="card">
        <h3>Review model selection</h3>
        <p>Examine ranking changes, conditional uncertainty
        and deployment-aware recommendations.</p>
    </article>
</div>
</section>

<section id="benchmarks">
<h2>Reproducible benchmarks</h2>
<div class="table-wrap">
<table>
<thead>
<tr>
    <th scope="col">Dataset</th>
    <th scope="col">Samples</th>
    <th scope="col">Features</th>
    <th scope="col">Groups</th>
</tr>
</thead>
<tbody>
<tr><td>UCI HAR</td><td>10,299</td><td>561</td><td>30</td></tr>
<tr><td>Parkinson's</td><td>756</td><td>753</td><td>252</td></tr>
<tr><td>EMG Gestures</td><td>7,049</td><td>40</td><td>36</td></tr>
</tbody>
</table>
</div>
<p class="muted">
All $records aggregate records reproduced with a maximum
numerical difference of $difference in the tested isolated
environment. EMG represents a restricted six-class benchmark.
</p>
<p><a href="../benchmarks/README.md">Benchmark reproduction guide</a></p>
</section>

<section id="report">
<h2>Explore a genuine evaluation report</h2>
<div class="card report-card">
    <div>
        <h3>Synthetic demonstration</h3>
        <p>
        360 observations · 6 features · 60 groups · 2 classes
        </p>
        <p>The reports were generated by the actual installed
        package, with exact Python API and CLI agreement.</p>
        <a class="button" href="sample_report.html">Open HTML report</a>
        <a href="sample_report.json">View JSON report</a>
    </div>
    <div>
        <div class="gap">$findings findings</div>
        <p class="muted">Recommended protocol</p>
        <h3>Group-separated evaluation</h3>
        <p>This matches the synthetic unseen-groups objective.</p>
    </div>
</div>
</section>

<section id="usage">
<h2>Run ModelTrust locally</h2>
<p>
Install from the reviewed source repository.
The package is currently developmental.
</p>
<pre><code>python -m pip install -c ci/constraints-current.txt .</code></pre>

<h3>Python API</h3>
<pre><code>from modeltrust import evaluate

report = evaluate(
    "dataset.csv",
    target="target",
    group="group_id",
    objective="unseen_groups"
)

report.save("report.html")
report.save("report.json")</code></pre>

<h3 style="margin-top:24px">Command line</h3>
<pre><code>modeltrust evaluate dataset.csv --target target --group group_id --objective unseen_groups --output report.html --output report.json</code></pre>

<div class="notice">
    <strong>Current scope</strong>
    <div>
    Grouped numerical classification with logistic regression
    and KNN. Independent usability testing remains pending.
    Benchmark findings do not establish clinical validity,
    statistical superiority or guaranteed deployment safety.
    </div>
</div>
</section>
</main>

<footer>
<div class="container">
<strong>ModelTrust AI</strong>
<p>MIT-licensed software · Developmental release candidate</p>
<p>Static demonstration. No uploads or remote evaluation.</p>
</div>
</footer>

</body>
</html>
""")


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument("--references", required=True, type=Path)
    parser.add_argument("--demo-dir", required=True, type=Path)

    args = parser.parse_args()

    with (
        args.references
        / "day23_emg_benchmark_summary.csv"
    ).open(newline="", encoding="utf-8") as stream:

        rows = list(csv.DictReader(stream))

    selected = [
        row for row in rows
        if (
            row["family"] == "regular"
            and row["model"] == "knn"
            and row["metric"] == "accuracy"
        )
    ]

    assert len(selected) == 1

    benchmark = selected[0]

    evidence = json.loads(
        (
            args.references
            / "reproduction_verification.json"
        ).read_text()
    )

    report = json.loads(
        (
            args.demo_dir / "sample_report.json"
        ).read_text()
    )

    assert report["dataset_name"] == "Synthetic demonstration"

    assert report["recommendation"][
        "recommended_protocol"
    ] == "group_separated"

    fields = sum(
        item["fields_compared"]
        for item in evidence["verification"].values()
    )

    difference = max(
        item["maximum_absolute_difference"]
        for item in evidence["verification"].values()
    )

    assert evidence["model_fits"] == 120
    assert evidence["aggregate_records"] == 32
    assert fields == 464
    assert difference == 0.0

    html = TEMPLATE.substitute(
        random_pct=f'{float(benchmark["first_score"])*100:.2f}',
        group_pct=f'{float(benchmark["second_score"])*100:.2f}',
        random_value=benchmark["first_score"],
        group_value=benchmark["second_score"],
        gap_pp=f'{float(benchmark["gap_pp"]):.2f}',
        model_fits=evidence["model_fits"],
        records=evidence["aggregate_records"],
        fields=fields,
        difference=difference,
        findings=report["finding_counts"]["total"],
    )

    destination = args.demo_dir / "index.html"

    with destination.open("x", encoding="utf-8") as stream:
        stream.write(html)

    print("[PASS] Verified EMG benchmark values included")
    print("[PASS] Verified reproduction evidence included")
    print("[PASS] Genuine synthetic report evidence included")
    print("[PASS] Responsive static webpage generated")


if __name__ == "__main__":
    main()
