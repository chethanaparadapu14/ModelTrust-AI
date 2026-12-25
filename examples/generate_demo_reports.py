"""Generate verified synthetic demonstration reports."""

import argparse
import hashlib
import json
import re
import subprocess
import sys
import tempfile

from pathlib import Path

import pandas as pd

from modeltrust import evaluate


def main():

    parser = argparse.ArgumentParser(
        description="Generate authentic ModelTrust demo reports."
    )

    parser.add_argument("output", type=Path)

    args = parser.parse_args()

    output = args.output.resolve()

    destinations = [
        output / "sample_report.html",
        output / "sample_report.json",
    ]

    for path in destinations:

        if path.exists():
            raise FileExistsError(path)

    generator = (
        Path(__file__).resolve().parent
        / "generate_usability_fixture.py"
    )

    with tempfile.TemporaryDirectory(
        prefix="modeltrust-demo-"
    ) as temporary:

        work = Path(temporary)
        dataset = work / "synthetic.csv"

        subprocess.run(
            [
                sys.executable,
                "-I",
                str(generator),
                str(dataset),
            ],
            check=True,
        )

        frame = pd.read_csv(dataset)

        assert frame.shape == (360, 8)
        assert frame["group_id"].nunique() == 60
        assert frame["target"].nunique() == 2

        digest = hashlib.sha256(
            dataset.read_bytes()
        ).hexdigest()

        print("\n========== CLI DEMONSTRATION ==========", flush=True)

        subprocess.run(
            [
                sys.executable,
                "-I",
                "-m",
                "modeltrust",
                "evaluate",
                str(dataset),
                "--target",
                "target",
                "--group",
                "group_id",
                "--objective",
                "unseen_groups",
                "--dataset-name",
                "Synthetic demonstration",
                "--output",
                str(work / "sample_report.html"),
                "--output",
                str(work / "sample_report.json"),
            ],
            cwd=work,
            check=True,
        )

        print("\n========== API VERIFICATION ==========")

        report = evaluate(
            dataset,
            target="target",
            group="group_id",
            objective="unseen_groups",
            dataset_name="Synthetic demonstration",
        )

        html = (
            work / "sample_report.html"
        ).read_text(encoding="utf-8")

        json_text = (
            work / "sample_report.json"
        ).read_text(encoding="utf-8")

        document = json.loads(json_text)

        assert document == report.to_dict()
        assert html == report.to_html()

        assert document["dataset_name"] == (
            "Synthetic demonstration"
        )

        assert document["recommendation"][
            "recommended_protocol"
        ] == "group_separated"

        assert hashlib.sha256(
            dataset.read_bytes()
        ).hexdigest() == digest

        print("[PASS] Exact API and CLI JSON agreement")
        print("[PASS] Exact API and CLI HTML agreement")
        print("[PASS] Correct unseen-group recommendation")
        print("[PASS] Synthetic input unchanged")

        private_patterns = [
            r"/mnt/c/Users/",
            r"/home/[^/\s]+/",
            r"[A-Za-z]:\\Users\\",
        ]

        for content in (html, json_text):

            assert str(work) not in content

            for pattern in private_patterns:

                assert not re.search(
                    pattern,
                    content,
                )

        forbidden_keys = {
            "y_true",
            "y_pred",
            "train_indices",
            "test_indices",
            "source_indices",
            "source_test_indices",
            "local_test_indices",
        }

        def inspect(value):

            if isinstance(value, dict):

                assert not (
                    forbidden_keys & value.keys()
                )

                for child in value.values():
                    inspect(child)

            elif isinstance(value, list):

                for child in value:
                    inspect(child)

        inspect(document)

        print("[PASS] No matching private filesystem paths")
        print("[PASS] No individual predictions or split indices")

        output.mkdir(parents=True, exist_ok=True)

        for path in destinations:

            with path.open("xb") as stream:

                stream.write(
                    (work / path.name).read_bytes()
                )

            print("[PASS] Exported", path.name)

        print("\n========== DEMONSTRATION SUMMARY ==========")

        print("Dataset: Synthetic demonstration")
        print("Samples: 360")
        print("Features: 6")
        print("Groups: 60")
        print("Classes: 2")
        print("Findings:", document["finding_counts"])
        print("Recommended protocol: group_separated")

    print("\nDEMONSTRATION REPORT GENERATION: PASSED")


if __name__ == "__main__":
    main()
