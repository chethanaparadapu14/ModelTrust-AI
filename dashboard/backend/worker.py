"""Isolated ModelTrust evaluation worker."""

import json
import sys
from pathlib import Path

from modeltrust import evaluate, EvaluationAPIError


def main():
    directory = Path(sys.argv[1])

    config = json.loads(
        (directory / "config.json").read_text(encoding="utf-8")
    )

    try:
        report = evaluate(
            directory / "input.csv",
            target=config["target"],
            group=config["group"],
            objective="unseen_groups",
            dataset_name="Uploaded dataset",
        )
    except EvaluationAPIError:
        return 2

    result = {
        "report_json": report.to_json(),
        "report_html": report.to_html(),
    }

    with (directory / "result.json").open(
        "x", encoding="utf-8"
    ) as output:
        json.dump(result, output, ensure_ascii=False)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
