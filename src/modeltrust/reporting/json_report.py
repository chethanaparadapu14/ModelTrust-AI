"""Deterministic JSON serialization."""

import json
from pathlib import Path

from .schema import validate_report


def render_json(document):

    validate_report(document)

    return json.dumps(
        document.to_dict(),
        indent=2,
        ensure_ascii=False,
        allow_nan=False,
    ) + "\n"


def write_json_report(document, path):

    content = render_json(document)

    destination = Path(path)

    with destination.open("x", encoding="utf-8") as output:
        output.write(content)

    return destination
