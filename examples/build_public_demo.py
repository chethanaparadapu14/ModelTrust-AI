"""Prepare the reviewed static demonstration for public hosting."""

import argparse
from pathlib import Path
import shutil


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    args = parser.parse_args()

    source = Path(__file__).resolve().parents[1] / "demo"
    destination = args.output

    destination.mkdir(exist_ok=False)

    page = (source / "index.html").read_text(
        encoding="utf-8"
    )

    old_link = "../benchmarks/README.md"

    new_link = (
        "https://github.com/chethanaparadapu14/"
        "ModelTrust-AI/blob/main/benchmarks/README.md"
    )

    assert page.count(old_link) == 1
    page = page.replace(old_link, new_link)

    old_install = (
        "<pre><code>python -m pip install "
        "-c ci/constraints-current.txt .</code></pre>"
    )

    new_install = (
        "<p>Install the published developmental package:"
        "</p><pre><code>"
        "python -m pip install modeltrust-ai==0.1.0.dev0"
        "</code></pre>"
        "<p>Alternatively, install from a local clone:</p>"
        + old_install
    )

    assert page.count(old_install) == 1
    page = page.replace(old_install, new_install)

    (destination / "index.html").write_text(
        page,
        encoding="utf-8",
    )

    for name in ("sample_report.html", "sample_report.json"):
        shutil.copyfile(
            source / name,
            destination / name,
        )

    print("Static demonstration prepared:", destination)


if __name__ == "__main__":
    main()
