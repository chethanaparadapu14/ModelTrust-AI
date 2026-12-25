"""Run regression tests against an installed wheel."""

import os
import shutil
import subprocess
import sys
import tempfile

from pathlib import Path
from importlib.metadata import version

import modeltrust

ROOT = Path(__file__).resolve().parents[1]

location = Path(modeltrust.__file__).resolve()

assert "site-packages" in location.parts
assert not location.is_relative_to(ROOT / "src")

print("ModelTrust AI:", version("modeltrust-ai"), flush=True)
print("Python:", sys.version, flush=True)

for name in ("numpy", "pandas", "scikit-learn", "scipy"):
    print(f"{name}: {version(name)}", flush=True)

environment = os.environ.copy()

environment.pop("PYTHONPATH", None)
environment.pop("PYTHONHOME", None)

environment["PYTHONNOUSERSITE"] = "1"

with tempfile.TemporaryDirectory(
    prefix="modeltrust-ci-"
) as temporary:

    workspace = Path(temporary)

    shutil.copytree(
        ROOT / "tests",
        workspace / "tests",
        ignore=shutil.ignore_patterns(
            "__pycache__",
            "*.pyc",
            ".pytest_cache",
        ),
    )

    shutil.copy2(
        ROOT / "pyproject.toml",
        workspace / "pyproject.toml",
    )

    subprocess.run(
        [sys.executable, "-m", "pytest", "-q", "tests"],
        cwd=workspace,
        env=environment,
        check=True,
    )

print("INSTALLED PACKAGE REGRESSION: PASSED")
