"""Bounded evaluation process management."""

import asyncio
import json
import os
import sys
import tempfile
from pathlib import Path


EVALUATION_TIMEOUT = 120
MAX_RESULT_BYTES = 16 * 1024 * 1024


class EvaluationRejected(Exception):
    pass


class EvaluationTimeout(Exception):
    pass


class EvaluationFailure(Exception):
    pass


async def evaluate_csv(content, target, group):
    worker = Path(__file__).resolve().with_name("worker.py")

    with tempfile.TemporaryDirectory(
        prefix="modeltrust-dashboard-"
    ) as temporary:
        directory = Path(temporary)

        (directory / "input.csv").write_bytes(content)

        (directory / "config.json").write_text(
            json.dumps({"target": target, "group": group}),
            encoding="utf-8",
        )

        environment = os.environ.copy()
        environment.pop("PYTHONPATH", None)

        for variable in [
            "OPENBLAS_NUM_THREADS",
            "OMP_NUM_THREADS",
            "MKL_NUM_THREADS",
        ]:
            environment[variable] = "2"

        process = await asyncio.create_subprocess_exec(
            sys.executable,
            "-I",
            str(worker),
            str(directory),
            cwd=directory,
            env=environment,
            stdout=asyncio.subprocess.DEVNULL,
            stderr=asyncio.subprocess.DEVNULL,
        )

        try:
            await asyncio.wait_for(
                process.wait(),
                timeout=EVALUATION_TIMEOUT,
            )
        except TimeoutError as exc:
            raise EvaluationTimeout() from exc
        finally:
            if process.returncode is None:
                try:
                    process.kill()
                except ProcessLookupError:
                    pass

                await process.wait()

        if process.returncode == 2:
            raise EvaluationRejected()

        if process.returncode != 0:
            raise EvaluationFailure()

        result = directory / "result.json"

        if not result.is_file():
            raise EvaluationFailure()

        if result.stat().st_size > MAX_RESULT_BYTES:
            raise EvaluationFailure()

        try:
            document = json.loads(
                result.read_text(encoding="utf-8")
            )

            if not isinstance(document["report_json"], str):
                raise ValueError()

            if not isinstance(document["report_html"], str):
                raise ValueError()

            json.loads(document["report_json"])

        except (ValueError, KeyError, TypeError) as exc:
            raise EvaluationFailure() from exc

        return document
