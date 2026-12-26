"""Local dashboard API for ModelTrust AI."""

import asyncio
from dataclasses import asdict
from importlib.metadata import version
from threading import Lock

from fastapi import FastAPI, HTTPException, Request
from starlette.datastructures import UploadFile
from starlette.formparsers import MultiPartException
from starlette.middleware.trustedhost import TrustedHostMiddleware

from .csv_input import (
    CSVInputError,
    MAX_CSV_BYTES,
    inspect_csv,
)


from .evaluation import (
    evaluate_csv,
    EvaluationRejected,
    EvaluationTimeout,
    EvaluationFailure,
)


evaluation_lock = Lock()

MAX_REQUEST_BYTES = MAX_CSV_BYTES + 64 * 1024

ALLOWED_ORIGINS = {
    "http://localhost:5173",
    "http://127.0.0.1:5173",
    "http://localhost:8000",
    "http://127.0.0.1:8000",
}

app = FastAPI(
    title="ModelTrust AI Dashboard",
    docs_url=None,
    redoc_url=None,
    openapi_url=None,
)

app.add_middleware(
    TrustedHostMiddleware,
    allowed_hosts=["localhost", "127.0.0.1"],
)


@app.middleware("http")
async def response_headers(request, call_next):
    response = await call_next(request)
    response.headers["Cache-Control"] = "no-store"
    response.headers["X-Content-Type-Options"] = "nosniff"
    return response


def require_local_request(request: Request):
    if request.headers.get("X-ModelTrust-Request") != "1":
        raise HTTPException(403, "Required request header missing.")

    origin = request.headers.get("origin")

    if origin is not None and origin not in ALLOWED_ORIGINS:
        raise HTTPException(403, "Origin not allowed.")

    if request.headers.get("sec-fetch-site") == "cross-site":
        raise HTTPException(403, "Cross-site request rejected.")


async def read_upload(
    request: Request,
    field_names=(),
):
    require_local_request(request)

    media_type = request.headers.get(
        "content-type", ""
    ).split(";")[0].strip().lower()

    if media_type != "multipart/form-data":
        raise HTTPException(415, "Multipart upload required.")

    declared_size = request.headers.get("content-length")

    if declared_size is not None:
        try:
            size = int(declared_size)
        except ValueError:
            raise HTTPException(400, "Invalid request length.")

        if size < 0:
            raise HTTPException(400, "Invalid request length.")

        if size > MAX_REQUEST_BYTES:
            raise HTTPException(413, "Request exceeds size limit.")

    body = bytearray()

    try:
        async with asyncio.timeout(20):
            async for chunk in request.stream():
                if len(body) + len(chunk) > MAX_REQUEST_BYTES:
                    raise HTTPException(
                        413, "Request exceeds size limit."
                    )
                body.extend(chunk)
    except TimeoutError:
        raise HTTPException(408, "Upload timed out.")

    async def receive():
        return {
            "type": "http.request",
            "body": bytes(body),
            "more_body": False,
        }

    buffered = Request(request.scope, receive)

    try:
        async with buffered.form(
            max_files=1,
            max_fields=len(field_names),
            max_part_size=4096,
        ) as form:

            keys = [key for key, _ in form.multi_items()]
            expected = {"file", *field_names}

            if len(keys) != len(expected) or set(keys) != expected:
                raise HTTPException(400, "Invalid upload fields.")

            uploaded = form.get("file")

            if not isinstance(uploaded, UploadFile):
                raise HTTPException(400, "CSV file required.")

            content = await uploaded.read(MAX_CSV_BYTES + 1)

            fields = {
                name: form[name]
                for name in field_names
            }

            if not all(isinstance(v, str) for v in fields.values()):
                raise HTTPException(400, "Invalid configuration fields.")

    except MultiPartException:
        raise HTTPException(400, "Malformed multipart upload.")

    if len(content) > MAX_CSV_BYTES:
        raise HTTPException(413, "CSV exceeds the 10 MiB limit.")

    return content, fields


@app.get("/api/health")
async def health():
    return {
        "status": "ok",
        "engine_version": version("modeltrust-ai"),
        "mode": "local",
    }


@app.post("/api/preview")
async def preview(request: Request):
    content, _ = await read_upload(request)

    try:
        summary = inspect_csv(content)
    except CSVInputError as exc:
        raise HTTPException(422, str(exc))

    return asdict(summary)


@app.post("/api/evaluate")
async def evaluate_dataset(request: Request):
    content, fields = await read_upload(
        request,
        field_names=("target", "group"),
    )

    try:
        summary = inspect_csv(content)
    except CSVInputError as exc:
        raise HTTPException(422, str(exc))

    target = fields["target"]
    group = fields["group"]

    if target == group:
        raise HTTPException(
            422, "Target and group must be different columns."
        )

    if target not in summary.columns or group not in summary.columns:
        raise HTTPException(422, "Selected columns do not exist.")

    if not evaluation_lock.acquire(blocking=False):
        raise HTTPException(
            429, "Another evaluation is already running."
        )

    try:
        return await evaluate_csv(content, target, group)

    except EvaluationRejected:
        raise HTTPException(
            422,
            "Evaluation rejected. Check numerical features, "
            "target classes and group coverage.",
        )
    except EvaluationTimeout:
        raise HTTPException(504, "Evaluation exceeded 120 seconds.")
    except EvaluationFailure:
        raise HTTPException(500, "Evaluation could not be completed.")
    finally:
        evaluation_lock.release()
