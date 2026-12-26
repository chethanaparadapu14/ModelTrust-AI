# ModelTrust AI Dashboard

A local interactive interface for deployment-aware
machine learning evaluation.

## Architecture

- React, TypeScript and Vite frontend.
- FastAPI backend.
- Isolated Python evaluation worker.
- Published ModelTrust AI 0.1.0.dev0 library.

The dashboard reuses the library's public API and
does not implement an alternative evaluation engine.

## Requirements

Verified development environment:

- Ubuntu 24.04 under WSL.
- Python 3.12.3.
- Node.js 24.24.0.
- npm 11.21.3.

## Backend installation

From the repository root:

    python3 -m venv ~/.venvs/modeltrust-dashboard
    ~/.venvs/modeltrust-dashboard/bin/python -m pip install -r dashboard/backend/requirements.txt

Use requirements-lock.txt to reproduce the tested
dependency versions on a compatible Linux environment.

## Start the backend

From the repository root:

    ~/.venvs/modeltrust-dashboard/bin/python -m uvicorn dashboard.backend.app:app --host 127.0.0.1 --port 8000 --workers 1 --no-access-log

## Start the frontend

In a separate terminal:

    cd dashboard/frontend
    npm ci
    npm run dev

Open http://127.0.0.1:5173/.

## Supported workflow

1. Upload a grouped numerical classification CSV.
2. Select the target and group columns.
3. Run reliability evaluation.
4. Inspect performance, uncertainty, rankings and findings.
5. Download HTML and JSON reports.

## Current scope

- Binary and multiclass classification.
- Previously unseen groups.
- Logistic regression and KNN.
- Five seeds and 40 model fits.
- Maximum CSV size: 10 MiB.
- Maximum observations: 5000.
- Maximum numerical features: 100.
- One concurrent evaluation per server process.

## Privacy and limitations

The dashboard is intended for local use.

Datasets are processed locally through temporary
evaluation files. Raw observations are not exported
by default.

Do not expose the server publicly without additional
security and deployment review.

Findings do not certify production safety or clinical
validity. Performance gaps alone do not prove leakage.

## Verification

    python -m pytest -q dashboard/backend/tests

Run the backend tests using the dashboard environment.

From dashboard/frontend:

    npm run build

Independent usability evaluation remains pending.
