import { lazy, Suspense, useEffect, useRef, useState } from "react";
import {
  ShieldCheck,
  FileUp,
  Database,
  Play,
  Activity,
  LockKeyhole,
  AlertCircle,
  LoaderCircle,
  RefreshCw,
} from "lucide-react";

import {
  getHealth,
  previewDataset,
  evaluateDataset,
} from "./api";

import type {
  DatasetPreview,
  EvaluationResult,
  Health,
} from "./types";

const Results = lazy(() => import("./Results"));

type Phase = "idle" | "preview" | "evaluate";

const MAX_BYTES = 10 * 1024 * 1024;

function errorMessage(error: unknown) {
  if (error instanceof Error) {
    if (
      error.name === "TimeoutError" ||
      error.name === "AbortError"
    ) {
      return "The request timed out. Please try again.";
    }

    if (error.message === "Failed to fetch") {
      return "The evaluation server could not be reached.";
    }

    return error.message;
  }

  return "An unexpected request error occurred.";
}

export default function App() {
  const inputRef = useRef<HTMLInputElement>(null);

  const [health, setHealth] = useState<Health | null>(null);
  const [healthState, setHealthState] = useState("checking");

  const [file, setFile] = useState<File | null>(null);
  const [preview, setPreview] = useState<DatasetPreview | null>(null);
  const [target, setTarget] = useState("");
  const [group, setGroup] = useState("");
  const [phase, setPhase] = useState<Phase>("idle");
  const [error, setError] = useState("");
  const [result, setResult] = useState<EvaluationResult | null>(null);

  const busy = phase !== "idle";

  async function checkHealth(signal?: AbortSignal) {
    setHealthState("checking");

    try {
      const data = await getHealth(
        signal ?? AbortSignal.timeout(5000),
      );
      setHealth(data);
      setHealthState("connected");
    } catch {
      if (!signal?.aborted || signal.reason?.name === "TimeoutError") {
        setHealth(null);
        setHealthState("unavailable");
      }
    }
  }

  useEffect(() => {
    const controller = new AbortController();

    void checkHealth(
      AbortSignal.any([
        controller.signal,
        AbortSignal.timeout(5000),
      ]),
    );

    return () => controller.abort();
  }, []);

  async function chooseFile(selected: File) {
    if (busy) return;

    setError("");
    setFile(null);
    setPreview(null);
    setResult(null);
    setTarget("");
    setGroup("");

    if (!selected.name.toLowerCase().endsWith(".csv")) {
      setError("Please select a CSV file.");
      return;
    }

    if (selected.size > MAX_BYTES) {
      setError("CSV exceeds the 10 MiB upload limit.");
      return;
    }

    setPhase("preview");

    try {
      const data = await previewDataset(
        selected,
        AbortSignal.timeout(25000),
      );

      setFile(selected);
      setPreview(data);

    } catch (failure) {
      setError(errorMessage(failure));
    } finally {
      setPhase("idle");
    }
  }

  async function runEvaluation() {
    if (!file || !target || !group || target === group || busy) {
      return;
    }

    setError("");
    setResult(null);
    setPhase("evaluate");

    try {
      const data = await evaluateDataset(
        file,
        target,
        group,
        AbortSignal.timeout(150000),
      );

      setResult(data);

    } catch (failure) {
      setError(errorMessage(failure));
    } finally {
      setPhase("idle");
    }
  }

  function reset() {
    if (busy) return;

    setFile(null);
    setPreview(null);
    setResult(null);
    setTarget("");
    setGroup("");
    setError("");

    if (inputRef.current) {
      inputRef.current.value = "";
    }
  }

  return (
    <div className="application">
      <header className="topbar">
        <div className="brand">
          <div className="brand-icon">
            <ShieldCheck size={27} />
          </div>
          <div>
            <strong>ModelTrust AI</strong>
            <span>Evaluation workspace</span>
          </div>
        </div>

        <div className="connection">
          <span className={`status-dot ${healthState}`} />
          {healthState === "connected"
            ? `Engine ${health?.engine_version}`
            : healthState === "checking"
              ? "Checking engine"
              : "Engine unavailable"}

          {healthState === "unavailable" && (
            <button
              className="icon-button"
              aria-label="Reconnect to evaluation engine"
              onClick={() => void checkHealth()}
            >
              <RefreshCw size={16} />
            </button>
          )}
        </div>
      </header>

      <main className="workspace">
        <div className="intro">
          <h1>Evaluate model reliability</h1>
          <p>
            Compare evaluation protocols for generalization
            to previously unseen groups.
          </p>
        </div>

        <div className="workspace-grid">
          <aside className="configuration panel">
            <div className="section-heading">
              <h2>Evaluation setup</h2>
              {file && (
                <button
                  className="text-button"
                  disabled={busy}
                  onClick={reset}
                >
                  Reset
                </button>
              )}
            </div>

            <div
              className="upload-zone"
              onDragOver={event => event.preventDefault()}
              onDrop={event => {
                event.preventDefault();
                const selected = event.dataTransfer.files[0];

                if (selected) void chooseFile(selected);
              }}
            >
              <FileUp size={32} />

              <strong>{file ? file.name : "Upload dataset"}</strong>

              <span>CSV · Maximum 10 MiB</span>

              <input
                ref={inputRef}
                type="file"
                accept=".csv,text/csv"
                hidden
                disabled={busy}
                onChange={event => {
                  const selected = event.target.files?.[0];
                  if (selected) void chooseFile(selected);
                  event.target.value = "";
                }}
              />

              <button
                className="secondary-button"
                disabled={busy}
                onClick={() => inputRef.current?.click()}
              >
                {file ? "Change file" : "Choose CSV file"}
              </button>
            </div>

            {preview && (
              <div className="dataset-summary">
                <Database size={18} />
                <div>
                  <strong>
                    {preview.rows.toLocaleString()} observations
                  </strong>
                  <span>{preview.column_count} columns</span>
                </div>
              </div>
            )}

            <div className="form-field">
              <label htmlFor="target">Target column</label>
              <select
                id="target"
                value={target}
                disabled={!preview || busy}
                onChange={event => {
                  setTarget(event.target.value);
                  setResult(null);
                }}
              >
                <option value="">Select target</option>
                {preview?.columns.map(column => (
                  <option
                    key={column}
                    value={column}
                    disabled={column === group}
                  >
                    {column}
                  </option>
                ))}
              </select>
            </div>

            <div className="form-field">
              <label htmlFor="group">Group identifier</label>
              <select
                id="group"
                value={group}
                disabled={!preview || busy}
                onChange={event => {
                  setGroup(event.target.value);
                  setResult(null);
                }}
              >
                <option value="">Select group</option>
                {preview?.columns.map(column => (
                  <option
                    key={column}
                    value={column}
                    disabled={column === target}
                  >
                    {column}
                  </option>
                ))}
              </select>
            </div>

            <div className="form-field">
              <label>Deployment objective</label>
              <div className="fixed-field">
                Previously unseen groups
              </div>
            </div>

            <div className="configuration-details">
              <span>Models</span>
              <strong>Logistic regression · KNN</strong>
              <span>Evaluation</span>
              <strong>5 seeds · 40 model fits</strong>
            </div>

            <button
              className="primary-button run-button"
              disabled={
                !file || !target || !group ||
                target === group || busy ||
                healthState !== "connected"
              }
              onClick={() => void runEvaluation()}
            >
              {phase === "evaluate"
                ? <LoaderCircle className="spinner" size={18} />
                : <Play size={18} />}
              {phase === "evaluate"
                ? "Evaluating..."
                : "Run reliability evaluation"}
            </button>

            <div className="privacy-note">
              <LockKeyhole size={15} />
              Dataset processed locally.
            </div>

            {error && (
              <div className="error-message" role="alert">
                <AlertCircle size={18} />
                {error}
              </div>
            )}
          </aside>

          <div className="main-content" aria-live="polite">
            {phase === "preview" ? (
              <div className="empty-state panel">
                <LoaderCircle className="spinner" size={34} />
                <h2>Inspecting dataset</h2>
                <p>Validating CSV structure and resource limits.</p>
              </div>
            ) : phase === "evaluate" ? (
              <div className="empty-state panel">
                <LoaderCircle className="spinner" size={36} />
                <h2>Evaluation in progress</h2>
                <p>
                  Running the actual ML engine and generating
                  your reliability report.
                </p>
                <span>Up to 120 seconds for evaluation.</span>
              </div>
            ) : result ? (
              <Suspense fallback={<div className="panel">Loading results...</div>}><Results result={result} /></Suspense>
            ) : (
              <div className="empty-state panel">
                <div className="empty-icon">
                  <Activity size={42} />
                </div>
                <h2>Ready for evaluation</h2>
                <p>
                  Upload a grouped classification dataset,
                  select your columns and run a reliability evaluation.
                </p>
                <div className="empty-features">
                  <span>Performance comparison</span>
                  <span>Model ranking stability</span>
                  <span>Uncertainty analysis</span>
                  <span>Actionable findings</span>
                </div>
              </div>
            )}
          </div>
        </div>
      </main>

      <footer>
        ModelTrust AI · Experimental development release
      </footer>
    </div>
  );
}
