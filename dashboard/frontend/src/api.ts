import type {
  DatasetPreview,
  EvaluationResult,
  Health,
} from "./types";

async function request<T>(
  endpoint: string,
  form?: FormData,
  signal?: AbortSignal,
): Promise<T> {
  const response = await fetch(`/api/${endpoint}`, {
    method: form ? "POST" : "GET",
    headers: form ? { "X-ModelTrust-Request": "1" } : {},
    body: form,
    cache: "no-store",
    credentials: "omit",
    signal,
  });

  const data = await response.json();

  if (!response.ok) {
    throw new Error(
      typeof data.detail === "string"
        ? data.detail
        : "The request could not be completed.",
    );
  }

  return data as T;
}

export function getHealth(signal?: AbortSignal) {
  return request<Health>("health", undefined, signal);
}

export function previewDataset(
  file: File,
  signal?: AbortSignal,
) {
  const form = new FormData();
  form.append("file", file);

  return request<DatasetPreview>("preview", form, signal);
}

export async function evaluateDataset(
  file: File,
  target: string,
  group: string,
  signal?: AbortSignal,
): Promise<EvaluationResult> {
  const form = new FormData();

  form.append("file", file);
  form.append("target", target);
  form.append("group", group);

  const result = await request<{
    report_json: string;
    report_html: string;
  }>("evaluate", form, signal);

  if (
    typeof result.report_json !== "string" ||
    typeof result.report_html !== "string"
  ) {
    throw new Error("Invalid evaluation response.");
  }

  const report = JSON.parse(result.report_json);

  if (
    report.schema_version !== "1.0" ||
    !Array.isArray(report.recommendation?.findings)
  ) {
    throw new Error("Unsupported report structure.");
  }

  return { ...result, report };
}

export function downloadReport(
  result: EvaluationResult,
  format: "html" | "json",
) {
  const content =
    format === "html" ? result.report_html : result.report_json;

  const blob = new Blob([content], {
    type: format === "html"
      ? "text/html"
      : "application/json",
  });

  const url = URL.createObjectURL(blob);
  const link = document.createElement("a");

  link.href = url;
  link.download = `modeltrust-report.${format}`;

  document.body.appendChild(link);
  link.click();
  link.remove();

  setTimeout(() => URL.revokeObjectURL(url), 1000);
}
