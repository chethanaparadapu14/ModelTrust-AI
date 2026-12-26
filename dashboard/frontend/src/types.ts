export interface DatasetPreview {
  columns: string[];
  rows: number;
  column_count: number;
}

export interface EvidenceItem {
  name: string;
  value: unknown;
}

export interface Finding {
  rule_id: string;
  category: string;
  level: string;
  evidence: EvidenceItem[];
  interpretation: string;
  recommended_action: string;
}

export interface EvaluationReport {
  schema_version: string;
  dataset_name: string;
  finding_counts: {
    total: number;
    information: number;
    review: number;
    warning: number;
  };
  recommendation: {
    objective: string;
    recommended_protocol: string;
    provenance_confirmed: boolean;
    available_evidence: string[];
    missing_evidence: string[];
    findings: Finding[];
  };
}

export interface EvaluationResult {
  report: EvaluationReport;
  report_json: string;
  report_html: string;
}

export interface Health {
  status: string;
  engine_version: string;
  mode: string;
}
