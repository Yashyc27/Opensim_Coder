export type ArtifactType =
  | "OpenSim 4.6 .osim model XML"
  | "OpenSim 4.6 Python API script"
  | "General Python code"
  | "Natural language explanation";

export type CheckStatus = "PASS" | "WARN" | "FAIL" | "INFO";

export interface HardwareInfo {
  device: string;
  device_name: string;
  cuda_available: boolean;
  cuda_version: string | null;
  total_memory_gb: number | null;
  qlora_available: boolean;
}

export interface AppSettings {
  model_cache_dir: string;
  adapter_search_paths: string[];
  max_new_tokens: number;
  temperature: number;
  use_4bit: boolean;
}

export interface AdapterEntry {
  name: string;
  label: string;
  path: string;
  modified_at: string;
}

export interface BenchmarkReferenceRow {
  model: string;
  cases: number;
  exact_match_pct: number;
  first_try_pass_pct: number;
  xml_pass_pct: number;
  python_syntax_pct: number;
  repairs_used: number;
  mean_latency_s: number;
}

export interface OverviewResponse {
  model_id: string;
  hardware: HardwareInfo;
  settings: AppSettings;
  settings_error: string;
  adapters: AdapterEntry[];
  loaded_model: {
    loaded: boolean;
    adapter_path: string | null;
    use_4bit: boolean | null;
    model_cache_dir: string | null;
  };
  example_prompts: Record<string, string>;
  benchmark_reference: BenchmarkReferenceRow[];
  bundled_datasets: {
    train_available: boolean;
    benchmark_available: boolean;
  };
}

export interface ValidationCheck {
  name: string;
  status: CheckStatus;
  details: string[];
}

export interface ValidationReport {
  artifact_type: string;
  status: CheckStatus | "FAIL" | "WARN" | "PASS";
  checks: ValidationCheck[];
}

export interface GenerateResponse {
  output: string;
  artifact_type: ArtifactType;
  latency_seconds: number;
  model_label: string;
  repairs_used: number;
  initial_status: string;
  report: ValidationReport | null;
}

export interface XmlInspectResult {
  well_formed: boolean;
  schema_valid: boolean | null;
  passed: boolean;
  root_element: string | null;
  element_count: number;
  open_sim_model_found: boolean;
  errors: string[];
  warnings: string[];
}

export interface XmlValidateResponse {
  result: XmlInspectResult;
  opensim_report: ValidationReport | null;
}

export interface CompareRun extends GenerateResponse {
  label: string;
  exact_match: boolean | null;
}

export interface CompareResponse {
  artifact_type: ArtifactType;
  runs: CompareRun[];
  errors: string[];
  latency_delta_seconds: number | null;
}

export interface BenchmarkCase {
  prompt: string;
  reference: string;
  artifact_type: ArtifactType;
}

export interface EvaluationSummaryRow {
  model: string;
  cases: number;
  exact_match_pct: number;
  xml_pass_pct: number | null;
  xml_cases: number;
  python_syntax_pct: number | null;
  python_cases: number;
  mean_latency_s: number;
}

export interface EvaluationCaseRow {
  model: string;
  case: number;
  artifact_type: ArtifactType;
  prompt: string;
  reference: string;
  output: string;
  exact_match: boolean;
  initial_status: string;
  repairs_used: number;
  xml_validation: string;
  python_syntax: string;
  latency_seconds: number;
  model_label: string;
  report: ValidationReport | null;
}

export interface EvaluationResponse {
  summary: EvaluationSummaryRow[];
  rows: EvaluationCaseRow[];
  errors: string[];
}
