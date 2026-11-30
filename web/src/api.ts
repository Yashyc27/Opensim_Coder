import type {
  AdapterEntry,
  AppSettings,
  ArtifactType,
  BenchmarkCase,
  CompareResponse,
  EvaluationResponse,
  GenerateResponse,
  OverviewResponse,
  XmlValidateResponse,
} from "./types";

async function requestJson<T>(url: string, init?: RequestInit): Promise<T> {
  const response = await fetch(url, init);
  const text = await response.text();
  let data: unknown = null;
  if (text) {
    try {
      data = JSON.parse(text);
    } catch {
      data = { detail: text };
    }
  }
  if (!response.ok) {
    const detail =
      data && typeof data === "object" && "detail" in data && typeof (data as { detail: unknown }).detail === "string"
        ? (data as { detail: string }).detail
        : `Request failed with HTTP ${response.status}`;
    throw new Error(detail);
  }
  return data as T;
}

export function fetchOverview(): Promise<OverviewResponse> {
  return requestJson<OverviewResponse>("/api/overview");
}

export function unloadModel(): Promise<{ status: string }> {
  return requestJson<{ status: string }>("/api/model/unload", { method: "POST" });
}

export function generateArtifact(payload: {
  artifact_type: ArtifactType;
  task: string;
  context?: string;
  adapter_path?: string;
  auto_repair?: boolean;
  use_4bit?: boolean;
}): Promise<GenerateResponse> {
  return requestJson<GenerateResponse>("/api/generate", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
}

export function validateXmlText(xml_text: string, xsd_text?: string): Promise<XmlValidateResponse> {
  return requestJson<XmlValidateResponse>("/api/xml/validate", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ xml_text, xsd_text: xsd_text || null }),
  });
}

export function compareModels(payload: {
  artifact_type: Exclude<ArtifactType, "Natural language explanation">;
  task: string;
  context?: string;
  reference?: string;
  adapter_path: string;
  auto_repair?: boolean;
}): Promise<CompareResponse> {
  return requestJson<CompareResponse>("/api/compare", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
}

export function fetchBundledBenchmark(): Promise<{ count: number; cases: BenchmarkCase[]; raw_jsonl: string }> {
  return requestJson("/api/examples/benchmark");
}

export function parseBenchmarkFile(file: File): Promise<{ count: number; cases: BenchmarkCase[] }> {
  const form = new FormData();
  form.append("file", file);
  return requestJson("/api/evaluate/parse", { method: "POST", body: form });
}

export function runEvaluation(payload: {
  use_bundled: boolean;
  benchmark_jsonl?: string;
  adapter_path?: string;
  include_finetuned: boolean;
}): Promise<EvaluationResponse> {
  return requestJson<EvaluationResponse>("/api/evaluate", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
}

export function fetchBundledTraining(): Promise<{ count: number; sample: unknown; notes: string[] }> {
  return requestJson("/api/examples/training");
}

export function validateTrainingFile(
  file: File
): Promise<{ count: number; sample: unknown; notes: string[]; raw_jsonl: string }> {
  const form = new FormData();
  form.append("file", file);
  return requestJson("/api/training/validate", { method: "POST", body: form });
}

export function runTraining(payload: {
  use_bundled: boolean;
  training_jsonl?: string;
  epochs: number;
  learning_rate: number;
  max_length: number;
}): Promise<{ adapter_dir: string; metrics: Record<string, number>; adapters: AdapterEntry[] }> {
  return requestJson("/api/training/run", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
}

export function saveSettings(settings: AppSettings): Promise<{ settings: AppSettings; adapters: AdapterEntry[] }> {
  return requestJson("/api/settings", {
    method: "PUT",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(settings),
  });
}

export function importAdapterArchive(file: File): Promise<{ name: string; path: string; adapters: AdapterEntry[] }> {
  const form = new FormData();
  form.append("file", file);
  return requestJson("/api/adapters/import", { method: "POST", body: form });
}

export function downloadTextFile(filename: string, content: string, mime = "text/plain;charset=utf-8"): void {
  const blob = new Blob([content], { type: mime });
  const url = URL.createObjectURL(blob);
  const link = document.createElement("a");
  link.href = url;
  link.download = filename;
  document.body.appendChild(link);
  link.click();
  link.remove();
  URL.revokeObjectURL(url);
}
