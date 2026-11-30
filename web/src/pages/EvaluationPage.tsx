import { useRef, useState } from "react";
import { AlertCircle, BarChart3, ChevronDown, ChevronRight, Download, Loader2, Play, Upload } from "lucide-react";
import { downloadTextFile, fetchBundledBenchmark, parseBenchmarkFile, runEvaluation } from "../api";
import { CodeViewer } from "../components/CodeViewer";
import { HeroBackdrop } from "../components/HeroBackdrop";
import { MetricBarChart } from "../components/MetricBarChart";
import { ValidationPanel } from "../components/ValidationPanel";
import { usePageMotion, useScrollTriggerRefresh } from "../motion/usePageMotion";
import type { AdapterEntry, BenchmarkCase, EvaluationResponse, OverviewResponse } from "../types";

interface EvaluationPageProps {
  overview: OverviewResponse;
  selectedAdapter: AdapterEntry | null;
  adapterAvailable: boolean;
}

function escapeCsv(value: unknown): string {
  const str = String(value ?? "");
  return /[",\n]/.test(str) ? `"${str.replace(/"/g, '""')}"` : str;
}

export function EvaluationPage({ overview, selectedAdapter, adapterAvailable }: EvaluationPageProps) {
  const pageRef = useRef<HTMLDivElement>(null);
  const [useBundled, setUseBundled] = useState(false);
  const [customJsonl, setCustomJsonl] = useState("");
  const [cases, setCases] = useState<BenchmarkCase[]>([]);
  const [previewOpen, setPreviewOpen] = useState(false);
  const [includeFinetuned, setIncludeFinetuned] = useState(true);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");
  const [results, setResults] = useState<EvaluationResponse | null>(null);
  const [expandedRow, setExpandedRow] = useState<Record<string, boolean>>({});

  usePageMotion(pageRef, []);
  useScrollTriggerRefresh([cases.length, previewOpen, results, expandedRow]);

  async function toggleBundled(checked: boolean) {
    setUseBundled(checked);
    setError("");
    if (!checked) {
      setCases([]);
      return;
    }
    try {
      const res = await fetchBundledBenchmark();
      setCases(res.cases);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Could not load bundled benchmark.");
    }
  }

  async function handleFileUpload(file: File | undefined) {
    if (!file) return;
    setUseBundled(false);
    setError("");
    try {
      const parsed = await parseBenchmarkFile(file);
      const raw = await file.text();
      setCustomJsonl(raw);
      setCases(parsed.cases);
    } catch (err) {
      setCases([]);
      setError(err instanceof Error ? err.message : "Invalid benchmark JSONL.");
    }
  }

  async function handleRunBenchmark() {
    setError("");
    setLoading(true);
    try {
      const data = await runEvaluation({
        use_bundled: useBundled,
        benchmark_jsonl: useBundled ? undefined : customJsonl,
        adapter_path: adapterAvailable && selectedAdapter ? selectedAdapter.path : "",
        include_finetuned: Boolean(adapterAvailable && selectedAdapter && includeFinetuned),
      });
      setResults(data);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Benchmark execution failed.");
    } finally {
      setLoading(false);
    }
  }

  function exportCsv() {
    if (!results) return;
    const headers = [
      "model",
      "case",
      "artifact_type",
      "exact_match",
      "initial_status",
      "repairs_used",
      "xml_validation",
      "python_syntax",
      "latency_seconds",
      "model_label",
    ];
    const lines = [
      headers.join(","),
      ...results.rows.map((row) =>
        [
          row.model,
          row.case,
          row.artifact_type,
          row.exact_match,
          row.initial_status,
          row.repairs_used,
          row.xml_validation,
          row.python_syntax,
          row.latency_seconds,
          row.model_label,
        ]
          .map(escapeCsv)
          .join(",")
      ),
    ];
    downloadTextFile("opensim_coder_eval.csv", lines.join("\n"), "text/csv;charset=utf-8");
  }

  function exportJson() {
    if (!results) return;
    downloadTextFile("opensim_coder_eval.json", JSON.stringify(results.rows, null, 2), "application/json");
  }

  const rateChartGroups = results
    ? [
        {
          groupLabel: "Exact-match (%)",
          bars: results.summary.map((s, idx) => ({
            label: s.model,
            value: s.exact_match_pct,
            color: idx === 0 ? "#64748B" : "#0066CC",
          })),
        },
        {
          groupLabel: "XML pass (%)",
          bars: results.summary.map((s, idx) => ({
            label: s.model,
            value: s.xml_pass_pct ?? 0,
            color: idx === 0 ? "#64748B" : "#0066CC",
          })),
        },
        {
          groupLabel: "Python syntax (%)",
          bars: results.summary.map((s, idx) => ({
            label: s.model,
            value: s.python_syntax_pct ?? 0,
            color: idx === 0 ? "#64748B" : "#0066CC",
          })),
        },
      ]
    : [];

  const latencyChartGroups = results
    ? [
        {
          groupLabel: "Mean latency (s)",
          bars: results.summary.map((s, idx) => ({
            label: s.model,
            value: s.mean_latency_s,
            color: idx === 0 ? "#64748B" : "#0891B2",
          })),
        },
      ]
    : [];

  return (
    <div ref={pageRef}>
      <header className="apple-hero-subpage">
        <HeroBackdrop />
        <div>
          <h1 data-gsap="hero">Evaluation Bench</h1>
          <p data-gsap="hero">
            Execute real Hugging Face inference across the bundled 5-case held-out OpenSim benchmark or a custom JSONL
            suite and export reproducible CSV/JSON metrics.
          </p>
        </div>
      </header>

      <div className="panel" style={{ marginBottom: "1.25rem" }} data-gsap="reveal">
        {overview.bundled_datasets.benchmark_available && (
          <label className="checkbox-row">
            <input
              type="checkbox"
              checked={useBundled}
              onChange={(e) => toggleBundled(e.target.checked)}
            />
            <span>Use bundled 5-case OpenSim 4.6 held-out benchmark (zero training overlap)</span>
          </label>
        )}

        {!useBundled && (
          <label className="dropzone" style={{ marginBottom: "1rem" }}>
            <Upload size={18} aria-hidden="true" style={{ color: "var(--accent-primary)" }} />
            <span>Upload labeled JSONL (<code className="mono">prompt</code>, <code className="mono">reference</code>, <code className="mono">artifact_type</code>: osim | python | general_python)</span>
            <input
              type="file"
              accept=".jsonl"
              hidden
              onChange={(e) => handleFileUpload(e.target.files?.[0])}
            />
          </label>
        )}

        {cases.length > 0 && (
          <div style={{ marginBottom: "1rem" }}>
            <div className="banner banner-pass" style={{ marginBottom: "0.6rem" }}>
              <BarChart3 size={17} aria-hidden="true" />
              <div>Validated {cases.length} held-out benchmark cases ready for execution.</div>
            </div>
            <div className="check-item">
              <button
                type="button"
                className="check-trigger"
                aria-expanded={previewOpen}
                onClick={() => setPreviewOpen((p) => !p)}
              >
                <span>Preview loaded benchmark cases ({cases.length})</span>
                {previewOpen ? <ChevronDown size={16} aria-hidden="true" /> : <ChevronRight size={16} aria-hidden="true" />}
              </button>
              {previewOpen && (
                <div className="check-details">
                  <ul>
                    {cases.map((c, idx) => (
                      <li key={`bench-case-${idx}`}>
                        <strong>Case {idx + 1} ({c.artifact_type}):</strong> {c.prompt}
                      </li>
                    ))}
                  </ul>
                </div>
              )}
            </div>
          </div>
        )}

        {adapterAvailable && selectedAdapter ? (
          <label className="checkbox-row">
            <input
              type="checkbox"
              checked={includeFinetuned}
              onChange={(e) => setIncludeFinetuned(e.target.checked)}
            />
            <span>Also evaluate selected Fine-Tuned adapter ({selectedAdapter.label})</span>
          </label>
        ) : (
          <div className="banner banner-info">
            <AlertCircle size={17} aria-hidden="true" />
            <div>No LoRA adapter selected; evaluation will benchmark the Base Model only.</div>
          </div>
        )}

        <button
          type="button"
          className="btn btn-primary"
          disabled={loading || cases.length === 0}
          onClick={handleRunBenchmark}
        >
          {loading ? <Loader2 size={16} className="spin" aria-hidden="true" /> : <Play size={16} aria-hidden="true" />}
          {loading ? "Running benchmark inference…" : "Run Benchmark"}
        </button>
      </div>

      {error && (
        <div className="banner banner-fail" role="alert">
          <AlertCircle size={17} aria-hidden="true" />
          <div>{error}</div>
        </div>
      )}

      {results?.errors.map((err, idx) => (
        <div className="banner banner-fail" key={`eval-err-${idx}`} role="alert">
          <AlertCircle size={17} aria-hidden="true" />
          <div>{err}</div>
        </div>
      ))}

      {results && results.summary.length > 0 && (
        <div>
          <div className="btn-row" style={{ justifyContent: "space-between", marginBottom: "0.75rem" }}>
            <h2 className="section-heading" style={{ margin: 0 }}>
              Benchmark Summary
            </h2>
            <div className="btn-row">
              <button type="button" className="btn btn-sm" onClick={exportCsv}>
                <Download size={14} aria-hidden="true" />
                Export CSV
              </button>
              <button type="button" className="btn btn-sm" onClick={exportJson}>
                <Download size={14} aria-hidden="true" />
                Export JSON
              </button>
            </div>
          </div>

          <div className="table-wrap" style={{ marginBottom: "1rem" }}>
            <table className="tabular">
              <thead>
                <tr>
                  <th>Model</th>
                  <th>Completed</th>
                  <th>Exact-Match</th>
                  <th>XML Pass Rate</th>
                  <th>Python Syntax</th>
                  <th>Mean Latency</th>
                </tr>
              </thead>
              <tbody>
                {results.summary.map((row) => (
                  <tr key={row.model}>
                    <td>
                      <strong>{row.model}</strong>
                    </td>
                    <td>{row.cases}</td>
                    <td>{row.exact_match_pct.toFixed(1)}%</td>
                    <td>{row.xml_pass_pct !== null ? `${row.xml_pass_pct.toFixed(1)}% (${row.xml_cases})` : "N/A"}</td>
                    <td>
                      {row.python_syntax_pct !== null ? `${row.python_syntax_pct.toFixed(1)}% (${row.python_cases})` : "N/A"}
                    </td>
                    <td>{row.mean_latency_s.toFixed(2)} s</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>

          <div className="split-equal" style={{ marginBottom: "1.25rem" }}>
            <MetricBarChart title="Validation & Exact-Match Rates" unit="%" maxValue={100} groups={rateChartGroups} />
            <MetricBarChart title="Mean Inference Latency" unit="s" groups={latencyChartGroups} />
          </div>

          <h2 className="section-heading">Per-Case Details</h2>
          <div className="check-list">
            {results.rows.map((row) => {
              const rowKey = `${row.model}-${row.case}`;
              const open = expandedRow[rowKey] ?? false;
              return (
                <div className="check-item" key={rowKey}>
                  <button
                    type="button"
                    className="check-trigger tabular"
                    aria-expanded={open}
                    onClick={() => setExpandedRow((prev) => ({ ...prev, [rowKey]: !open }))}
                  >
                    <span style={{ display: "inline-flex", alignItems: "center", gap: "0.55rem", flexWrap: "wrap" }}>
                      <span className={`badge badge-${row.exact_match ? "PASS" : "WARN"}`}>
                        {row.exact_match ? "EXACT" : "DIFF"}
                      </span>
                      <strong>{row.model}</strong>
                      <span>· Case {row.case}</span>
                      <span style={{ color: "var(--text-secondary)" }}>({row.artifact_type})</span>
                      <span className="mono">{row.latency_seconds.toFixed(2)}s</span>
                    </span>
                    {open ? <ChevronDown size={16} aria-hidden="true" /> : <ChevronRight size={16} aria-hidden="true" />}
                  </button>
                  {open && (
                    <div className="panel" style={{ border: "none", borderTop: "1px solid var(--border)", borderRadius: 0, boxShadow: "none" }}>
                      <p style={{ marginTop: 0 }}>
                        <strong>Prompt:</strong> {row.prompt}
                      </p>
                      <div className="split-equal">
                        <div>
                          <div className="field-title" style={{ marginBottom: "0.4rem" }}>
                            Reference output
                          </div>
                          <CodeViewer output={row.reference} artifactType={row.artifact_type} downloadName={`ref_case_${row.case}`} />
                        </div>
                        <div>
                          <div className="field-title" style={{ marginBottom: "0.4rem" }}>
                            Generated output
                          </div>
                          <CodeViewer
                            output={row.output}
                            artifactType={row.artifact_type}
                            latencySeconds={row.latency_seconds}
                            repairsUsed={row.repairs_used}
                            initialStatus={row.initial_status}
                            downloadName={`pred_case_${row.case}`}
                          />
                        </div>
                      </div>
                      <ValidationPanel report={row.report} />
                    </div>
                  )}
                </div>
              );
            })}
          </div>
        </div>
      )}
    </div>
  );
}
