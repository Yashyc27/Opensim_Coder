import { useRef, useState, type FormEvent } from "react";
import { AlertCircle, GitCompare, Loader2 } from "lucide-react";
import { compareModels } from "../api";
import { CodeViewer } from "../components/CodeViewer";
import { HeroBackdrop } from "../components/HeroBackdrop";
import { ValidationPanel } from "../components/ValidationPanel";
import { usePageMotion, useScrollTriggerRefresh } from "../motion/usePageMotion";
import type { AdapterEntry, ArtifactType, CompareResponse } from "../types";

interface ComparePageProps {
  selectedAdapter: AdapterEntry | null;
  adapterAvailable: boolean;
}

type CompareArtifact = Exclude<ArtifactType, "Natural language explanation">;

export function ComparePage({ selectedAdapter, adapterAvailable }: ComparePageProps) {
  const pageRef = useRef<HTMLDivElement>(null);
  const [artifactType, setArtifactType] = useState<CompareArtifact>("OpenSim 4.6 .osim model XML");
  const [task, setTask] = useState("");
  const [context, setContext] = useState("");
  const [reference, setReference] = useState("");
  const [autoRepair, setAutoRepair] = useState(false);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");
  const [data, setData] = useState<CompareResponse | null>(null);

  usePageMotion(pageRef, []);
  useScrollTriggerRefresh([data]);

  async function handleSubmit(event: FormEvent) {
    event.preventDefault();
    if (!selectedAdapter || !task.trim()) {
      setError("Provide a shared task and select a valid LoRA adapter.");
      return;
    }
    setError("");
    setLoading(true);
    try {
      const response = await compareModels({
        artifact_type: artifactType,
        task: task.trim(),
        context: context.trim(),
        reference: reference.trim(),
        adapter_path: selectedAdapter.path,
        auto_repair: autoRepair,
      });
      setData(response);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Model comparison failed.");
    } finally {
      setLoading(false);
    }
  }

  return (
    <div ref={pageRef}>
      <header className="apple-hero-subpage">
        <HeroBackdrop />
        <div>
          <h1 data-gsap="hero">Model Comparison</h1>
          <p data-gsap="hero">
            Run one identical prompt through the Base Qwen2.5-Coder-3B model and your selected LoRA adapter to measure
            schema compliance, exact match, and latency side by side.
          </p>
        </div>
      </header>

      {(!adapterAvailable || !selectedAdapter) && (
        <div className="banner banner-warn" role="alert" data-gsap="reveal">
          <AlertCircle size={17} aria-hidden="true" />
          <div>
            No complete LoRA adapter is currently selected. Import an adapter .zip archive in Settings (or switch to
            Fine-Tuned Model in the top bar) to compare against Base Model.
          </div>
        </div>
      )}

      <form className="panel" onSubmit={handleSubmit} style={{ marginBottom: "1.25rem" }} data-gsap="reveal">
        <div className="split-equal">
          <div className="field">
            <label htmlFor="compare-artifact">Artifact type</label>
            <select
              id="compare-artifact"
              className="control"
              value={artifactType}
              onChange={(e) => setArtifactType(e.target.value as CompareArtifact)}
            >
              <option value="OpenSim 4.6 .osim model XML">OpenSim 4.6 .osim model XML</option>
              <option value="OpenSim 4.6 Python API script">OpenSim 4.6 Python API script</option>
              <option value="General Python code">General Python code</option>
            </select>
          </div>

          <div className="field" style={{ justifyContent: "flex-end" }}>
            <label className="checkbox-row" style={{ marginBottom: 0 }}>
              <input
                type="checkbox"
                checked={autoRepair}
                onChange={(e) => setAutoRepair(e.target.checked)}
              />
              <span>Enable static-feedback repair pass during comparison</span>
            </label>
          </div>
        </div>

        <div className="field">
          <label htmlFor="compare-task">Shared natural-language specification</label>
          <textarea
            id="compare-task"
            className="control"
            rows={5}
            maxLength={12000}
            value={task}
            onChange={(e) => setTask(e.target.value)}
            placeholder="Describe the exact OpenSim 4.6 model or script for both models to generate."
          />
        </div>

        <div className="split-equal">
          <div className="field">
            <label htmlFor="compare-context">Shared context (optional)</label>
            <textarea
              id="compare-context"
              className="control mono-control"
              rows={4}
              value={context}
              onChange={(e) => setContext(e.target.value)}
            />
          </div>
          <div className="field">
            <label htmlFor="compare-ref">Expected reference output (optional; enables exact-match)</label>
            <textarea
              id="compare-ref"
              className="control mono-control"
              rows={4}
              value={reference}
              onChange={(e) => setReference(e.target.value)}
            />
          </div>
        </div>

        <button
          type="submit"
          className="btn btn-primary"
          disabled={loading || !adapterAvailable || !selectedAdapter}
        >
          {loading ? <Loader2 size={16} className="spin" aria-hidden="true" /> : <GitCompare size={16} aria-hidden="true" />}
          {loading ? "Running sequential inference…" : "Run Both Models"}
        </button>
      </form>

      {error && (
        <div className="banner banner-fail" role="alert">
          <AlertCircle size={17} aria-hidden="true" />
          <div>{error}</div>
        </div>
      )}

      {data?.errors.map((msg, i) => (
        <div className="banner banner-fail" key={`cmp-err-${i}`} role="alert">
          <AlertCircle size={17} aria-hidden="true" />
          <div>{msg}</div>
        </div>
      ))}

      {data && data.runs.length > 0 && (
        <div>
          {data.latency_delta_seconds !== null && (
            <div className="banner banner-info tabular">
              <GitCompare size={17} aria-hidden="true" />
              <div>
                Measured latency delta (Fine-Tuned minus Base, load excluded):{" "}
                <strong>
                  {data.latency_delta_seconds >= 0 ? "+" : ""}
                  {data.latency_delta_seconds.toFixed(2)} s
                </strong>
                . Exact match uses whitespace-normalized string equality.
              </div>
            </div>
          )}

          <div className="split-equal">
            {data.runs.map((run) => (
              <div className="panel" key={run.label}>
                <div
                  style={{
                    display: "flex",
                    alignItems: "center",
                    justifyContent: "space-between",
                    gap: "0.75rem",
                    marginBottom: "0.75rem",
                  }}
                >
                  <h2 style={{ margin: 0, fontSize: "1.12rem" }}>{run.label}</h2>
                  {run.exact_match !== null && (
                    <span className={`badge badge-${run.exact_match ? "PASS" : "WARN"}`}>
                      {run.exact_match ? "EXACT MATCH" : "MISMATCH"}
                    </span>
                  )}
                </div>

                <CodeViewer
                  output={run.output}
                  artifactType={data.artifact_type}
                  modelLabel={run.model_label}
                  latencySeconds={run.latency_seconds}
                  repairsUsed={run.repairs_used}
                  initialStatus={run.initial_status}
                  downloadName={run.label.toLowerCase().replace(/\s+/g, "_")}
                />
                <ValidationPanel report={run.report} />
              </div>
            ))}
          </div>
        </div>
      )}
    </div>
  );
}
