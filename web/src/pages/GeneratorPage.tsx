import { useRef, useState, type FormEvent } from "react";
import { AlertCircle, CheckCircle2, ChevronDown, ChevronRight, FileCode2, Loader2, Play, ShieldCheck, Upload } from "lucide-react";
import { generateArtifact, validateXmlText } from "../api";
import { CodeViewer } from "../components/CodeViewer";
import { HeroBackdrop } from "../components/HeroBackdrop";
import { ValidationPanel } from "../components/ValidationPanel";
import { usePageMotion, useScrollTriggerRefresh } from "../motion/usePageMotion";
import type {
  AdapterEntry,
  ArtifactType,
  GenerateResponse,
  OverviewResponse,
  XmlValidateResponse,
} from "../types";

interface GeneratorPageProps {
  mode: "xml" | "python";
  overview: OverviewResponse;
  modelMode: "Base Model" | "Fine-Tuned Model";
  selectedAdapter: AdapterEntry | null;
}

export function GeneratorPage({ mode, overview, modelMode, selectedAdapter }: GeneratorPageProps) {
  const pageRef = useRef<HTMLDivElement>(null);
  const isXml = mode === "xml";
  const [scriptType, setScriptType] = useState<ArtifactType>("OpenSim 4.6 Python API script");
  const artifactType: ArtifactType = isXml ? "OpenSim 4.6 .osim model XML" : scriptType;

  const presetKeys = Object.keys(overview.example_prompts).filter((key) =>
    isXml ? key.startsWith("Model XML") : key.startsWith("Python API")
  );

  const [selectedPreset, setSelectedPreset] = useState("");
  const [task, setTask] = useState("");
  const [context, setContext] = useState("");
  const [autoRepair, setAutoRepair] = useState(true);
  const [loading, setLoading] = useState(false);
  const [genError, setGenError] = useState("");
  const [result, setResult] = useState<GenerateResponse | null>(null);

  // Standalone XML + XSD Inspector state
  const [inspectorOpen, setInspectorOpen] = useState(false);
  const [xmlText, setXmlText] = useState("");
  const [xsdText, setXsdText] = useState("");
  const [inspectLoading, setInspectLoading] = useState(false);
  const [inspectError, setInspectError] = useState("");
  const [inspectResult, setInspectResult] = useState<XmlValidateResponse | null>(null);

  usePageMotion(pageRef, [mode]);
  useScrollTriggerRefresh([result, inspectorOpen, inspectResult]);

  const missingAdapter = modelMode === "Fine-Tuned Model" && !selectedAdapter;

  function handlePresetChange(key: string) {
    setSelectedPreset(key);
    if (key && overview.example_prompts[key]) {
      setTask(overview.example_prompts[key]);
    }
  }

  async function handleGenerate(event: FormEvent) {
    event.preventDefault();
    if (!task.trim()) {
      setGenError("Enter a natural-language task specification before generating.");
      return;
    }
    setGenError("");
    setLoading(true);
    try {
      const response = await generateArtifact({
        artifact_type: artifactType,
        task: task.trim(),
        context: context.trim(),
        adapter_path: modelMode === "Fine-Tuned Model" ? selectedAdapter?.path ?? "" : "",
        auto_repair: autoRepair,
      });
      setResult(response);
    } catch (err) {
      setGenError(err instanceof Error ? err.message : "Generation request failed.");
    } finally {
      setLoading(false);
    }
  }

  async function handleXmlFileChange(file: File | undefined, target: "xml" | "xsd") {
    if (!file) return;
    try {
      const content = await file.text();
      if (target === "xml") {
        setXmlText(content);
      } else {
        setXsdText(content);
      }
      setInspectError("");
    } catch {
      setInspectError(`Could not read ${file.name} as UTF-8 text.`);
    }
  }

  async function handleInspectXml() {
    if (!xmlText.trim()) return;
    setInspectError("");
    setInspectLoading(true);
    try {
      const data = await validateXmlText(xmlText, xsdText);
      setInspectResult(data);
    } catch (err) {
      setInspectError(err instanceof Error ? err.message : "XML validation failed.");
    } finally {
      setInspectLoading(false);
    }
  }

  return (
    <div ref={pageRef}>
      <header className="apple-hero-subpage">
        <HeroBackdrop />
        <div>
          <h1 data-gsap="hero">{isXml ? "OpenSim XML Studio" : "OpenSim Python Studio"}</h1>
          <p data-gsap="hero">
            {isXml
              ? "Generate OpenSim 4.6 .osim XML documents with hardened lxml structure, muscle path, and radian unit checks."
              : "Generate OpenSim 4.6 Python API scripts for IK, FD, or analysis with static AST and API call verification."}
          </p>
        </div>
      </header>

      {missingAdapter && (
        <div className="banner banner-warn" role="alert" data-gsap="reveal">
          <AlertCircle size={17} aria-hidden="true" />
          <div>
            Fine-Tuned Model is selected, but no local LoRA adapter was found. Import a Colab adapter .zip in Settings or
            switch to Base Model in the top bar.
          </div>
        </div>
      )}

      {!overview.hardware.cuda_available && (
        <div className="banner banner-info" data-gsap="reveal">
          <AlertCircle size={17} aria-hidden="true" />
          <div>
            Running on CPU ({overview.hardware.device_name}). Live 3B token generation will be slower than GPU; static XML
            inspection and benchmark review remain instantaneous.
          </div>
        </div>
      )}

      <div className="split-workbench">
        <form className="panel" onSubmit={handleGenerate} data-gsap="reveal">
          {!isXml && (
            <div className="field">
              <label htmlFor="script-type-select">Target script type</label>
              <select
                id="script-type-select"
                className="control"
                value={scriptType}
                onChange={(e) => setScriptType(e.target.value as ArtifactType)}
              >
                <option value="OpenSim 4.6 Python API script">OpenSim 4.6 Python API script</option>
                <option value="General Python code">General Python code</option>
              </select>
            </div>
          )}

          <div className="field">
            <label htmlFor="preset-select">Biomechanics preset prompt</label>
            <select
              id="preset-select"
              className="control"
              value={selectedPreset}
              onChange={(e) => handlePresetChange(e.target.value)}
            >
              <option value="">Choose an example template…</option>
              {presetKeys.map((key) => (
                <option key={key} value={key}>
                  {key}
                </option>
              ))}
            </select>
          </div>

          <div className="field">
            <label htmlFor="task-input">OpenSim task specification</label>
            <textarea
              id="task-input"
              className="control"
              rows={7}
              maxLength={12000}
              value={task}
              onChange={(e) => setTask(e.target.value)}
              placeholder="Specify anatomical bodies, frame sockets, coordinate ranges (radians), muscle parameters, or trajectory/model paths..."
            />
          </div>

          <div className="field">
            <label htmlFor="context-input">Supporting XML, Python snippet, or error trace (optional)</label>
            <textarea
              id="context-input"
              className="control mono-control"
              rows={5}
              maxLength={50000}
              value={context}
              onChange={(e) => setContext(e.target.value)}
              placeholder="Paste only the snippets relevant to this generation."
            />
          </div>

          <label className="checkbox-row">
            <input
              type="checkbox"
              checked={autoRepair}
              onChange={(e) => setAutoRepair(e.target.checked)}
            />
            <span>Auto-repair once if static validation detects errors or schema warnings</span>
          </label>

          <div className="meta-row tabular" style={{ marginBottom: "0.75rem" }}>
            <span>Max tokens: {overview.settings.max_new_tokens}</span>
            <span>Temperature: {overview.settings.temperature.toFixed(2)}</span>
          </div>

          <button
            type="submit"
            className="btn btn-primary btn-block"
            disabled={loading || missingAdapter}
          >
            {loading ? <Loader2 size={16} className="spin" aria-hidden="true" /> : <Play size={16} aria-hidden="true" />}
            {loading
              ? "Running Hugging Face inference…"
              : `Generate with ${modelMode === "Fine-Tuned Model" ? "Fine-Tuned Model" : "Base Model"}`}
          </button>
        </form>

        <div className="panel" data-gsap="reveal">
          {genError && (
            <div className="banner banner-fail" role="alert">
              <AlertCircle size={17} aria-hidden="true" />
              <div>{genError}</div>
            </div>
          )}

          {loading ? (
            <div aria-busy="true" aria-label="Generating artifact">
              <div className="skeleton" style={{ width: "45%", marginBottom: "0.85rem" }} />
              <div className="skeleton" style={{ height: 220, marginBottom: "0.85rem" }} />
              <div className="skeleton" style={{ width: "70%" }} />
            </div>
          ) : result ? (
            <>
              <CodeViewer
                output={result.output}
                artifactType={result.artifact_type}
                modelLabel={result.model_label}
                latencySeconds={result.latency_seconds}
                repairsUsed={result.repairs_used}
                initialStatus={result.initial_status}
              />
              <ValidationPanel report={result.report} />
            </>
          ) : (
            <div className="empty-state">
              <FileCode2 size={28} aria-hidden="true" style={{ color: "var(--accent-primary)" }} />
              <h3>Ready for generation</h3>
              <p>
                Outputs run through local Hugging Face inference and receive deterministic{" "}
                {isXml ? "lxml + biomechanics unit checks" : "ast.parse + OpenSim 4.6 API checks"} automatically.
              </p>
            </div>
          )}
        </div>
      </div>

      {isXml && (
        <section style={{ marginTop: "1.5rem" }} data-gsap="reveal">
          <div className="check-item">
            <button
              type="button"
              className="check-trigger"
              aria-expanded={inspectorOpen}
              onClick={() => setInspectorOpen((prev) => !prev)}
            >
              <span style={{ display: "inline-flex", alignItems: "center", gap: "0.55rem", fontSize: "0.95rem", fontWeight: 600 }}>
                <ShieldCheck size={17} aria-hidden="true" style={{ color: "var(--accent-signal-text)" }} />
                Inspect &amp; Validate Existing .osim / XML File (Hardened lxml + Optional XSD)
              </span>
              {inspectorOpen ? <ChevronDown size={17} aria-hidden="true" /> : <ChevronRight size={17} aria-hidden="true" />}
            </button>

            {inspectorOpen && (
              <div className="panel" style={{ border: "none", borderTop: "1px solid var(--border)", borderRadius: 0, boxShadow: "none" }}>
                <div className="split-equal" style={{ marginBottom: "0.9rem" }}>
                  <label className="dropzone">
                    <Upload size={18} aria-hidden="true" style={{ color: "var(--accent-signal-text)" }} />
                    <span>Load .osim or .xml model file</span>
                    <input
                      type="file"
                      accept=".osim,.xml"
                      hidden
                      onChange={(e) => handleXmlFileChange(e.target.files?.[0], "xml")}
                    />
                  </label>
                  <label className="dropzone">
                    <Upload size={18} aria-hidden="true" style={{ color: "var(--accent-primary)" }} />
                    <span>Optional XML Schema (.xsd)</span>
                    <input
                      type="file"
                      accept=".xsd,.xml"
                      hidden
                      onChange={(e) => handleXmlFileChange(e.target.files?.[0], "xsd")}
                    />
                  </label>
                </div>

                <div className="field">
                  <label htmlFor="inspect-xml-textarea">XML / .osim source</label>
                  <textarea
                    id="inspect-xml-textarea"
                    className="control mono-control"
                    rows={10}
                    value={xmlText}
                    onChange={(e) => setXmlText(e.target.value)}
                    placeholder="Upload a file above or paste OpenSim XML here to check XXE-hardened parsing, structure, muscle paths, and radian ranges."
                  />
                </div>

                <div className="btn-row" style={{ marginBottom: "1rem" }}>
                  <button
                    type="button"
                    className="btn btn-primary"
                    disabled={inspectLoading || !xmlText.trim()}
                    onClick={handleInspectXml}
                  >
                    {inspectLoading ? <Loader2 size={15} className="spin" aria-hidden="true" /> : <CheckCircle2 size={15} aria-hidden="true" />}
                    {inspectLoading ? "Validating…" : "Validate XML"}
                  </button>
                  {xsdText.trim() && (
                    <span className="badge badge-INFO">XSD loaded ({xsdText.length} chars)</span>
                  )}
                </div>

                {inspectError && (
                  <div className="banner banner-fail" role="alert">
                    <AlertCircle size={17} aria-hidden="true" />
                    <div>{inspectError}</div>
                  </div>
                )}

                {inspectResult && (
                  <div>
                    <div className="stat-strip tabular" style={{ marginBottom: "1rem" }}>
                      <div className="stat-cell">
                        <div className="stat-label">Well-Formed</div>
                        <div className="stat-value">{inspectResult.result.well_formed ? "Yes" : "No"}</div>
                      </div>
                      <div className="stat-cell">
                        <div className="stat-label">XSD Schema</div>
                        <div className="stat-value">
                          {inspectResult.result.schema_valid === null
                            ? "Not supplied"
                            : inspectResult.result.schema_valid
                              ? "Valid"
                              : "Invalid"}
                        </div>
                      </div>
                      <div className="stat-cell">
                        <div className="stat-label">Root Element</div>
                        <div className="stat-value mono">{inspectResult.result.root_element || "—"}</div>
                      </div>
                      <div className="stat-cell">
                        <div className="stat-label">XML Elements</div>
                        <div className="stat-value">{inspectResult.result.element_count}</div>
                      </div>
                    </div>

                    {inspectResult.result.errors.map((err, i) => (
                      <div className="banner banner-fail" key={`xml-err-${i}`}>
                        <AlertCircle size={16} aria-hidden="true" />
                        <div>{err}</div>
                      </div>
                    ))}
                    {inspectResult.result.warnings.map((warn, i) => (
                      <div className="banner banner-warn" key={`xml-warn-${i}`}>
                        <AlertCircle size={16} aria-hidden="true" />
                        <div>{warn}</div>
                      </div>
                    ))}

                    {inspectResult.opensim_report && (
                      <ValidationPanel report={inspectResult.opensim_report} />
                    )}
                  </div>
                )}
              </div>
            )}
          </div>
        </section>
      )}
    </div>
  );
}
