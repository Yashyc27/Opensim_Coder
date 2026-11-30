import { useRef, useState, type FormEvent } from "react";
import { AlertCircle, CheckCircle2, Loader2, Save, Sparkles, Upload } from "lucide-react";
import {
  fetchBundledTraining,
  importAdapterArchive,
  runTraining,
  saveSettings,
  validateTrainingFile,
} from "../api";
import { HeroBackdrop } from "../components/HeroBackdrop";
import { usePageMotion, useScrollTriggerRefresh } from "../motion/usePageMotion";
import type { OverviewResponse } from "../types";

interface SettingsPageProps {
  overview: OverviewResponse;
  onRefreshOverview: () => Promise<void>;
}

export function SettingsPage({ overview, onRefreshOverview }: SettingsPageProps) {
  const pageRef = useRef<HTMLDivElement>(null);
  const [cacheDir, setCacheDir] = useState(overview.settings.model_cache_dir);
  const [searchPathsText, setSearchPathsText] = useState(overview.settings.adapter_search_paths.join("\n"));
  const [maxTokens, setMaxTokens] = useState(overview.settings.max_new_tokens);
  const [temperature, setTemperature] = useState(overview.settings.temperature);
  const [use4Bit, setUse4Bit] = useState(overview.settings.use_4bit);
  const [saving, setSaving] = useState(false);
  const [saveMessage, setSaveMessage] = useState("");
  const [saveError, setSaveError] = useState("");

  // Colab Adapter import
  const [zipImporting, setZipImporting] = useState(false);
  const [zipMessage, setZipMessage] = useState("");
  const [zipError, setZipError] = useState("");

  // QLoRA fine-tuning
  const [useBundledTrain, setUseBundledTrain] = useState(false);
  const [customTrainJsonl, setCustomTrainJsonl] = useState("");
  const [trainSummary, setTrainSummary] = useState<{ count: number; sample: unknown; notes: string[] } | null>(null);
  const [trainError, setTrainError] = useState("");
  const [epochs, setEpochs] = useState(1);
  const [learningRate, setLearningRate] = useState(2e-4);
  const [maxLength, setMaxLength] = useState(1024);
  const [training, setTraining] = useState(false);
  const [trainOutput, setTrainOutput] = useState<{ adapter_dir: string; metrics: Record<string, number> } | null>(null);

  usePageMotion(pageRef, []);
  useScrollTriggerRefresh([trainSummary, trainOutput, overview.adapters.length]);

  async function handleSaveSettings(event: FormEvent) {
    event.preventDefault();
    setSaving(true);
    setSaveError("");
    setSaveMessage("");
    try {
      await saveSettings({
        model_cache_dir: cacheDir.trim(),
        adapter_search_paths: searchPathsText
          .split(/\r?\n/)
          .map((s) => s.trim())
          .filter(Boolean),
        max_new_tokens: maxTokens,
        temperature,
        use_4bit: use4Bit,
      });
      await onRefreshOverview();
      setSaveMessage("Settings saved and model session cache refreshed.");
    } catch (err) {
      setSaveError(err instanceof Error ? err.message : "Could not save settings.");
    } finally {
      setSaving(false);
    }
  }

  async function handleZipUpload(file: File | undefined) {
    if (!file) return;
    setZipImporting(true);
    setZipError("");
    setZipMessage("");
    try {
      const res = await importAdapterArchive(file);
      await onRefreshOverview();
      setZipMessage(`Imported adapter '${res.name}' to ${res.path}. Select Fine-Tuned in the top bar to activate it.`);
    } catch (err) {
      setZipError(err instanceof Error ? err.message : "Adapter import failed.");
    } finally {
      setZipImporting(false);
    }
  }

  async function toggleBundledTrain(checked: boolean) {
    setUseBundledTrain(checked);
    setTrainError("");
    if (!checked) {
      setTrainSummary(null);
      return;
    }
    try {
      const info = await fetchBundledTraining();
      setTrainSummary(info);
    } catch (err) {
      setTrainError(err instanceof Error ? err.message : "Could not load starter training dataset.");
    }
  }

  async function handleTrainFile(file: File | undefined) {
    if (!file) return;
    setUseBundledTrain(false);
    setTrainError("");
    try {
      const info = await validateTrainingFile(file);
      setCustomTrainJsonl(info.raw_jsonl);
      setTrainSummary({ count: info.count, sample: info.sample, notes: info.notes });
    } catch (err) {
      setTrainSummary(null);
      setTrainError(err instanceof Error ? err.message : "Invalid training JSONL.");
    }
  }

  async function handleTrainSubmit(event: FormEvent) {
    event.preventDefault();
    setTraining(true);
    setTrainError("");
    setTrainOutput(null);
    try {
      const res = await runTraining({
        use_bundled: useBundledTrain,
        training_jsonl: useBundledTrain ? undefined : customTrainJsonl,
        epochs,
        learning_rate: learningRate,
        max_length: maxLength,
      });
      setTrainOutput(res);
      await onRefreshOverview();
    } catch (err) {
      setTrainError(err instanceof Error ? err.message : "QLoRA training failed.");
    } finally {
      setTraining(false);
    }
  }

  return (
    <div ref={pageRef}>
      <header className="apple-hero-subpage">
        <HeroBackdrop />
        <div>
          <h1 data-gsap="hero">Settings &amp; QLoRA Adapters</h1>
          <p data-gsap="hero">
            Configure Hugging Face model cache paths, default decoding settings, import Colab-trained LoRA archives, or
            launch local 4-bit QLoRA fine-tuning on CUDA hardware.
          </p>
        </div>
      </header>

      <div className="split-equal" style={{ marginBottom: "1.5rem" }}>
        <form className="panel" onSubmit={handleSaveSettings} data-gsap="reveal">
          <h2 style={{ marginTop: 0, fontSize: "1.12rem" }}>Runtime &amp; Decoding Preferences</h2>

          {saveMessage && (
            <div className="banner banner-pass" role="status">
              <CheckCircle2 size={16} aria-hidden="true" />
              <div>{saveMessage}</div>
            </div>
          )}
          {saveError && (
            <div className="banner banner-fail" role="alert">
              <AlertCircle size={16} aria-hidden="true" />
              <div>{saveError}</div>
            </div>
          )}

          <div className="field">
            <label htmlFor="cache-dir">Hugging Face cache path</label>
            <input
              id="cache-dir"
              className="control mono"
              value={cacheDir}
              onChange={(e) => setCacheDir(e.target.value)}
            />
          </div>

          <div className="field">
            <label htmlFor="adapter-paths">Adapter search directories (one per line)</label>
            <textarea
              id="adapter-paths"
              className="control mono-control"
              rows={4}
              value={searchPathsText}
              onChange={(e) => setSearchPathsText(e.target.value)}
            />
          </div>

          <div className="split-equal">
            <div className="field">
              <label htmlFor="max-tokens">Max generated tokens ({maxTokens})</label>
              <input
                id="max-tokens"
                type="range"
                min={32}
                max={2048}
                step={32}
                value={maxTokens}
                onChange={(e) => setMaxTokens(Number(e.target.value))}
              />
            </div>

            <div className="field">
              <label htmlFor="temperature">Temperature ({temperature.toFixed(2)})</label>
              <input
                id="temperature"
                type="range"
                min={0}
                max={1}
                step={0.05}
                value={temperature}
                onChange={(e) => setTemperature(Number(e.target.value))}
              />
            </div>
          </div>

          <label className="checkbox-row">
            <input type="checkbox" checked={use4Bit} onChange={(e) => setUse4Bit(e.target.checked)} />
            <span>Enable 4-bit NF4 loading when CUDA and bitsandbytes are available</span>
          </label>

          <button type="submit" className="btn btn-primary" disabled={saving}>
            {saving ? <Loader2 size={15} className="spin" aria-hidden="true" /> : <Save size={15} aria-hidden="true" />}
            {saving ? "Saving…" : "Save Settings"}
          </button>
        </form>

        <div className="panel" data-gsap="reveal">
          <h2 style={{ marginTop: 0, fontSize: "1.12rem" }}>Import Colab LoRA Adapter (.zip)</h2>
          <p style={{ color: "var(--text-secondary)", fontSize: "0.9rem" }}>
            Upload a zipped PEFT LoRA adapter exported from <code className="mono">OpenSim_Coder_Colab.ipynb</code> to
            verify weights and extract safely under <code className="mono">models/adapters/</code> (Zip-Slip &amp; 250 MB
            size checks enforced server-side).
          </p>

          <label className="dropzone" style={{ marginBottom: "1rem" }}>
            {zipImporting ? (
              <Loader2 size={20} className="spin" aria-hidden="true" style={{ color: "var(--accent-primary)" }} />
            ) : (
              <Upload size={20} aria-hidden="true" style={{ color: "var(--accent-primary)" }} />
            )}
            <span>{zipImporting ? "Validating and extracting archive…" : "Select LoRA adapter archive (.zip)"}</span>
            <input
              type="file"
              accept=".zip"
              hidden
              disabled={zipImporting}
              onChange={(e) => handleZipUpload(e.target.files?.[0])}
            />
          </label>

          {zipMessage && (
            <div className="banner banner-pass" role="status">
              <CheckCircle2 size={16} aria-hidden="true" />
              <div>{zipMessage}</div>
            </div>
          )}
          {zipError && (
            <div className="banner banner-fail" role="alert">
              <AlertCircle size={16} aria-hidden="true" />
              <div>{zipError}</div>
            </div>
          )}

          <div className="field-title" style={{ marginBottom: "0.5rem" }}>
            Discovered Adapters ({overview.adapters.length})
          </div>
          {overview.adapters.length === 0 ? (
            <div className="muted-note">No LoRA adapters discovered yet in configured search directories.</div>
          ) : (
            <div className="table-wrap" style={{ boxShadow: "none" }}>
              <table>
                <thead>
                  <tr>
                    <th>Adapter</th>
                    <th>Path</th>
                  </tr>
                </thead>
                <tbody>
                  {overview.adapters.map((a) => (
                    <tr key={a.path}>
                      <td>
                        <strong>{a.name}</strong>
                      </td>
                      <td className="mono" style={{ fontSize: "0.78rem" }}>
                        {a.label}
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          )}
        </div>
      </div>

      <form className="panel" onSubmit={handleTrainSubmit} data-gsap="reveal">
        <h2 style={{ marginTop: 0, fontSize: "1.12rem" }}>Local 4-Bit QLoRA Fine-Tuning</h2>
        {!overview.hardware.qlora_available && (
          <div className="banner banner-warn">
            <AlertCircle size={17} aria-hidden="true" />
            <div>
              {overview.hardware.cuda_available
                ? "CUDA GPU detected, but bitsandbytes is unavailable. Fix bitsandbytes to train locally."
                : "No local CUDA GPU detected. Dataset validation works here, while QLoRA training requires CUDA (or run OpenSim_Coder_Colab.ipynb on Google Colab Free Tier T4 GPU and import the .zip above)."}
            </div>
          </div>
        )}

        <div className="split-workbench">
          <div>
            {overview.bundled_datasets.train_available && (
              <label className="checkbox-row">
                <input
                  type="checkbox"
                  checked={useBundledTrain}
                  onChange={(e) => toggleBundledTrain(e.target.checked)}
                />
                <span>Use bundled 50-example OpenSim 4.6 training dataset</span>
              </label>
            )}

            {!useBundledTrain && (
              <label className="dropzone" style={{ marginBottom: "1rem" }}>
                <Upload size={18} aria-hidden="true" style={{ color: "var(--accent-primary)" }} />
                <span>Upload training examples (.jsonl with instruction/output or messages[])</span>
                <input
                  type="file"
                  accept=".jsonl"
                  hidden
                  onChange={(e) => handleTrainFile(e.target.files?.[0])}
                />
              </label>
            )}

            {trainError && (
              <div className="banner banner-fail" role="alert">
                <AlertCircle size={16} aria-hidden="true" />
                <div>{trainError}</div>
              </div>
            )}

            {trainSummary && (
              <div style={{ marginBottom: "1rem" }}>
                <div className="banner banner-pass">
                  <CheckCircle2 size={16} aria-hidden="true" />
                  <div>Validated {trainSummary.count} training conversations.</div>
                </div>
                <pre className="code-body wrap-code" style={{ maxHeight: 190, border: "1px solid var(--border)", borderRadius: 10 }}>
                  <code>{JSON.stringify(trainSummary.sample, null, 2)}</code>
                </pre>
              </div>
            )}
          </div>

          <div>
            <div className="field">
              <label htmlFor="epochs-select">Epochs</label>
              <select
                id="epochs-select"
                className="control"
                value={epochs}
                onChange={(e) => setEpochs(Number(e.target.value))}
              >
                {[1, 2, 3, 4, 5].map((n) => (
                  <option key={n} value={n}>
                    {n}
                  </option>
                ))}
              </select>
            </div>

            <div className="field">
              <label htmlFor="lr-select">Learning rate</label>
              <select
                id="lr-select"
                className="control"
                value={learningRate}
                onChange={(e) => setLearningRate(Number(e.target.value))}
              >
                <option value={1e-4}>1e-4</option>
                <option value={2e-4}>2e-4</option>
                <option value={5e-4}>5e-4</option>
              </select>
            </div>

            <div className="field">
              <label htmlFor="seqlen-select">Max sequence length (tokens)</label>
              <select
                id="seqlen-select"
                className="control"
                value={maxLength}
                onChange={(e) => setMaxLength(Number(e.target.value))}
              >
                {[512, 768, 1024, 1536, 2048].map((len) => (
                  <option key={len} value={len}>
                    {len}
                  </option>
                ))}
              </select>
            </div>

            <button
              type="submit"
              className="btn btn-primary btn-block"
              disabled={training || !overview.hardware.qlora_available || !trainSummary}
            >
              {training ? <Loader2 size={16} className="spin" aria-hidden="true" /> : <Sparkles size={16} aria-hidden="true" />}
              {training ? "Fine-tuning QLoRA adapter…" : "Start QLoRA Training"}
            </button>
          </div>
        </div>

        {trainOutput && (
          <div className="banner banner-pass" style={{ marginTop: "1rem" }}>
            <CheckCircle2 size={17} aria-hidden="true" />
            <div>
              Adapter saved to <code className="mono">{trainOutput.adapter_dir}</code>. Metrics:{" "}
              <code className="mono">{JSON.stringify(trainOutput.metrics)}</code>
            </div>
          </div>
        )}
      </form>
    </div>
  );
}
