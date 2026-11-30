import { useState } from "react";
import { Check, Copy, Download, Wrench } from "lucide-react";
import { downloadTextFile } from "../api";
import type { ArtifactType } from "../types";

interface CodeViewerProps {
  output: string;
  artifactType: ArtifactType;
  modelLabel?: string;
  latencySeconds?: number;
  repairsUsed?: number;
  initialStatus?: string;
  downloadName?: string;
}

export function artifactFileMeta(artifactType: ArtifactType): {
  language: string;
  ext: string;
  mime: string;
} {
  switch (artifactType) {
    case "OpenSim 4.6 .osim model XML":
      return { language: "xml", ext: "osim", mime: "application/xml" };
    case "OpenSim 4.6 Python API script":
    case "General Python code":
      return { language: "python", ext: "py", mime: "text/x-python" };
    default:
      return { language: "text", ext: "txt", mime: "text/plain" };
  }
}

export function CodeViewer({
  output,
  artifactType,
  modelLabel,
  latencySeconds,
  repairsUsed = 0,
  initialStatus,
  downloadName,
}: CodeViewerProps) {
  const [copied, setCopied] = useState(false);
  const meta = artifactFileMeta(artifactType);
  const filename = downloadName ?? `opensim_coder_output.${meta.ext}`;

  async function handleCopy() {
    try {
      await navigator.clipboard.writeText(output);
      setCopied(true);
      window.setTimeout(() => setCopied(false), 1800);
    } catch {
      setCopied(false);
    }
  }

  return (
    <div>
      {(modelLabel || latencySeconds !== undefined || repairsUsed > 0) && (
        <div className="meta-row tabular">
          {modelLabel && <span>{modelLabel}</span>}
          {latencySeconds !== undefined && (
            <span>Latency (load excluded): <strong>{latencySeconds.toFixed(2)} s</strong></span>
          )}
          {repairsUsed > 0 && (
            <span style={{ display: "inline-flex", alignItems: "center", gap: "0.35rem", color: "var(--accent-signal-text)" }}>
              <Wrench size={14} aria-hidden="true" />
              Auto-repair ran {repairsUsed}x (initial: {initialStatus || "—"})
            </span>
          )}
        </div>
      )}

      <div className="code-frame">
        <div className="code-toolbar">
          <span className="mono">{filename} ({meta.language})</span>
          <div className="btn-row">
            <button type="button" className="btn btn-sm" onClick={handleCopy}>
              {copied ? <Check size={14} aria-hidden="true" /> : <Copy size={14} aria-hidden="true" />}
              {copied ? "Copied" : "Copy"}
            </button>
            <button
              type="button"
              className="btn btn-sm"
              onClick={() => downloadTextFile(filename, output, meta.mime)}
            >
              <Download size={14} aria-hidden="true" />
              .{meta.ext}
            </button>
          </div>
        </div>
        <pre className="code-body">
          <code>{output}</code>
        </pre>
      </div>
    </div>
  );
}
