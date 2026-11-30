import { useState } from "react";
import { AlertCircle, AlertTriangle, CheckCircle2, ChevronDown, ChevronRight, Info } from "lucide-react";
import type { CheckStatus, ValidationReport } from "../types";

interface ValidationPanelProps {
  report: ValidationReport | null;
  error?: string | null;
}

function StatusIcon({ status }: { status: CheckStatus }) {
  switch (status) {
    case "PASS":
      return <CheckCircle2 size={16} aria-hidden="true" style={{ color: "var(--status-pass)" }} />;
    case "WARN":
      return <AlertTriangle size={16} aria-hidden="true" style={{ color: "var(--status-warn)" }} />;
    case "FAIL":
      return <AlertCircle size={16} aria-hidden="true" style={{ color: "var(--status-fail)" }} />;
    default:
      return <Info size={16} aria-hidden="true" style={{ color: "var(--status-info)" }} />;
  }
}

export function ValidationPanel({ report, error }: ValidationPanelProps) {
  const [openChecks, setOpenChecks] = useState<Record<string, boolean>>({});

  if (error) {
    return (
      <div className="banner banner-fail" role="alert">
        <AlertCircle size={17} aria-hidden="true" />
        <div>Validation could not complete: {error}. Output is not validated.</div>
      </div>
    );
  }

  if (!report) {
    return (
      <div className="banner banner-info">
        <Info size={17} aria-hidden="true" />
        <div>No automated validation applies to this output type.</div>
      </div>
    );
  }

  const bannerClass =
    report.status === "FAIL"
      ? "banner-fail"
      : report.status === "WARN"
        ? "banner-warn"
        : "banner-pass";

  const bannerText =
    report.status === "FAIL"
      ? "FAIL — one or more applicable static checks failed. Review errors below before using this output."
      : report.status === "WARN"
        ? "WARNING — review the findings below. Output is not confirmed fully valid."
        : "PASS — all applicable static checks passed. This does not replace OpenSim runtime simulation.";

  return (
    <section aria-label="Automated validation">
      <div className="meta-row" style={{ marginBottom: "0.55rem" }}>
        <strong>Automated validation</strong>
        <span>Checks for: {report.artifact_type}</span>
      </div>
      <div className={`banner ${bannerClass}`} role="status">
        <StatusIcon status={report.status} />
        <div>{bannerText}</div>
      </div>
      <div className="check-list">
        {report.checks.map((check) => {
          const defaultOpen = check.status === "FAIL" || check.status === "WARN";
          const expanded = openChecks[check.name] ?? defaultOpen;
          return (
            <div className="check-item" key={check.name}>
              <button
                type="button"
                className="check-trigger"
                aria-expanded={expanded}
                onClick={() =>
                  setOpenChecks((prev) => ({ ...prev, [check.name]: !expanded }))
                }
              >
                <span style={{ display: "inline-flex", alignItems: "center", gap: "0.55rem" }}>
                  <StatusIcon status={check.status} />
                  <span className={`badge badge-${check.status}`}>{check.status}</span>
                  <span>{check.name}</span>
                </span>
                {expanded ? (
                  <ChevronDown size={16} aria-hidden="true" />
                ) : (
                  <ChevronRight size={16} aria-hidden="true" />
                )}
              </button>
              {expanded && (
                <div className="check-details">
                  <ul>
                    {check.details.map((detail, idx) => (
                      <li key={`${check.name}-${idx}`}>{detail}</li>
                    ))}
                  </ul>
                </div>
              )}
            </div>
          );
        })}
      </div>
    </section>
  );
}
