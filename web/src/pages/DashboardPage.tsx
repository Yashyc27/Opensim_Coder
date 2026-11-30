import { useRef } from "react";
import {
  ArrowRight,
  Code2,
  Cpu,
  ExternalLink,
  FileCode2,
  GitCompare,
  Layers,
  PowerOff,
  Settings,
  ShieldAlert,
  SlidersHorizontal,
} from "lucide-react";
import { HeroBackdrop } from "../components/HeroBackdrop";
import { MetricBarChart } from "../components/MetricBarChart";
import { usePageMotion } from "../motion/usePageMotion";
import type { AdapterEntry, OverviewResponse } from "../types";

export type RouteId = "/" | "/xml" | "/python" | "/compare" | "/evaluation" | "/settings";

interface DashboardPageProps {
  overview: OverviewResponse;
  modelMode: "Base Model" | "Fine-Tuned Model";
  selectedAdapter: AdapterEntry | null;
  onNavigate: (route: RouteId) => void;
  onUnload: () => void;
  unloading: boolean;
}

const WORKSPACES: {
  route: RouteId;
  name: string;
  summary: string;
  tone: string;
  icon: typeof FileCode2;
}[] = [
  {
    route: "/xml",
    name: "XML Studio",
    tone: "tone-blue",
    icon: FileCode2,
    summary: "Generate OpenSim 4.6 .osim models with structure, muscle GeometryPath, radian unit, and optional XSD checks.",
  },
  {
    route: "/python",
    name: "Python Studio",
    tone: "tone-teal",
    icon: Code2,
    summary: "Generate OpenSim 4.6 Python API and biomechanics helper scripts verified with ast.parse and API call guards.",
  },
  {
    route: "/compare",
    name: "Model Comparison",
    tone: "tone-indigo",
    icon: GitCompare,
    summary: "Run one shared specification against Base Qwen2.5-Coder-3B and a selected LoRA adapter side by side.",
  },
  {
    route: "/evaluation",
    name: "Evaluation Bench",
    tone: "tone-emerald",
    icon: SlidersHorizontal,
    summary: "Run bundled 5-case or custom JSONL benchmarks, inspect exact-match and validation charts, and export CSV or JSON.",
  },
  {
    route: "/settings",
    name: "Settings & QLoRA",
    tone: "tone-orange",
    icon: Settings,
    summary: "Manage model cache, import Colab LoRA .zip archives with Zip-Slip guards, or train locally on CUDA.",
  },
];

export function DashboardPage({
  overview,
  modelMode,
  selectedAdapter,
  onNavigate,
  onUnload,
  unloading,
}: DashboardPageProps) {
  const pageRef = useRef<HTMLDivElement>(null);
  const { hardware, adapters, loaded_model, benchmark_reference, model_id, settings_error } = overview;

  usePageMotion(pageRef, [adapters.length, loaded_model.loaded]);

  const baseBench = benchmark_reference[0];
  const tunedBench = benchmark_reference[1];

  const accuracyGroups = [
    {
      groupLabel: "Exact-match accuracy (%)",
      bars: benchmark_reference.map((row, idx) => ({
        label: row.model,
        value: row.exact_match_pct,
        color: idx === 0 ? "#64748B" : "#0066CC",
      })),
    },
    {
      groupLabel: "First-try validation pass (%)",
      bars: benchmark_reference.map((row, idx) => ({
        label: row.model,
        value: row.first_try_pass_pct,
        color: idx === 0 ? "#64748B" : "#0066CC",
      })),
    },
    {
      groupLabel: "XML static pass (%)",
      bars: benchmark_reference.map((row, idx) => ({
        label: row.model,
        value: row.xml_pass_pct,
        color: idx === 0 ? "#64748B" : "#0066CC",
      })),
    },
    {
      groupLabel: "Python syntax pass (%)",
      bars: benchmark_reference.map((row, idx) => ({
        label: row.model,
        value: row.python_syntax_pct,
        color: idx === 0 ? "#64748B" : "#0066CC",
      })),
    },
  ];

  const latencyGroups = [
    {
      groupLabel: "Mean inference latency (s) across 5 held-out tasks",
      bars: benchmark_reference.map((row, idx) => ({
        label: row.model,
        value: row.mean_latency_s,
        color: idx === 0 ? "#64748B" : "#0891B2",
      })),
    },
  ];

  return (
    <div ref={pageRef}>
      <header className="apple-hero">
        <HeroBackdrop />
        <h1 data-gsap="hero">OpenSim-Coder Workbench</h1>
        <p data-gsap="hero">
          Domain-specific OpenSim 4.6 code &amp; <code className="mono">.osim</code> XML generation powered by{" "}
          <code className="mono">{model_id}</code>, 4-bit QLoRA fine-tuning, and hardened static validation.
        </p>
        <div className="btn-row" data-gsap="hero">
          <button
            type="button"
            className="btn btn-primary"
            onClick={() => onNavigate("/xml")}
          >
            Open XML Studio
            <ArrowRight size={15} aria-hidden="true" />
          </button>
          <a
            className="btn"
            href="https://huggingface.co/Qwen/Qwen2.5-Coder-3B-Instruct"
            target="_blank"
            rel="noreferrer"
          >
            Qwen Model Card
            <ExternalLink size={15} aria-hidden="true" />
          </a>
        </div>
      </header>

      {settings_error && (
        <div className="banner banner-warn" role="alert" data-gsap="reveal">
          <ShieldAlert size={17} aria-hidden="true" />
          <div>Saved settings could not be loaded ({settings_error}). Defaults are active.</div>
        </div>
      )}

      <div className="stat-strip tabular">
        <div className="stat-cell" data-gsap="reveal">
          <div className="stat-label">Base Model</div>
          <div className="stat-value">Qwen2.5-Coder-3B</div>
        </div>
        <div className="stat-cell" data-gsap="reveal">
          <div className="stat-label">Runtime Accelerator</div>
          <div className="stat-value" style={{ display: "flex", alignItems: "center", gap: "0.45rem" }}>
            <Cpu size={18} aria-hidden="true" style={{ color: "var(--accent-signal-text)" }} />
            <span>{hardware.device_name}</span>
          </div>
        </div>
        <div className="stat-cell" data-gsap="reveal">
          <div className="stat-label">LoRA Adapters Found</div>
          <div className="stat-value" style={{ display: "flex", alignItems: "center", gap: "0.45rem" }}>
            <Layers size={18} aria-hidden="true" style={{ color: "var(--accent-primary)" }} />
            <span>{adapters.length}</span>
          </div>
        </div>
        <div className="stat-cell" data-gsap="reveal">
          <div className="stat-label">Model Session Cache</div>
          <div
            className="stat-value"
            style={{ display: "flex", alignItems: "center", justifyContent: "space-between", gap: "0.5rem" }}
          >
            <span>{loaded_model.loaded ? "Loaded" : "Standby"}</span>
            {loaded_model.loaded && (
              <button type="button" className="btn btn-sm" onClick={onUnload} disabled={unloading}>
                <PowerOff size={13} aria-hidden="true" />
                {unloading ? "Unloading..." : "Unload"}
              </button>
            )}
          </div>
        </div>
      </div>

      <div className="banner banner-info" data-gsap="reveal">
        <ShieldAlert size={17} aria-hidden="true" />
        <div>
          Active selection: <strong>{modelMode}</strong>
          {modelMode === "Fine-Tuned Model" && selectedAdapter ? ` (${selectedAdapter.label})` : ""}. Passing static
          checks confirms XML structure and Python syntax only; generated artifacts are never auto-executed or tested inside
          the OpenSim C++ runtime.
        </div>
      </div>

      <h2 className="section-heading" data-gsap="reveal">Workspaces</h2>
      <section className="showcase-shell" data-gsap="h-scroll-shell" aria-label="Workspaces showcase">
        <div className="showcase-header">
          <span style={{ fontSize: "0.92rem", fontWeight: 600, color: "var(--text-secondary)" }}>
            Scroll to glide across the five OpenSim-Coder modules or launch any tool directly
          </span>
          <div className="showcase-progress-track" aria-hidden="true">
            <div className="showcase-progress-fill" data-gsap="h-scroll-fill" />
          </div>
        </div>
        <div className="showcase-viewport" data-gsap="h-scroll-wrap">
          <div className="showcase-track" data-gsap="h-scroll-track">
            {WORKSPACES.map((item) => {
              const Icon = item.icon;
              return (
                <article className="workspace-slide" key={item.route} data-gsap="h-slide">
                  <div>
                    <div className={`workspace-icon-box ${item.tone}`} aria-hidden="true">
                      <Icon size={20} />
                    </div>
                    <h3>{item.name}</h3>
                    <p>{item.summary}</p>
                  </div>
                  <div>
                    <button type="button" className="btn btn-sm" onClick={() => onNavigate(item.route)}>
                      Open
                      <ArrowRight size={14} aria-hidden="true" />
                    </button>
                  </div>
                </article>
              );
            })}
          </div>
        </div>
      </section>

      <h2 className="section-heading" data-gsap="reveal">Measured Colab Free Tier T4 Benchmark (5 Held-Out Tasks)</h2>

      {baseBench && tunedBench && (
        <div className="highlight-grid tabular">
          <div className="highlight-tile" data-gsap="reveal">
            <div className="stat-label">Exact-Match Accuracy</div>
            <div className="highlight-number">{tunedBench.exact_match_pct.toFixed(0)}%</div>
            <div style={{ fontSize: "0.86rem", color: "var(--text-secondary)" }}>
              Up from {baseBench.exact_match_pct.toFixed(0)}% Base Model across 5 unseen tasks
            </div>
          </div>
          <div className="highlight-tile teal" data-gsap="reveal">
            <div className="stat-label">First-Try Static Pass</div>
            <div className="highlight-number">{tunedBench.first_try_pass_pct.toFixed(0)}%</div>
            <div style={{ fontSize: "0.86rem", color: "var(--text-secondary)" }}>
              +{ (tunedBench.first_try_pass_pct - baseBench.first_try_pass_pct).toFixed(0) } pts over Base ({baseBench.first_try_pass_pct.toFixed(0)}%) with 0 repairs
            </div>
          </div>
          <div className="highlight-tile warm" data-gsap="reveal">
            <div className="stat-label">Mean Inference Latency</div>
            <div className="highlight-number">{tunedBench.mean_latency_s.toFixed(2)} s</div>
            <div style={{ fontSize: "0.86rem", color: "var(--text-secondary)" }}>
              Merged fp16 LoRA vs. {baseBench.mean_latency_s.toFixed(2)} s Base (-47.1%)
            </div>
          </div>
        </div>
      )}

      <div className="table-wrap" style={{ marginBottom: "1.25rem" }} data-gsap="reveal">
        <table className="tabular">
          <thead>
            <tr>
              <th>Model Configuration</th>
              <th>Cases</th>
              <th>Exact-Match</th>
              <th>First-Try Pass</th>
              <th>XML Pass</th>
              <th>Python Syntax</th>
              <th>Repairs Used</th>
              <th>Mean Latency</th>
            </tr>
          </thead>
          <tbody>
            {benchmark_reference.map((row) => (
              <tr key={row.model}>
                <td>
                  <strong>{row.model}</strong>
                </td>
                <td>{row.cases}</td>
                <td>{row.exact_match_pct.toFixed(1)}%</td>
                <td>{row.first_try_pass_pct.toFixed(1)}%</td>
                <td>{row.xml_pass_pct.toFixed(1)}%</td>
                <td>{row.python_syntax_pct.toFixed(1)}%</td>
                <td>{row.repairs_used}</td>
                <td>{row.mean_latency_s.toFixed(2)} s</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>

      <div className="split-equal">
        <MetricBarChart title="Validation & Exact-Match Rates" unit="%" maxValue={100} groups={accuracyGroups} />
        <MetricBarChart title="Mean Inference Latency (Colab T4, fp16)" unit="s" groups={latencyGroups} />
      </div>
    </div>
  );
}
