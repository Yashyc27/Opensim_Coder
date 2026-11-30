import { useCallback, useEffect, useState } from "react";
import {
  Activity,
  AlertCircle,
  Code2,
  Cpu,
  FileCode2,
  GitCompare,
  Menu,
  RefreshCw,
  Settings,
  SlidersHorizontal,
  X,
} from "lucide-react";
import { fetchOverview, unloadModel } from "./api";
import { ComparePage } from "./pages/ComparePage";
import { DashboardPage, type RouteId } from "./pages/DashboardPage";
import { EvaluationPage } from "./pages/EvaluationPage";
import { GeneratorPage } from "./pages/GeneratorPage";
import { SettingsPage } from "./pages/SettingsPage";
import type { OverviewResponse } from "./types";

const NAV_ITEMS: { route: RouteId; label: string; icon: typeof Activity }[] = [
  { route: "/", label: "Dashboard", icon: Activity },
  { route: "/xml", label: "XML Studio", icon: FileCode2 },
  { route: "/python", label: "Python Studio", icon: Code2 },
  { route: "/compare", label: "Comparison", icon: GitCompare },
  { route: "/evaluation", label: "Evaluation", icon: SlidersHorizontal },
  { route: "/settings", label: "Settings", icon: Settings },
];

function normalizeRoute(pathname: string): RouteId {
  const valid = NAV_ITEMS.find((item) => item.route === pathname);
  return valid ? valid.route : "/";
}

export function App() {
  const [route, setRoute] = useState<RouteId>(() => normalizeRoute(window.location.pathname));
  const [mobileMenuOpen, setMobileMenuOpen] = useState(false);
  const [overview, setOverview] = useState<OverviewResponse | null>(null);
  const [loadingOverview, setLoadingOverview] = useState(true);
  const [overviewError, setOverviewError] = useState("");
  const [modelMode, setModelMode] = useState<"Base Model" | "Fine-Tuned Model">("Base Model");
  const [selectedAdapterPath, setSelectedAdapterPath] = useState("");
  const [unloading, setUnloading] = useState(false);

  const loadOverview = useCallback(async () => {
    setLoadingOverview(true);
    setOverviewError("");
    try {
      const data = await fetchOverview();
      setOverview(data);
      setSelectedAdapterPath((prev) => {
        if (prev && data.adapters.some((a) => a.path === prev)) {
          return prev;
        }
        return data.adapters[0]?.path ?? "";
      });
    } catch (err) {
      setOverviewError(
        err instanceof Error
          ? err.message
          : "Cannot reach the FastAPI backend on /api/overview."
      );
    } finally {
      setLoadingOverview(false);
    }
  }, []);

  useEffect(() => {
    void loadOverview();
  }, [loadOverview]);

  useEffect(() => {
    function onPopState() {
      setRoute(normalizeRoute(window.location.pathname));
    }
    window.addEventListener("popstate", onPopState);
    return () => window.removeEventListener("popstate", onPopState);
  }, []);

  function navigate(next: RouteId) {
    if (window.location.pathname !== next) {
      window.history.pushState(null, "", next);
    }
    setRoute(next);
    setMobileMenuOpen(false);
    window.scrollTo({ top: 0, behavior: "auto" });
  }

  async function handleUnload() {
    setUnloading(true);
    try {
      await unloadModel();
      await loadOverview();
    } finally {
      setUnloading(false);
    }
  }

  const selectedAdapter =
    overview?.adapters.find((a) => a.path === selectedAdapterPath) ??
    overview?.adapters[0] ??
    null;
  const adapterAvailable = Boolean(selectedAdapter);

  return (
    <div className="app-shell">
      <header className="topnav-bar">
        <div className="topnav-inner">
          <button
            type="button"
            className="brand-header"
            onClick={() => navigate("/")}
            aria-label="OpenSim-Coder Home"
          >
            <img src="/favicon.svg" alt="" className="brand-logo" />
            <div className="brand-title">
              OpenSim<span>-Coder</span>
            </div>
          </button>

          <nav className="nav-links" aria-label="Workspace navigation">
            {NAV_ITEMS.map(({ route: itemRoute, label, icon: Icon }) => (
              <button
                key={itemRoute}
                type="button"
                className="nav-item"
                aria-current={route === itemRoute ? "page" : undefined}
                onClick={() => navigate(itemRoute)}
              >
                <Icon size={15} aria-hidden="true" />
                <span>{label}</span>
              </button>
            ))}
          </nav>

          <div className="nav-controls nav-controls-desktop">
            <div className="segmented" role="group" aria-label="Inference model selection">
              <button
                type="button"
                aria-pressed={modelMode === "Base Model"}
                onClick={() => setModelMode("Base Model")}
              >
                Base Model
              </button>
              <button
                type="button"
                aria-pressed={modelMode === "Fine-Tuned Model"}
                onClick={() => setModelMode("Fine-Tuned Model")}
              >
                Fine-Tuned
              </button>
            </div>

            {modelMode === "Fine-Tuned Model" && overview && overview.adapters.length > 0 && (
              <select
                aria-label="LoRA adapter"
                className="control"
                style={{ width: "auto", maxWidth: 165, padding: "0.3rem 0.6rem", fontSize: "0.79rem", borderRadius: 9999 }}
                value={selectedAdapter?.path ?? ""}
                onChange={(e) => setSelectedAdapterPath(e.target.value)}
              >
                {overview.adapters.map((adapter) => (
                  <option key={adapter.path} value={adapter.path}>
                    {adapter.name}
                  </option>
                ))}
              </select>
            )}

            <button
              type="button"
              className="runtime-chip tabular"
              onClick={() => void loadOverview()}
              aria-label="Refresh runtime and backend status"
              title="Refresh runtime state"
            >
              <span className={`dot ${overviewError ? "dot-fail" : overview ? "dot-ok" : "dot-warn"}`} />
              {overview ? (
                <span>{overview.hardware.device.toUpperCase()}</span>
              ) : (
                <span>{overviewError ? "Offline" : "Connecting"}</span>
              )}
              <RefreshCw size={12} aria-hidden="true" />
            </button>
          </div>

          <button
            type="button"
            className="btn btn-sm mobile-toggle"
            aria-label={mobileMenuOpen ? "Close navigation menu" : "Open navigation menu"}
            aria-expanded={mobileMenuOpen}
            onClick={() => setMobileMenuOpen((v) => !v)}
          >
            {mobileMenuOpen ? <X size={16} aria-hidden="true" /> : <Menu size={16} aria-hidden="true" />}
            Menu
          </button>
        </div>

        {mobileMenuOpen && (
          <div className="mobile-drawer">
            <nav className="mobile-drawer-links" aria-label="Mobile workspace navigation">
              {NAV_ITEMS.map(({ route: itemRoute, label, icon: Icon }) => (
                <button
                  key={`mobile-${itemRoute}`}
                  type="button"
                  className="nav-item"
                  aria-current={route === itemRoute ? "page" : undefined}
                  onClick={() => navigate(itemRoute)}
                >
                  <Icon size={16} aria-hidden="true" />
                  <span>{label}</span>
                </button>
              ))}
            </nav>

            <div className="mobile-drawer-controls">
              <div className="segmented" role="group" aria-label="Inference model selection mobile">
                <button
                  type="button"
                  aria-pressed={modelMode === "Base Model"}
                  onClick={() => setModelMode("Base Model")}
                >
                  Base Model
                </button>
                <button
                  type="button"
                  aria-pressed={modelMode === "Fine-Tuned Model"}
                  onClick={() => setModelMode("Fine-Tuned Model")}
                >
                  Fine-Tuned
                </button>
              </div>
              {overview && (
                <span className="runtime-chip tabular">
                  <Cpu size={13} aria-hidden="true" />
                  <span>{overview.hardware.device_name}</span>
                </span>
              )}
            </div>
          </div>
        )}

        <div className="scroll-progress-bar" data-gsap="scroll-progress" aria-hidden="true" />
      </header>

      <div className="main-column">
        <main className="main-content">
          {loadingOverview && !overview ? (
            <div aria-busy="true" aria-label="Loading workbench state">
              <div className="skeleton" style={{ height: 220, borderRadius: 24, marginBottom: "1.5rem" }} />
              <div className="stat-strip">
                {[1, 2, 3, 4].map((n) => (
                  <div className="stat-cell" key={n}>
                    <div className="skeleton" style={{ width: "55%", marginBottom: "0.5rem" }} />
                    <div className="skeleton" style={{ width: "75%", height: 24 }} />
                  </div>
                ))}
              </div>
            </div>
          ) : overviewError && !overview ? (
            <div className="panel">
              <div className="banner banner-fail" role="alert">
                <AlertCircle size={18} aria-hidden="true" />
                <div>
                  <strong>Backend connection failed:</strong> {overviewError}
                  <div className="muted-note" style={{ color: "#7f1d1d" }}>
                    Start the FastAPI backend with{" "}
                    <code className="mono">uvicorn opensim_coder.api:app --port 8000</code> (with PYTHONPATH=src) and
                    retry.
                  </div>
                </div>
              </div>
              <button type="button" className="btn btn-primary" onClick={() => void loadOverview()}>
                <RefreshCw size={15} aria-hidden="true" />
                Retry Connection
              </button>
            </div>
          ) : overview ? (
            <>
              {route === "/" && (
                <DashboardPage
                  overview={overview}
                  modelMode={modelMode}
                  selectedAdapter={selectedAdapter}
                  onNavigate={navigate}
                  onUnload={handleUnload}
                  unloading={unloading}
                />
              )}
              {route === "/xml" && (
                <GeneratorPage
                  mode="xml"
                  overview={overview}
                  modelMode={modelMode}
                  selectedAdapter={selectedAdapter}
                />
              )}
              {route === "/python" && (
                <GeneratorPage
                  mode="python"
                  overview={overview}
                  modelMode={modelMode}
                  selectedAdapter={selectedAdapter}
                />
              )}
              {route === "/compare" && (
                <ComparePage
                  selectedAdapter={selectedAdapter}
                  adapterAvailable={adapterAvailable}
                />
              )}
              {route === "/evaluation" && (
                <EvaluationPage
                  overview={overview}
                  selectedAdapter={selectedAdapter}
                  adapterAvailable={adapterAvailable}
                />
              )}
              {route === "/settings" && (
                <SettingsPage overview={overview} onRefreshOverview={loadOverview} />
              )}
            </>
          ) : null}
        </main>
      </div>
    </div>
  );
}

export default App;
