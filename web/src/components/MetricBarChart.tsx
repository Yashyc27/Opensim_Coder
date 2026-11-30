interface BarSeries {
  label: string;
  value: number;
  color: string;
}

export interface MetricBarGroup {
  groupLabel: string;
  bars: BarSeries[];
}

interface MetricBarChartProps {
  title: string;
  unit: string;
  maxValue?: number;
  groups: MetricBarGroup[];
}

export function MetricBarChart({ title, unit, maxValue, groups }: MetricBarChartProps) {
  const allValues = groups.flatMap((g) => g.bars.map((b) => b.value));
  const computedMax = maxValue ?? Math.max(...allValues, 1);
  const legendItems = groups[0]?.bars ?? [];

  return (
    <div className="panel" data-gsap="reveal">
      <div
        style={{
          display: "flex",
          flexWrap: "wrap",
          justifyContent: "space-between",
          alignItems: "center",
          gap: "0.65rem",
          marginBottom: "1rem",
        }}
      >
        <strong style={{ fontSize: "0.95rem", color: "var(--text-primary)" }}>{title}</strong>
        <div style={{ display: "flex", flexWrap: "wrap", gap: "0.85rem", fontSize: "0.8rem", color: "var(--text-secondary)" }}>
          {legendItems.map((item) => (
            <span key={item.label} style={{ display: "inline-flex", alignItems: "center", gap: "0.4rem" }}>
              <span
                aria-hidden="true"
                style={{ width: 10, height: 10, borderRadius: 3, background: item.color, display: "inline-block" }}
              />
              {item.label}
            </span>
          ))}
        </div>
      </div>

      <div style={{ display: "flex", flexDirection: "column", gap: "0.95rem" }} role="img" aria-label={title}>
        {groups.map((group) => (
          <div key={group.groupLabel}>
            <div style={{ fontSize: "0.83rem", fontWeight: 500, color: "var(--text-secondary)", marginBottom: "0.35rem" }}>
              {group.groupLabel}
            </div>
            <div style={{ display: "flex", flexDirection: "column", gap: "0.35rem" }}>
              {group.bars.map((bar) => {
                const widthPct = Math.max(0, Math.min(100, (bar.value / computedMax) * 100));
                return (
                  <div
                    key={bar.label}
                    style={{
                      display: "grid",
                      gridTemplateColumns: "minmax(0, 1fr) 72px",
                      alignItems: "center",
                      gap: "0.65rem",
                    }}
                  >
                    <div
                      style={{
                        height: 12,
                        background: "var(--bg-canvas-subtle)",
                        border: "1px solid var(--border)",
                        borderRadius: 999,
                        overflow: "hidden",
                      }}
                    >
                      <div
                        data-gsap="bar-fill"
                        style={{
                          width: `${widthPct}%`,
                          height: "100%",
                          background: bar.color,
                          borderRadius: 999,
                        }}
                      />
                    </div>
                    <span className="mono tabular" style={{ fontSize: "0.8rem", fontWeight: 600, textAlign: "right", color: "var(--text-primary)" }}>
                      {bar.value}
                      {unit}
                    </span>
                  </div>
                );
              })}
            </div>
          </div>
        ))}
      </div>
    </div>
  );
}
