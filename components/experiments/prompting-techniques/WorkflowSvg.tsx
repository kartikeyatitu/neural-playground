"use client";

import type { ScheduledStage, WorkflowSchedule, WorkflowStage } from "@/lib/prompting/workflow";

/**
 * SVG views of a workflow graph. Layout is computed from the data: one row per dependency level,
 * stages spread across the row. Both SVGs have a text description; selection is also available
 * through ordinary radio buttons next to the diagram, so the SVG never needs to take focus.
 */

const W = 360;
const ROW = 78;
const NODE_H = 46;

function positions(stages: readonly WorkflowStage[], levels: readonly { id: string; level: number }[]) {
  const levelOf = (id: string) => levels.find((l) => l.id === id)?.level ?? 0;
  const rows = Math.max(0, ...levels.map((l) => l.level)) + 1;
  return {
    rows,
    nodes: stages.map((s) => {
      const level = levelOf(s.id);
      const row = stages.filter((o) => levelOf(o.id) === level);
      const index = row.findIndex((o) => o.id === s.id);
      const width = Math.min(150, (W - 24 - (row.length - 1) * 10) / row.length);
      const total = row.length * width + (row.length - 1) * 10;
      const x = (W - total) / 2 + index * (width + 10);
      return { stage: s, x, y: 12 + level * ROW, width };
    }),
  };
}

export function WorkflowDiagram({
  stages,
  levels,
  selected,
  onSelect,
  title,
}: {
  stages: readonly WorkflowStage[];
  levels: readonly { id: string; level: number }[];
  selected?: string;
  onSelect?: (id: string) => void;
  title: string;
}) {
  const { rows, nodes } = positions(stages, levels);
  const height = 12 + rows * ROW - (ROW - NODE_H) + 12;
  const at = (id: string) => nodes.find((n) => n.stage.id === id);
  const description = stages.map((s) => `${s.label} (${s.kind === "model" ? "model call" : "application code"})${s.dependsOn.length ? `, needs ${s.dependsOn.map((d) => at(d)?.stage.label ?? d).join(" and ")}` : ", needs nothing"}`).join("; ");
  const markerId = `wf-arrow-${title.replace(/\W+/g, "-")}`;
  return (
    <svg viewBox={`0 0 ${W} ${height}`} role="img" aria-label={title} className="mx-auto w-full max-w-md">
      <desc>{description}.</desc>
      <defs>
        <marker id={markerId} viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse">
          <path d="M0 0 10 5 0 10z" className="fill-muted" />
        </marker>
      </defs>
      {nodes.flatMap((n) =>
        n.stage.dependsOn.map((dep) => {
          const from = at(dep);
          if (!from) return null;
          const x1 = from.x + from.width / 2;
          const y1 = from.y + NODE_H;
          const x2 = n.x + n.width / 2;
          const y2 = n.y - 2;
          // A dependency that skips a level curves around the side so it does not cross the stage between.
          const skips = n.y - from.y > ROW;
          const side = x2 <= W / 2 ? 4 : W - 4;
          const d = skips ? `M${x1} ${y1} C${side} ${y1 + 30} ${side} ${y2 - 30} ${x2} ${y2}` : `M${x1} ${y1} L${x2} ${y2}`;
          return <path key={`${dep}-${n.stage.id}`} d={d} fill="none" stroke="currentColor" className="text-muted" strokeWidth="1.2" markerEnd={`url(#${markerId})`} />;
        }),
      )}
      {nodes.map((n) => {
        const isSelected = n.stage.id === selected;
        const model = n.stage.kind === "model";
        return (
          <g key={n.stage.id} onClick={onSelect ? () => onSelect(n.stage.id) : undefined} className={onSelect ? "cursor-pointer" : undefined}>
            <rect
              x={n.x}
              y={n.y}
              width={n.width}
              height={NODE_H}
              rx="9"
              strokeWidth={isSelected ? 3 : 1.5}
              strokeDasharray={model ? undefined : "5 3"}
              className={`${isSelected ? "fill-accent/20" : "fill-canvas"} ${model ? "stroke-violet-400" : "stroke-emerald-400"}`}
            />
            <text x={n.x + n.width / 2} y={n.y + 20} textAnchor="middle" className="fill-fg text-[12px] font-medium">
              {n.stage.label}
            </text>
            <text x={n.x + n.width / 2} y={n.y + 36} textAnchor="middle" className={`text-[11px] ${model ? "fill-violet-300" : "fill-emerald-300"}`}>
              {model ? "model call" : "app code"}
            </text>
          </g>
        );
      })}
    </svg>
  );
}

/** Two timelines of the same stages: one at a time, and independent stages together. */
export function WorkflowTimeline({ stages, schedule }: { stages: readonly WorkflowStage[]; schedule: WorkflowSchedule }) {
  const LABEL = 104;
  const BAR = W - LABEL - 8;
  const scale = BAR / Math.max(1, schedule.sequentialMs);
  const ROW_H = 17;
  const groups: { title: string; total: number; rows: readonly ScheduledStage[] }[] = [
    { title: `One at a time: ${schedule.sequentialMs} ms`, total: schedule.sequentialMs, rows: schedule.sequential },
    { title: `Independent stages together: ${schedule.parallelMs} ms`, total: schedule.parallelMs, rows: schedule.parallel },
  ];
  const groupH = 22 + stages.length * ROW_H + 10;
  const height = groups.length * groupH + 22;
  return (
    <svg viewBox={`0 0 ${W} ${height}`} role="img" aria-label="Hypothetical timelines" className="w-full max-w-xl">
      <desc>
        Hypothetical durations. {groups.map((g) => `${g.title}. ${g.rows.map((r) => `${stages.find((s) => s.id === r.id)?.label ?? r.id} from ${r.start} to ${r.end} ms`).join(", ")}`).join(". ")}.
      </desc>
      {groups.map((g, gi) => {
        const top = gi * groupH;
        return (
          <g key={g.title}>
            <text x="0" y={top + 14} className="fill-fg text-[12px] font-semibold">
              {g.title}
            </text>
            {g.rows.map((r, i) => {
              const stage = stages.find((s) => s.id === r.id);
              const y = top + 22 + i * ROW_H;
              const model = stage?.kind === "model";
              return (
                <g key={r.id}>
                  <text x="0" y={y + 11} className="fill-muted text-[11px]">
                    {(stage?.label ?? r.id).slice(0, 17)}
                  </text>
                  <rect x={LABEL + r.start * scale} y={y + 2} width={Math.max(2, (r.end - r.start) * scale)} height={ROW_H - 5} rx="2" className={model ? "fill-violet-400/80" : "fill-emerald-400/80"} />
                </g>
              );
            })}
          </g>
        );
      })}
      <line x1={LABEL} y1={height - 18} x2={LABEL + BAR} y2={height - 18} stroke="currentColor" className="text-line" />
      <text x={LABEL} y={height - 4} className="fill-muted text-[11px]">
        0 ms
      </text>
      <text x={LABEL + BAR} y={height - 4} textAnchor="end" className="fill-muted text-[11px]">
        {schedule.sequentialMs} ms
      </text>
    </svg>
  );
}
