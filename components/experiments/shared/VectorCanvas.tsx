import { gridValues, shortenEnd, tipLabel, toScreen, type AngleArc, type PlotFrame, type Point } from "@/lib/embeddings/plot-geometry";
import { formatCompact } from "@/lib/embeddings/similarity";

export interface CanvasVector {
  name: string;
  x: number;
  y: number;
  tone: "a" | "b";
  /** Drawn dashed, e.g. a vector after a transformation, next to its solid original. */
  dashed?: boolean;
}

interface VectorCanvasProps {
  /** Unique prefix for marker IDs. */
  id: string;
  frame: PlotFrame;
  vectors: readonly CanvasVector[];
  arc: AngleArc | null;
  /** Projection of the first vector onto the second, in data coordinates. */
  projection: { from: Point; foot: Point } | null;
  /** Full text description; the drawing is also summarised in visible text next to it. */
  description: string;
  /** Symbol written at the angle arc. */
  arcLabel?: string;
}

const TONES = {
  a: { stroke: "stroke-blue-400", fill: "fill-blue-400", text: "fill-blue-300" },
  b: { stroke: "stroke-amber-300", fill: "fill-amber-300", text: "fill-amber-200" },
} as const;

/**
 * Draws two vectors on a fixed coordinate plane. All positions come from plot-geometry.ts;
 * this component contains no maths beyond looking up colours.
 */
export function VectorCanvas({ id, frame, vectors, arc, projection, description, arcLabel = "θ" }: VectorCanvasProps) {
  const origin = toScreen(frame, 0, 0);
  const grid = gridValues(frame);
  const edge = { low: toScreen(frame, frame.min, frame.min), high: toScreen(frame, frame.max, frame.max) };
  const marker = (name: string) => `${id}-${name}`;

  return (
    <svg
      viewBox={`0 0 ${frame.size} ${frame.size}`}
      role="img"
      aria-label={description}
      className="mx-auto w-full max-w-md rounded-xl bg-canvas"
    >
      <defs>
        {(["a", "b"] as const).map((tone) => (
          <marker key={tone} id={marker(tone)} viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse">
            <path d="M 0 0 L 10 5 L 0 10 z" className={TONES[tone].fill} />
          </marker>
        ))}
        <marker id={marker("axis")} viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
          <path d="M 0 0 L 10 5 L 0 10 z" className="fill-muted" />
        </marker>
      </defs>

      {/* Grid: one line per unit. */}
      {grid
        .filter((v) => v !== 0)
        .map((v) => {
          const p = toScreen(frame, v, v);
          return (
            <g key={v} className="stroke-line" strokeWidth={1}>
              <line x1={p.x} x2={p.x} y1={edge.high.y} y2={edge.low.y} />
              <line x1={edge.low.x} x2={edge.high.x} y1={p.y} y2={p.y} />
            </g>
          );
        })}

      {/* Axes with arrowheads, tick labels every 2 units and axis names. */}
      <line x1={edge.low.x} y1={origin.y} x2={edge.high.x + 8} y2={origin.y} className="stroke-muted" strokeWidth={1.25} markerEnd={`url(#${marker("axis")})`} />
      <line x1={origin.x} y1={edge.low.y} x2={origin.x} y2={edge.high.y - 8} className="stroke-muted" strokeWidth={1.25} markerEnd={`url(#${marker("axis")})`} />
      {grid
        .filter((v) => v !== 0 && v % 2 === 0)
        .map((v) => {
          const p = toScreen(frame, v, v);
          return (
            <g key={`t${v}`} className="fill-muted text-[10px]">
              <text x={p.x} y={origin.y + 13} textAnchor="middle">
                {formatCompact(v)}
              </text>
              <text x={origin.x - 5} y={p.y + 3} textAnchor="end">
                {formatCompact(v)}
              </text>
            </g>
          );
        })}
      <text x={edge.high.x + 2} y={origin.y - 6} textAnchor="end" className="fill-muted text-[11px] italic">
        x
      </text>
      <text x={origin.x + 7} y={edge.high.y + 2} className="fill-muted text-[11px] italic">
        y
      </text>

      {/* Optional projection of A onto B: A's shadow along B, and the drop line to it. */}
      {projection && (
        <g>
          <line
            x1={origin.x}
            y1={origin.y}
            x2={toScreen(frame, projection.foot.x, projection.foot.y).x}
            y2={toScreen(frame, projection.foot.x, projection.foot.y).y}
            className="stroke-blue-400/50"
            strokeWidth={6}
            strokeLinecap="round"
          />
          <line
            x1={toScreen(frame, projection.from.x, projection.from.y).x}
            y1={toScreen(frame, projection.from.x, projection.from.y).y}
            x2={toScreen(frame, projection.foot.x, projection.foot.y).x}
            y2={toScreen(frame, projection.foot.x, projection.foot.y).y}
            className="stroke-blue-300"
            strokeWidth={1.25}
            strokeDasharray="4 4"
          />
        </g>
      )}

      {arc && (
        <g>
          <path d={arc.path} className="fill-none stroke-fg/70" strokeWidth={1.5} />
          <text x={arc.label.x} y={arc.label.y + 4} textAnchor="middle" className="fill-fg text-[13px] italic">
            {arcLabel}
          </text>
        </g>
      )}

      {vectors.map((vector) => {
        const tone = TONES[vector.tone];
        const tip = toScreen(frame, vector.x, vector.y);
        const label = tipLabel(frame, { x: vector.x, y: vector.y }, 16);
        const isZero = vector.x === 0 && vector.y === 0;
        const end = shortenEnd(origin, tip, 1);
        return (
          <g key={vector.name}>
            {isZero ? (
              <circle cx={origin.x} cy={origin.y} r={4} className={`${tone.fill}`} />
            ) : (
              <line
                x1={origin.x}
                y1={origin.y}
                x2={end.x}
                y2={end.y}
                className={tone.stroke}
                strokeWidth={2.25}
                strokeDasharray={vector.dashed ? "6 4" : undefined}
                markerEnd={`url(#${marker(vector.tone)})`}
              />
            )}
            <text x={label.x} y={label.y + 4} textAnchor="middle" className={`${tone.text} text-[12px] font-semibold`}>
              {vector.name}
              {isZero ? " = 0" : ""}
            </text>
          </g>
        );
      })}
    </svg>
  );
}
