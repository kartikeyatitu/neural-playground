import type { PlotPoint } from "@/content/lessons/types";
import { angleDegrees, formatNumber } from "@/lib/embeddings/vector-math";

interface VectorPlotProps {
  id: string;
  caption: string;
  axisLabels: readonly [string, string];
  points: readonly PlotPoint[];
  fromOrigin?: boolean;
  arrows?: readonly { from: string; to: string; dashed?: boolean }[];
  angle?: readonly [string, string];
  note?: string;
}

/** Drawing units per data unit is derived from this width; both axes share one scale so angles are true. */
const WIDTH = 360;
const PAD = 28;
const POINT_RADIUS = 5;

const fmt = (value: number) => formatNumber(value, 1);

/**
 * A static 2D diagram of labelled vectors, drawn as inline SVG. The figure also lists
 * every point's coordinates as text, so nothing is conveyed by the picture alone.
 */
export function VectorPlot({ id, caption, axisLabels, points, fromOrigin, arrows = [], angle, note }: VectorPlotProps) {
  const xs = [0, ...points.map((p) => p.x)];
  const ys = [0, ...points.map((p) => p.y)];
  const minX = Math.min(...xs) - 0.5;
  const maxX = Math.max(...xs) + 0.8;
  const minY = Math.min(...ys) - 0.5;
  const maxY = Math.max(...ys) + 0.8;
  const unit = (WIDTH - 2 * PAD) / (maxX - minX);
  const height = Math.round((maxY - minY) * unit + 2 * PAD);

  const sx = (x: number) => PAD + (x - minX) * unit;
  const sy = (y: number) => height - PAD - (y - minY) * unit;
  const find = (label: string) => points.find((p) => p.label === label);

  /** End a line just short of its target so the arrowhead touches the point's edge, not its centre. */
  const shorten = (x1: number, y1: number, x2: number, y2: number, by: number) => {
    const length = Math.hypot(x2 - x1, y2 - y1) || 1;
    return { x: x2 - ((x2 - x1) / length) * by, y: y2 - ((y2 - y1) / length) * by };
  };

  const angleArc = (() => {
    if (!angle) return null;
    const [a, b] = [find(angle[0]), find(angle[1])];
    if (!a || !b) return null;
    const r = 40;
    const ta = Math.atan2(a.y, a.x);
    const tb = Math.atan2(b.y, b.x);
    const start = { x: sx(0) + r * Math.cos(ta), y: sy(0) - r * Math.sin(ta) };
    const end = { x: sx(0) + r * Math.cos(tb), y: sy(0) - r * Math.sin(tb) };
    const mid = (ta + tb) / 2;
    // Screen y points down, so a counter-clockwise turn in data space is a sweep-flag of 0.
    const sweep = tb > ta ? 0 : 1;
    const degrees = angleDegrees([a.x, a.y], [b.x, b.y]);
    return {
      path: `M ${start.x} ${start.y} A ${r} ${r} 0 0 ${sweep} ${end.x} ${end.y}`,
      label: { x: sx(0) + (r + 11) * Math.cos(mid), y: sy(0) - (r + 11) * Math.sin(mid) + 4 },
      text: `θ ≈ ${formatNumber(degrees, 1)}°`,
    };
  })();

  const description = [
    `${caption}.`,
    ...points.map((p) => `${p.label} at (${fmt(p.x)}, ${fmt(p.y)}).`),
    ...arrows.map((arrow) => `${arrow.dashed ? "Dashed arrow" : "Arrow"} from ${arrow.from} to ${arrow.to}.`),
    angleArc ? `The angle between ${angle?.[0]} and ${angle?.[1]} is marked: ${angleArc.text}.` : "",
  ]
    .filter(Boolean)
    .join(" ");

  const marker = (name: string) => `${id}-${name}`;

  return (
    <figure className="flex flex-col gap-4 rounded-2xl bg-surface p-5 sm:p-6">
      <figcaption className="font-medium text-fg">{caption}</figcaption>
      <svg
        viewBox={`0 0 ${WIDTH} ${height}`}
        role="img"
        aria-label={description}
        className="mx-auto w-full max-w-lg rounded-xl bg-canvas"
      >
        <defs>
          <marker id={marker("solid")} viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse">
            <path d="M 0 0 L 10 5 L 0 10 z" className="fill-blue-400" />
          </marker>
          <marker id={marker("dashed")} viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse">
            <path d="M 0 0 L 10 5 L 0 10 z" className="fill-amber-300" />
          </marker>
          <marker id={marker("axis")} viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
            <path d="M 0 0 L 10 5 L 0 10 z" className="fill-muted" />
          </marker>
        </defs>

        {/* Integer grid lines, so coordinates can be read off the picture. */}
        {Array.from({ length: Math.floor(maxX) - Math.ceil(minX) + 1 }, (_, i) => Math.ceil(minX) + i)
          .filter((x) => x !== 0)
          .map((x) => (
            <line key={`gx${x}`} x1={sx(x)} x2={sx(x)} y1={sy(minY)} y2={sy(maxY)} className="stroke-line" strokeWidth={1} />
          ))}
        {Array.from({ length: Math.floor(maxY) - Math.ceil(minY) + 1 }, (_, i) => Math.ceil(minY) + i)
          .filter((y) => y !== 0)
          .map((y) => (
            <line key={`gy${y}`} x1={sx(minX)} x2={sx(maxX)} y1={sy(y)} y2={sy(y)} className="stroke-line" strokeWidth={1} />
          ))}

        <line x1={sx(minX)} y1={sy(0)} x2={sx(maxX)} y2={sy(0)} className="stroke-muted" strokeWidth={1.25} markerEnd={`url(#${marker("axis")})`} />
        <line x1={sx(0)} y1={sy(minY)} x2={sx(0)} y2={sy(maxY)} className="stroke-muted" strokeWidth={1.25} markerEnd={`url(#${marker("axis")})`} />
        <text x={sx(maxX) - 2} y={sy(0) + 16} textAnchor="end" className="fill-muted text-[11px]">
          {axisLabels[0]}
        </text>
        <text x={sx(0) + 6} y={sy(maxY) + 12} className="fill-muted text-[11px]">
          {axisLabels[1]}
        </text>

        {fromOrigin &&
          points.map((p) => {
            const end = shorten(sx(0), sy(0), sx(p.x), sy(p.y), POINT_RADIUS + 1);
            return (
              <line
                key={`v-${p.label}`}
                x1={sx(0)}
                y1={sy(0)}
                x2={end.x}
                y2={end.y}
                className="stroke-blue-400"
                strokeWidth={1.75}
                markerEnd={`url(#${marker("solid")})`}
              />
            );
          })}

        {arrows.map((arrow) => {
          const [from, to] = [find(arrow.from), find(arrow.to)];
          if (!from || !to) return null;
          const end = shorten(sx(from.x), sy(from.y), sx(to.x), sy(to.y), POINT_RADIUS + 2);
          return (
            <line
              key={`${arrow.from}-${arrow.to}`}
              x1={sx(from.x)}
              y1={sy(from.y)}
              x2={end.x}
              y2={end.y}
              className={arrow.dashed ? "stroke-amber-300" : "stroke-blue-400"}
              strokeWidth={1.75}
              strokeDasharray={arrow.dashed ? "5 4" : undefined}
              markerEnd={`url(#${marker(arrow.dashed ? "dashed" : "solid")})`}
            />
          );
        })}

        {angleArc && (
          <>
            <path d={angleArc.path} className="fill-none stroke-amber-300" strokeWidth={1.5} />
            <text x={angleArc.label.x} y={angleArc.label.y} textAnchor="middle" className="fill-amber-300 text-[13px]">
              θ
            </text>
          </>
        )}

        {points.map((p) => {
          // Vectors from the origin are labelled beyond their tip; free points just below.
          const length = Math.hypot(p.x, p.y) || 1;
          const label = fromOrigin
            ? { x: sx(p.x) + (p.x / length) * 16, y: sy(p.y) - (p.y / length) * 16 + 4 }
            : { x: sx(p.x), y: sy(p.y) + 19 };
          return (
            <g key={p.label}>
              <circle cx={sx(p.x)} cy={sy(p.y)} r={POINT_RADIUS} className="fill-blue-300 stroke-canvas" strokeWidth={1.5} />
              <text x={label.x} y={label.y} textAnchor="middle" className="fill-fg text-[13px] font-medium">
                {p.label}
              </text>
            </g>
          );
        })}
      </svg>

      <ul className="flex flex-wrap gap-x-4 gap-y-1 font-mono text-xs text-muted" aria-label="Coordinates">
        {points.map((p) => (
          <li key={p.label}>
            {p.label} ({fmt(p.x)}, {fmt(p.y)})
          </li>
        ))}
        {angleArc && <li className="text-amber-300">{angleArc.text}</li>}
      </ul>
      {note && <p className="border-t border-line pt-3 text-xs leading-5 text-muted">{note}</p>}
    </figure>
  );
}
