import { formatNumber } from "@/lib/embeddings/vector-math";
import { divergingColor, labelIndices } from "@/lib/visualization/charts";

const CELL = 12;
const LEFT = 26;
const TOP = 16;
const RANGE = [-1, 1] as const;

/**
 * A positions × dimensions grid coloured from −1 (amber) through 0 to +1 (blue). The selected
 * row and column are outlined and the selected cell is ringed. Clicking a cell selects it; the
 * sliders next to the grid do the same from the keyboard.
 */
export function EncodingHeatmap({
  values,
  position,
  dimension,
  onSelect,
}: {
  values: readonly (readonly number[])[];
  position: number;
  dimension: number;
  onSelect: (position: number, dimension: number) => void;
}) {
  const rows = values.length;
  const columns = values[0]?.length ?? 0;
  const width = LEFT + columns * CELL + 4;
  const height = TOP + rows * CELL + 4;
  const selected = values[position]?.[dimension];

  return (
    <div className="flex flex-col gap-2">
      <svg
        viewBox={`0 0 ${width} ${height}`}
        width={width * 1.4}
        role="img"
        aria-label={`Sinusoidal encoding, ${rows} positions by ${columns} dimensions. Selected: position ${position}, dimension ${dimension}, value ${selected === undefined ? "none" : formatNumber(selected, 4)}.`}
        className="h-auto max-w-full rounded-xl bg-canvas"
        shapeRendering="crispEdges"
      >
        {labelIndices(columns, 8).map((c) => (
          <text key={`c${c}`} x={LEFT + c * CELL + CELL / 2} y={TOP - 5} textAnchor="middle" className="fill-muted text-[9px]">
            {c}
          </text>
        ))}
        {labelIndices(rows, 8).map((r) => (
          <text key={`r${r}`} x={LEFT - 4} y={TOP + r * CELL + CELL / 2 + 3} textAnchor="end" className="fill-muted text-[9px]">
            {r}
          </text>
        ))}
        {values.map((row, r) =>
          row.map((value, c) => (
            <rect
              key={`${r}-${c}`}
              x={LEFT + c * CELL}
              y={TOP + r * CELL}
              width={CELL}
              height={CELL}
              fill={divergingColor(value, RANGE)}
              onClick={() => onSelect(r, c)}
              className="cursor-pointer"
            >
              <title>{`position ${r}, dimension ${c}: ${formatNumber(value, 4)}`}</title>
            </rect>
          )),
        )}
        <rect x={LEFT} y={TOP + position * CELL} width={columns * CELL} height={CELL} className="pointer-events-none fill-none stroke-fg/60" strokeWidth={1} />
        <rect x={LEFT + dimension * CELL} y={TOP} width={CELL} height={rows * CELL} className="pointer-events-none fill-none stroke-fg/60" strokeWidth={1} />
        <rect x={LEFT + dimension * CELL - 1} y={TOP + position * CELL - 1} width={CELL + 2} height={CELL + 2} className="pointer-events-none fill-none stroke-fg" strokeWidth={2} />
      </svg>
      <div className="flex flex-wrap items-center gap-3 text-xs text-muted" aria-hidden="true">
        <span className="font-mono">−1</span>
        <span className="h-2.5 w-40 rounded-full" style={{ background: `linear-gradient(to right, ${divergingColor(-1, RANGE)}, ${divergingColor(0, RANGE)}, ${divergingColor(1, RANGE)})` }} />
        <span className="font-mono">+1</span>
        <span>rows: positions ↓ · columns: dimensions →</span>
      </div>
    </div>
  );
}
