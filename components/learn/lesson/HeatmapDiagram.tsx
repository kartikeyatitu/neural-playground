import { divergingColor, labelIndices, type Range } from "@/lib/visualization/charts";
import { formatNumber } from "@/lib/embeddings/vector-math";

interface HeatmapDiagramProps {
  id: string;
  caption: string;
  rowAxis: string;
  columnAxis: string;
  rowLabels: readonly string[];
  columnLabels: readonly string[];
  values: readonly (readonly number[])[];
  range: Range;
  note?: string;
}

const CELL_WIDTH = 12;
const CELL_HEIGHT = 8;
const LEFT = 26; // room for row labels
const TOP = 16; // room for column labels

/**
 * A grid of values coloured on a diverging scale, drawn as inline SVG. The colour legend
 * gives the scale, and every value is listed in a table under "Show the values", so the
 * figure never relies on colour alone.
 */
export function HeatmapDiagram({ id, caption, rowAxis, columnAxis, rowLabels, columnLabels, values, range, note }: HeatmapDiagramProps) {
  const rows = values.length;
  const columns = columnLabels.length;
  const width = LEFT + columns * CELL_WIDTH + 4;
  const height = TOP + rows * CELL_HEIGHT + 4;
  const captionId = `${id}-caption`;
  const [low, high] = range;
  const gradient = `linear-gradient(to right, ${divergingColor(low, range)}, ${divergingColor(0, range)}, ${divergingColor(high, range)})`;

  return (
    <figure className="flex flex-col gap-4 rounded-2xl bg-surface p-5 sm:p-6">
      <figcaption id={captionId} className="font-medium text-fg">
        {caption}
      </figcaption>

      <div className="flex flex-col gap-1">
        <p className="text-xs text-muted">
          {columnAxis} →
        </p>
        <div className="flex gap-2">
          <p className="text-xs text-muted [writing-mode:vertical-rl]">{rowAxis} ↓</p>
          <svg
            viewBox={`0 0 ${width} ${height}`}
            role="img"
            aria-label={`${caption}. ${rows} rows (${rowAxis}) by ${columns} columns (${columnAxis}); values from ${formatNumber(low)} to ${formatNumber(high)}. The values are listed in the table below.`}
            className="w-full max-w-2xl rounded-xl bg-canvas"
            shapeRendering="crispEdges"
          >
            {labelIndices(columns, 8).map((column) => (
              <text
                key={`c${column}`}
                x={LEFT + column * CELL_WIDTH + CELL_WIDTH / 2}
                y={TOP - 5}
                textAnchor="middle"
                className="fill-muted text-[10px]"
              >
                {columnLabels[column]}
              </text>
            ))}
            {labelIndices(rows, 8).map((row) => (
              <text
                key={`r${row}`}
                x={LEFT - 4}
                y={TOP + row * CELL_HEIGHT + CELL_HEIGHT / 2 + 3.5}
                textAnchor="end"
                className="fill-muted text-[10px]"
              >
                {rowLabels[row]}
              </text>
            ))}
            {values.map((row, r) =>
              row.map((value, c) => (
                <rect
                  key={`${r}-${c}`}
                  x={LEFT + c * CELL_WIDTH}
                  y={TOP + r * CELL_HEIGHT}
                  width={CELL_WIDTH}
                  height={CELL_HEIGHT}
                  fill={divergingColor(value, range)}
                />
              )),
            )}
          </svg>
        </div>
      </div>

      <div className="flex flex-col gap-1.5" aria-hidden="true">
        <div className="h-2.5 w-full max-w-xs rounded-full" style={{ background: gradient }} />
        <div className="flex w-full max-w-xs justify-between font-mono text-xs text-muted">
          <span>{formatNumber(low)}</span>
          <span>0</span>
          <span>+{formatNumber(high)}</span>
        </div>
      </div>
      <p className="text-xs text-muted">Amber cells are negative, blue cells positive; the darker the cell, the closer to 0.</p>

      <details className="rounded-xl border border-line">
        <summary className="cursor-pointer px-3 py-2 text-sm text-blue-300 focus-visible:outline-2 focus-visible:outline-accent">
          Show the values
        </summary>
        <div role="region" aria-labelledby={captionId} tabIndex={0} className="max-h-80 overflow-auto border-t border-line focus-visible:outline-2 focus-visible:outline-accent">
          <table className="w-full min-w-max border-collapse text-right font-mono text-xs">
            <thead className="sticky top-0 bg-canvas">
              <tr>
                <th scope="col" className="px-2 py-1.5 text-left font-sans font-medium text-fg">
                  {rowAxis}
                </th>
                {columnLabels.map((label) => (
                  <th key={label} scope="col" className="px-2 py-1.5 font-medium text-muted">
                    {label}
                  </th>
                ))}
              </tr>
            </thead>
            <tbody>
              {values.map((row, r) => (
                <tr key={r} className="border-t border-line">
                  <th scope="row" className="px-2 py-1 text-left font-medium text-fg">
                    {rowLabels[r]}
                  </th>
                  {row.map((value, c) => (
                    <td key={c} className="px-2 py-1 text-muted">
                      {formatNumber(value)}
                    </td>
                  ))}
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </details>

      {note && <p className="border-t border-line pt-3 text-xs leading-5 text-muted">{note}</p>}
    </figure>
  );
}
