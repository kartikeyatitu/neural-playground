import { formatNumber } from "@/lib/embeddings/vector-math";
import { labelIndices, linearScale, polylinePath, type Range } from "@/lib/visualization/charts";

interface SeriesChartProps {
  id: string;
  caption: string;
  xLabel: string;
  yLabel: string;
  x: readonly number[];
  series: readonly { label: string; values: readonly number[] }[];
  yRange?: Range;
  note?: string;
}

const WIDTH = 560;
const HEIGHT = 230;
const MARGIN = { left: 40, right: 12, top: 12, bottom: 30 };

/** Each series has its own colour and its own dash pattern, so lines differ without colour too. */
const STYLES = [
  { stroke: "stroke-blue-300", fill: "fill-blue-300", dash: undefined },
  { stroke: "stroke-amber-300", fill: "fill-amber-300", dash: "7 4" },
  { stroke: "stroke-emerald-300", fill: "fill-emerald-300", dash: "2 4" },
  { stroke: "stroke-fuchsia-300", fill: "fill-fuchsia-300", dash: "10 4 2 4" },
] as const;

/**
 * A line chart of several series over the same x values, as inline SVG. Dots mark the sampled
 * points (lines only join them), and the values are also listed in a table.
 */
export function SeriesChart({ id, caption, xLabel, yLabel, x, series, yRange, note }: SeriesChartProps) {
  const all = series.flatMap((s) => s.values);
  const [y0, y1] = yRange ?? [Math.min(...all), Math.max(...all)];
  const sx = linearScale([x[0] ?? 0, x[x.length - 1] ?? 1], [MARGIN.left, WIDTH - MARGIN.right]);
  const sy = linearScale([y0, y1], [HEIGHT - MARGIN.bottom, MARGIN.top]);
  const captionId = `${id}-caption`;
  const showDots = x.length <= 64;
  const yTicks = y0 < 0 && y1 > 0 ? [y0, 0, y1] : [y0, y1];

  return (
    <figure className="flex flex-col gap-4 rounded-2xl bg-surface p-5 sm:p-6">
      <figcaption id={captionId} className="font-medium text-fg">
        {caption}
      </figcaption>

      <svg
        viewBox={`0 0 ${WIDTH} ${HEIGHT}`}
        role="img"
        aria-label={`${caption}. ${yLabel} against ${xLabel} for ${series.map((s) => s.label).join(", ")}. The values are listed in the table below.`}
        className="w-full rounded-xl bg-canvas"
      >
        {yTicks.map((tick) => (
          <g key={tick}>
            <line
              x1={MARGIN.left}
              x2={WIDTH - MARGIN.right}
              y1={sy(tick)}
              y2={sy(tick)}
              className={tick === 0 ? "stroke-muted" : "stroke-line"}
              strokeWidth={1}
            />
            <text x={MARGIN.left - 6} y={sy(tick) + 3} textAnchor="end" className="fill-muted text-[10px]">
              {formatNumber(tick, 1)}
            </text>
          </g>
        ))}
        {labelIndices(x.length, 11).map((i) => (
          <text key={i} x={sx(x[i] ?? 0)} y={HEIGHT - MARGIN.bottom + 14} textAnchor="middle" className="fill-muted text-[10px]">
            {x[i]}
          </text>
        ))}
        <text x={WIDTH - MARGIN.right} y={HEIGHT - 3} textAnchor="end" className="fill-muted text-[10px]">
          {xLabel} →
        </text>

        {series.map((s, index) => {
          const style = STYLES[index % STYLES.length] ?? STYLES[0];
          const ys = s.values.map(sy);
          const xs = x.map(sx);
          return (
            <g key={s.label}>
              <path d={polylinePath(xs, ys)} className={`fill-none ${style.stroke}`} strokeWidth={1.75} strokeDasharray={style.dash} />
              {showDots && xs.map((px, i) => <circle key={i} cx={px} cy={ys[i]} r={2} className={style.fill} />)}
            </g>
          );
        })}
      </svg>

      <ul className="flex flex-wrap gap-x-5 gap-y-1.5 text-sm text-muted">
        {series.map((s, index) => {
          const style = STYLES[index % STYLES.length] ?? STYLES[0];
          return (
            <li key={s.label} className="flex items-center gap-2">
              <svg width="28" height="8" aria-hidden="true">
                <line x1="0" y1="4" x2="28" y2="4" className={style.stroke} strokeWidth={2} strokeDasharray={style.dash} />
              </svg>
              <span className="font-mono">{s.label}</span>
            </li>
          );
        })}
      </ul>

      <details className="rounded-xl border border-line">
        <summary className="cursor-pointer px-3 py-2 text-sm text-blue-300 focus-visible:outline-2 focus-visible:outline-accent">
          Show the values
        </summary>
        <div role="region" aria-labelledby={captionId} tabIndex={0} className="max-h-80 overflow-auto border-t border-line focus-visible:outline-2 focus-visible:outline-accent">
          <table className="w-full min-w-max border-collapse text-right font-mono text-xs">
            <thead className="sticky top-0 bg-canvas">
              <tr>
                <th scope="col" className="px-2 py-1.5 text-left font-sans font-medium text-fg">
                  {xLabel}
                </th>
                {series.map((s) => (
                  <th key={s.label} scope="col" className="px-2 py-1.5 font-medium text-muted">
                    {s.label}
                  </th>
                ))}
              </tr>
            </thead>
            <tbody>
              {x.map((xi, i) => (
                <tr key={xi} className="border-t border-line">
                  <th scope="row" className="px-2 py-1 text-left font-medium text-fg">
                    {xi}
                  </th>
                  {series.map((s) => (
                    <td key={s.label} className="px-2 py-1 text-muted">
                      {formatNumber(s.values[i] ?? 0, 3)}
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
