import { useMemo, type Dispatch } from "react";
import { Badge, Panel } from "@/components/experiments/tokenization/Panel";
import { BUTTON, Insight } from "@/components/experiments/tokenization/lab-ui";
import { formatNumber } from "@/lib/embeddings/vector-math";
import { createPositionalEncodingMatrix, describeSinusoidalValue } from "@/lib/positional/sinusoidal";
import { EncodingHeatmap } from "./EncodingHeatmap";
import { SINUSOIDAL_LIMITS, type SinusoidalAction, type SinusoidalState } from "./lab-state";
import { Slider } from "./ui";

const n = (value: number, digits = 4) => formatNumber(value, digits);

/**
 * Sinusoidal Matrix explorer: the full encoding table for a chosen length and model dimension,
 * and the complete working of any one value. Every number comes from lib/positional/sinusoidal.ts.
 */
export function SinusoidalExplorer({ state, dispatch }: { state: SinusoidalState; dispatch: Dispatch<SinusoidalAction> }) {
  const { length, d, position, dimension } = state;
  const table = useMemo(() => createPositionalEncodingMatrix(length, d), [length, d]);
  const w = describeSinusoidalValue(position, dimension, d);
  const row = table[position] ?? [];
  const sinDimension = 2 * w.pair;
  const cosDimension = 2 * w.pair + 1;
  const hasCos = cosDimension < d;
  const cycles = length / w.wavelength;

  return (
    <div className="flex flex-col gap-6">
      <div className="grid gap-6 xl:grid-cols-[minmax(0,1.1fr)_minmax(0,1fr)] xl:items-start">
        <Panel title="Encoding matrix" headingId="sinusoidal-matrix-heading" aside={<Badge>Exact formula values</Badge>} description="Click a cell, or use the sliders, to see how its value is calculated.">
          <div className="grid gap-4 sm:grid-cols-2">
            <Slider label="Sequence length" value={length} min={SINUSOIDAL_LIMITS.length.min} max={SINUSOIDAL_LIMITS.length.max} onChange={(value) => dispatch({ type: "setLength", value })} />
            <Slider label="Model dimension d_model" value={d} min={SINUSOIDAL_LIMITS.d.min} max={SINUSOIDAL_LIMITS.d.max} onChange={(value) => dispatch({ type: "setD", value })} />
            <Slider label="Position pos" value={position} min={0} max={length - 1} onChange={(value) => dispatch({ type: "setPosition", value })} />
            <Slider label="Dimension" value={dimension} min={0} max={d - 1} onChange={(value) => dispatch({ type: "setDimension", value })} />
          </div>
          <EncodingHeatmap values={table} position={position} dimension={dimension} onSelect={(p, c) => dispatch({ type: "selectCell", position: p, dimension: c })} />
          <div>
            <button type="button" onClick={() => dispatch({ type: "reset" })} className={BUTTON.secondary}>
              Reset
            </button>
          </div>
        </Panel>

        <div className="flex min-w-0 flex-col gap-6">
          <Panel title={`PE(${position}, ${dimension})`} headingId="sinusoidal-value-heading" description={`Dimension ${dimension} is the ${w.fn === "sin" ? "sine" : "cosine"} of pair i = ${w.pair}.`}>
            <p className="rounded-lg bg-canvas px-3 py-2 font-mono text-[13px] leading-7 break-words text-fg">
              PE({position}, {dimension}) = {w.fn}(pos / 10000^(2i / d_model))
              <br />= {w.fn}({position} / 10000^({2 * w.pair} / {d}))
              <br />= {w.fn}({position} / {n(w.divisor, 3)})
              <br />= {w.fn}({n(w.angle)})
              <br />= <span className="font-semibold text-blue-300">{n(w.value)}</span>
            </p>
            <dl className="grid grid-cols-2 gap-2 sm:grid-cols-4">
              {[
                ["pair i", String(w.pair)],
                ["2i / d_model", n(w.exponent, 3)],
                ["ωᵢ (rad / position)", n(w.frequency, 5)],
                ["λᵢ (positions / cycle)", n(w.wavelength, 1)],
              ].map(([label, value]) => (
                <div key={label} className="rounded-xl border border-line bg-canvas px-3 py-2">
                  <dt className="text-xs text-muted">{label}</dt>
                  <dd className="font-mono text-sm font-semibold text-fg">{value}</dd>
                </div>
              ))}
            </dl>
            <p className="text-sm leading-6 text-muted">
              Pair {w.pair} ({hasCos ? `dimensions ${sinDimension} and ${cosDimension}` : `dimension ${sinDimension} only: d_model is odd, so the last sine has no cosine partner`}) turns {n(w.frequency, 5)} radians per position, so it repeats every{" "}
              {n(w.wavelength, 1)} positions: about {formatNumber(cycles, 2)} cycles over these {length} positions.
              {cycles < 0.25 ? " That is less than a quarter turn, so this column barely changes in the table." : ""}
            </p>
            <div className="grid grid-cols-2 gap-2 font-mono text-sm">
              <div className="rounded-xl border border-line px-3 py-2">
                <p className="text-xs text-muted">sin({n(w.angle)})</p>
                <p className="text-fg">{n(row[sinDimension] ?? 0)}</p>
                <p className="text-xs text-muted">dimension {sinDimension}</p>
              </div>
              <div className="rounded-xl border border-line px-3 py-2">
                <p className="text-xs text-muted">cos({n(w.angle)})</p>
                <p className="text-fg">{hasCos ? n(row[cosDimension] ?? 0) : "—"}</p>
                <p className="text-xs text-muted">{hasCos ? `dimension ${cosDimension}` : "not in the vector"}</p>
              </div>
            </div>
          </Panel>

          <Panel title={`The vector PE(${position})`} headingId="sinusoidal-vector-heading" description={`All ${d} values for position ${position}; the selected one is marked.`}>
            <ol aria-label={`PE(${position})`} className="grid grid-cols-2 gap-1.5 font-mono text-xs sm:grid-cols-4">
              {row.map((value, i) => (
                <li key={i} className={`flex justify-between gap-2 rounded-md border px-2 py-1 ${i === dimension ? "border-accent bg-accent/20 text-fg" : "border-line text-muted"}`}>
                  <span>
                    {i}
                    {i === dimension ? " ●" : ""}
                  </span>
                  <span>{n(value, 3)}</span>
                </li>
              ))}
            </ol>
            <Insight title="Fixed, not learned">
              Every model that uses this encoding with d_model = {d} has exactly these values. Left columns (high frequency) change quickly
              from row to row; right columns (low frequency) change slowly, so each position gets a different combination.
            </Insight>
          </Panel>
        </div>
      </div>
    </div>
  );
}
