import { useMemo, type Dispatch } from "react";
import { SeriesChart } from "@/components/learn/lesson/SeriesChart";
import { Badge, Panel } from "@/components/experiments/tokenization/Panel";
import { BUTTON, Insight } from "@/components/experiments/tokenization/lab-ui";
import { formatNumber } from "@/lib/embeddings/vector-math";
import { angularFrequency, describeSinusoidalValue, pairCount, sinusoidalValue, wavelength } from "@/lib/positional/sinusoidal";
import { FREQUENCY_LIMITS, type FrequencyAction, type FrequencyState } from "./lab-state";
import { Slider } from "./ui";

const n = (value: number, digits = 4) => formatNumber(value, digits);
const label = (dimension: number) => `dim ${dimension} (${dimension % 2 === 0 ? "sin" : "cos"})`;

/**
 * Frequency explorer: every sine/cosine pair's frequency and wavelength, and the chosen
 * dimensions drawn across positions. Values come from lib/positional/sinusoidal.ts.
 */
export function FrequencyExplorer({ state, dispatch }: { state: FrequencyState; dispatch: Dispatch<FrequencyAction> }) {
  const { d, selected, focus, span } = state;
  const focusWorking = describeSinusoidalValue(0, focus, d);
  const x = useMemo(() => Array.from({ length: span + 1 }, (_, i) => i), [span]);
  const series = useMemo(
    () => selected.map((dimension) => ({ label: label(dimension), values: x.map((position) => sinusoidalValue(position, dimension, d)) })),
    [selected, x, d],
  );
  const pairs = Array.from({ length: pairCount(d) }, (_, pair) => ({ pair, frequency: angularFrequency(pair, d), wavelength: wavelength(pair, d) }));
  const full = selected.length >= FREQUENCY_LIMITS.compared;

  return (
    <div className="flex flex-col gap-6">
      <div className="grid gap-6 xl:grid-cols-[minmax(0,1fr)_minmax(0,1.2fr)] xl:items-start">
        <Panel title="Pairs, frequencies and wavelengths" headingId="frequency-pairs-heading" aside={<Badge>Exact formula values</Badge>} description="Pick up to three dimensions to draw. The last one picked is described in detail.">
          <div className="grid gap-4 sm:grid-cols-2">
            <Slider label="Model dimension d_model" value={d} min={FREQUENCY_LIMITS.d.min} max={FREQUENCY_LIMITS.d.max} step={2} onChange={(value) => dispatch({ type: "setD", value })} />
            <Slider label="Positions shown" value={span} min={FREQUENCY_LIMITS.span.min} max={FREQUENCY_LIMITS.span.max} display={`0–${span}`} onChange={(value) => dispatch({ type: "setSpan", value })} />
          </div>
          <div role="region" aria-label="Frequency of every pair" tabIndex={0} className="max-h-96 overflow-auto rounded-xl border border-line focus-visible:outline-2 focus-visible:outline-accent">
            <table className="w-full min-w-max border-collapse text-left text-sm">
              <thead className="sticky top-0 bg-canvas">
                <tr>
                  <th scope="col" className="px-3 py-2 font-medium text-fg">Pair i</th>
                  <th scope="col" className="px-3 py-2 font-medium text-fg">Draw</th>
                  <th scope="col" className="px-3 py-2 text-right font-medium text-fg">ωᵢ</th>
                  <th scope="col" className="px-3 py-2 text-right font-medium text-fg">λᵢ</th>
                </tr>
              </thead>
              <tbody>
                {pairs.map(({ pair, frequency, wavelength: lambda }) => (
                  <tr key={pair} className={`border-t border-line ${focusWorking.pair === pair ? "bg-accent/15" : ""}`}>
                    <th scope="row" className="px-3 py-1.5 font-mono font-medium text-fg">{pair}</th>
                    <td className="px-3 py-1.5">
                      <span className="flex gap-1.5">
                        {[2 * pair, 2 * pair + 1].map((dimension) => {
                          const on = selected.includes(dimension);
                          return (
                            <button
                              key={dimension}
                              type="button"
                              aria-pressed={on}
                              disabled={!on && full}
                              onClick={() => dispatch({ type: "toggle", dimension })}
                              className={`rounded-md border px-2 py-0.5 font-mono text-xs focus-visible:outline-2 focus-visible:outline-accent disabled:cursor-not-allowed disabled:opacity-40 ${
                                on ? "border-accent bg-accent/25 text-fg" : "border-line text-muted hover:bg-canvas"
                              }`}
                            >
                              {label(dimension)}
                            </button>
                          );
                        })}
                      </span>
                    </td>
                    <td className="px-3 py-1.5 text-right font-mono text-muted">{n(frequency, 5)}</td>
                    <td className="px-3 py-1.5 text-right font-mono text-muted">{n(lambda, 1)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
          <p className="text-xs text-muted">
            ωᵢ = 1 / 10000^(2i / d_model) radians per position; λᵢ = 2π / ωᵢ positions per cycle. {full ? "Three dimensions are drawn; unselect one to pick another." : ""}
          </p>
        </Panel>

        <div className="flex min-w-0 flex-col gap-6">
          <Panel title={`Dimension ${focus}`} headingId="frequency-focus-heading" description={`The ${focusWorking.fn === "sin" ? "sine" : "cosine"} of pair ${focusWorking.pair}.`}>
            <div role="group" aria-label="Describe dimension" className="flex flex-wrap gap-2">
              {selected.map((dimension) => (
                <button key={dimension} type="button" aria-pressed={dimension === focus} onClick={() => dispatch({ type: "focus", dimension })} className={dimension === focus ? BUTTON.primary : BUTTON.secondary}>
                  {label(dimension)}
                </button>
              ))}
            </div>
            <dl className="grid grid-cols-2 gap-2 sm:grid-cols-4">
              {[
                ["pair i", String(focusWorking.pair)],
                ["ωᵢ (rad / position)", n(focusWorking.frequency, 5)],
                ["λᵢ (positions)", n(focusWorking.wavelength, 1)],
                [`cycles in 0–${span}`, formatNumber(span / focusWorking.wavelength, 2)],
              ].map(([term, value]) => (
                <div key={term} className="rounded-xl border border-line bg-canvas px-3 py-2">
                  <dt className="text-xs text-muted">{term}</dt>
                  <dd className="font-mono text-sm font-semibold text-fg">{value}</dd>
                </div>
              ))}
            </dl>
            <p className="text-sm leading-6 text-muted">
              PE(pos, {focus}) = {focusWorking.fn}(pos × {n(focusWorking.frequency, 5)}). It takes {n(focusWorking.wavelength, 1)} positions to repeat, so
              {focusWorking.wavelength < 13
                ? " neighbouring positions differ a lot: useful for telling adjacent tokens apart."
                : focusWorking.wavelength > span * 4
                  ? ` over positions 0–${span} it barely moves: useful for telling far-apart regions apart, not neighbours.`
                  : " it separates positions a few to a few dozen apart."}
            </p>
          </Panel>

          <SeriesChart
            id="frequency-waves"
            caption={`Selected dimensions across positions 0–${span} (d_model = ${d})`}
            xLabel="Position"
            yLabel="Value"
            x={x}
            series={series}
            yRange={[-1, 1]}
            note="Positions are whole numbers: each value exists only at a whole position, and the lines join them. Dots are drawn when 64 or fewer positions are shown."
          />
        </div>
      </div>

      <Insight title="Why so many frequencies?">
        A fast wave alone repeats every few positions, so far-apart positions can look alike; a slow wave alone barely changes between
        neighbours. Together, the {pairCount(d)} pairs give every position a distinct combination, like the hands of a clock.
      </Insight>
    </div>
  );
}
