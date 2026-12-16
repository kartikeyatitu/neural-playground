import { useMemo, type Dispatch } from "react";
import { VectorCanvas } from "@/components/experiments/shared/VectorCanvas";
import { Badge, Panel } from "@/components/experiments/tokenization/Panel";
import { BUTTON, Insight, StatList, pillClass } from "@/components/experiments/tokenization/lab-ui";
import { ROPE_PRESETS } from "@/content/experiments/positional-encoding/presets";
import { angleArc, type PlotFrame } from "@/lib/embeddings/plot-geometry";
import { formatNumber } from "@/lib/embeddings/vector-math";
import { calculateAttentionScore, ropeAttentionScore, ropeWorking, scoresMatch } from "@/lib/positional/rope";
import {
  MAX_ROPE_POSITION,
  MAX_SHIFT,
  ROPE_BASES,
  ROPE_DIMENSIONS,
  shiftRows,
  type RopeAction,
  type RopeState,
} from "./rope-state";
import { IntegerInput, OptionGroup, Slider, VectorEditor } from "./ui";

/** Coordinates are at most ±2, so a pair is at most 2√2 ≈ 2.83 long: it always fits ±3. */
const FRAME: PlotFrame = { size: 360, padding: 26, min: -3, max: 3 };
const n = (value: number, digits = 4) => formatNumber(value, digits);
const pairText = (p: readonly [number, number]) => `(${n(p[0], 2)}, ${n(p[1], 2)})`;

/**
 * RoPE explorer: rotate a query and a key by their positions, pair by pair, and watch the attention
 * score depend only on the offset n − m. Every number comes from lib/positional/rope.ts.
 */
export function RopeExplorer({ state, dispatch }: { state: RopeState; dispatch: Dispatch<RopeAction> }) {
  const { query, key, m, n: keyPosition, base, pairing, pair, d, shift } = state;
  const working = useMemo(() => ropeWorking(query, key, m, keyPosition, { base, pairing }), [query, key, m, keyPosition, base, pairing]);
  const selected = working.pairs[pair] ?? working.pairs[0];
  const shifted = shiftRows(state).map((row) => ({ ...row, score: ropeAttentionScore(query, key, row.m, row.n, { base, pairing }) }));
  const keyOnly = ropeAttentionScore(query, key, m, keyPosition + shift, { base, pairing });
  const allMatch = shifted.every((row) => scoresMatch(row.score, working.score));

  const point = (p: readonly [number, number]) => ({ x: p[0], y: p[1] });
  const arc = selected ? angleArc(FRAME, point(selected.queryAfter), point(selected.keyAfter), 34) : null;
  const description = selected
    ? `Pair ${selected.pair}: q from ${pairText(selected.queryBefore)} rotated by ${n(selected.queryAngle, 3)} radians to ${pairText(selected.queryAfter)}; k from ${pairText(selected.keyBefore)} rotated by ${n(selected.keyAngle, 3)} radians to ${pairText(selected.keyAfter)}. Rotated vectors are dashed.`
    : "";

  return (
    <div className="flex flex-col gap-6">
      <div className="grid gap-6 xl:grid-cols-[minmax(0,1fr)_minmax(0,1fr)] xl:items-start">
        <Panel title="1. Query, key and positions" headingId="rope-inputs-heading" aside={<Badge>Educational values</Badge>} description="Edit q and k (each coordinate between −2 and 2), and the positions m and n.">
          <div role="group" aria-label="Example vectors" className="flex flex-wrap gap-2">
            {ROPE_PRESETS.map((preset) => (
              <button key={preset.id} type="button" aria-pressed={state.preset === preset.id} onClick={() => dispatch({ type: "loadPreset", id: preset.id })} className={pillClass(state.preset === preset.id)}>
                {preset.label}
              </button>
            ))}
          </div>
          <OptionGroup label="Dimension d (per head)" options={ROPE_DIMENSIONS.map((value) => ({ value, label: String(value) }))} value={d} onChange={(value) => dispatch({ type: "setD", d: value })} />
          <VectorEditor name="q (query)" values={query} tone="a" onInput={(index, raw) => dispatch({ type: "setCoordinate", vector: "query", index, raw })} />
          <VectorEditor name="k (key)" values={key} tone="b" onInput={(index, raw) => dispatch({ type: "setCoordinate", vector: "key", index, raw })} />
          <div className="flex flex-wrap gap-4">
            <IntegerInput label="Query position m" value={m} min={0} max={MAX_ROPE_POSITION} onChange={(value) => dispatch({ type: "setPosition", which: "m", value })} />
            <IntegerInput label="Key position n" value={keyPosition} min={0} max={MAX_ROPE_POSITION} onChange={(value) => dispatch({ type: "setPosition", which: "n", value })} />
          </div>
          <OptionGroup label="Frequency base" options={ROPE_BASES.map((value) => ({ value, label: value === 10_000 ? "10000 (standard)" : String(value) }))} value={base} onChange={(value) => dispatch({ type: "setBase", base: value })} />
          <OptionGroup
            label="Pair layout"
            options={[
              { value: "interleaved", label: "Interleaved (x₀,x₁), (x₂,x₃)…" },
              { value: "split-half", label: "Split-half (xᵢ, xᵢ₊d/2)" },
            ]}
            value={pairing}
            onChange={(value) => dispatch({ type: "setPairing", pairing: value })}
          />
          <p className="text-xs leading-5 text-muted">
            θᵢ = base^(−2i / d). A smaller base makes the slow pairs turn visibly; models choose their base in training (Llama 3, for example, uses 500,000), and
            the layout must match the one the model was trained with.
          </p>
          <div>
            <button type="button" onClick={() => dispatch({ type: "reset" })} className={BUTTON.secondary}>
              Reset
            </button>
          </div>
        </Panel>

        <Panel title={`2. Pair ${pair} in 2D`} headingId="rope-plot-heading" aside={<Badge>One 2D slice</Badge>} description="Solid: before rotation. Dashed: after. α is the angle between the rotated query and key.">
          <OptionGroup label="Pair drawn" options={working.pairs.map((p) => ({ value: p.pair, label: `pair ${p.pair} (x${p.indices[0]}, x${p.indices[1]})` }))} value={pair} onChange={(value) => dispatch({ type: "setPair", pair: value })} />
          {selected && (
            <>
              <VectorCanvas
                id="rope-plot"
                frame={FRAME}
                vectors={[
                  { name: "q", ...point(selected.queryBefore), tone: "a" },
                  { name: "k", ...point(selected.keyBefore), tone: "b" },
                  { name: "q′", ...point(selected.queryAfter), tone: "a", dashed: true },
                  { name: "k′", ...point(selected.keyAfter), tone: "b", dashed: true },
                ]}
                arc={arc}
                arcLabel="α"
                projection={null}
                description={description}
              />
              <dl className="grid grid-cols-2 gap-x-4 gap-y-1 font-mono text-xs sm:grid-cols-4">
                <div><dt className="text-muted">θ{pair}</dt><dd className="text-fg">{n(selected.theta, 5)}</dd></div>
                <div><dt className="text-muted">q turns m·θ</dt><dd className="text-blue-300">{n(selected.queryAngle, 3)} rad</dd></div>
                <div><dt className="text-muted">k turns n·θ</dt><dd className="text-amber-200">{n(selected.keyAngle, 3)} rad</dd></div>
                <div><dt className="text-muted">this pair adds</dt><dd className="text-fg">{n(selected.contribution)}</dd></div>
              </dl>
            </>
          )}
          <Insight title={d === 2 ? "With d = 2, this is the whole vector" : "A slice, not the whole vector"}>
            {d === 2
              ? "There is only one pair, so the plot shows every coordinate. Real heads have dozens of pairs, each turning at its own speed."
              : `This plot shows two of the ${d} coordinates. The other ${d / 2 - 1 === 1 ? "pair turns" : `${d / 2 - 1} pairs turn`} by their own angles at the same time, and the score adds up every pair's contribution (table below).`}
          </Insight>
        </Panel>
      </div>

      <Panel title="3. Every pair, before and after" headingId="rope-pairs-heading" description="Each pair turns by position × θᵢ; the products of the rotated pairs add up to the score.">
        <div role="region" aria-label="Rotation of every pair" tabIndex={0} className="overflow-x-auto rounded-xl border border-line focus-visible:outline-2 focus-visible:outline-accent">
          <table className="w-full min-w-max border-collapse text-right font-mono text-sm">
            <thead className="bg-canvas">
              <tr>
                {["Pair", "Coordinates", "θᵢ", "m·θᵢ", "n·θᵢ", "q pair → q′ pair", "k pair → k′ pair", "q′·k′ for this pair"].map((heading) => (
                  <th key={heading} scope="col" className="px-3 py-2 text-left font-sans font-medium text-fg">{heading}</th>
                ))}
              </tr>
            </thead>
            <tbody>
              {working.pairs.map((p) => (
                <tr key={p.pair} className={`border-t border-line ${p.pair === pair ? "bg-accent/15" : ""}`}>
                  <th scope="row" className="px-3 py-2 text-left text-fg">{p.pair}</th>
                  <td className="px-3 py-2 text-left text-muted">x{p.indices[0]}, x{p.indices[1]}</td>
                  <td className="px-3 py-2 text-left text-muted">{n(p.theta, 5)}</td>
                  <td className="px-3 py-2 text-left text-muted">{n(p.queryAngle, 3)}</td>
                  <td className="px-3 py-2 text-left text-muted">{n(p.keyAngle, 3)}</td>
                  <td className="px-3 py-2 text-left text-blue-300">{pairText(p.queryBefore)} → {pairText(p.queryAfter)}</td>
                  <td className="px-3 py-2 text-left text-amber-200">{pairText(p.keyBefore)} → {pairText(p.keyAfter)}</td>
                  <td className="px-3 py-2 text-left text-fg">{n(p.contribution)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
        <StatList
          label="Attention scores"
          stats={[
            { label: "q · k (no rotation)", value: n(working.plainScore), hint: "positions ignored" },
            { label: "q′ · k′ (with RoPE)", value: n(working.score), hint: "sum of the pair column" },
            { label: "offset n − m", value: formatNumber(working.offset, 0), hint: "all the score sees" },
            { label: "q′ · k′ / √d", value: n(calculateAttentionScore(working.query, working.key, { scaled: true })), hint: "scaled, as in attention" },
          ]}
        />
      </Panel>

      <Panel title="4. Move both positions together" headingId="rope-shift-heading" aside={<Badge>{allMatch ? "Score unchanged" : "Score changed"}</Badge>} description="Add the same shift s to m and n. The offset stays the same, and so does the score.">
        <Slider label="Shift s" value={shift} min={0} max={MAX_SHIFT} onChange={(value) => dispatch({ type: "setShift", value })} />
        <div role="region" aria-label="Scores under a common shift" tabIndex={0} className="overflow-x-auto rounded-xl border border-line focus-visible:outline-2 focus-visible:outline-accent">
          <table className="w-full min-w-max border-collapse text-left font-mono text-sm">
            <thead className="bg-canvas">
              <tr>
                {["Shift", "Query at", "Key at", "Offset", "Score q′ · k′", "Same as unshifted?"].map((heading) => (
                  <th key={heading} scope="col" className="px-3 py-2 font-sans font-medium text-fg">{heading}</th>
                ))}
              </tr>
            </thead>
            <tbody>
              {shifted.map((row) => {
                const same = scoresMatch(row.score, working.score);
                return (
                  <tr key={row.shift} className={`border-t border-line ${row.shift === shift ? "bg-accent/15" : ""}`}>
                    <th scope="row" className="px-3 py-2 font-medium text-fg">{row.shift}</th>
                    <td className="px-3 py-2 text-muted">{row.m}</td>
                    <td className="px-3 py-2 text-muted">{row.n}</td>
                    <td className="px-3 py-2 text-muted">{formatNumber(row.n - row.m, 0)}</td>
                    <td className="px-3 py-2 text-fg">{n(row.score)}</td>
                    <td className={`px-3 py-2 font-sans ${same ? "text-emerald-300" : "text-amber-200"}`}>{same ? "yes" : "no"}</td>
                  </tr>
                );
              })}
              <tr className="border-t-2 border-line">
                <th scope="row" className="px-3 py-2 font-sans font-medium text-fg">key only</th>
                <td className="px-3 py-2 text-muted">{m}</td>
                <td className="px-3 py-2 text-muted">{keyPosition + shift}</td>
                <td className="px-3 py-2 text-muted">{formatNumber(keyPosition + shift - m, 0)}</td>
                <td className="px-3 py-2 text-fg">{n(keyOnly)}</td>
                <td className={`px-3 py-2 font-sans ${scoresMatch(keyOnly, working.score) ? "text-emerald-300" : "text-amber-200"}`}>
                  {scoresMatch(keyOnly, working.score) ? "yes" : "no: the offset changed"}
                </td>
              </tr>
            </tbody>
          </table>
        </div>
        <Insight title="Why the score ignores where the pair sits">
          q′ · k′ = q · R((n − m)θ) k: rotating q by mθ and k by nθ leaves only their difference in the dot product. Moving both by s cancels out; moving
          only the key changes the offset, so the score changes.
        </Insight>
      </Panel>
    </div>
  );
}
