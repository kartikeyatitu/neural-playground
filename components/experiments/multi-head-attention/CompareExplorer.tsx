"use client";

import { useMemo, type Dispatch } from "react";
import { percent } from "@/components/attention/format";
import { ComputeError, ResetButton } from "@/components/experiments/self-attention/controls";
import { tokenLabels } from "@/components/experiments/self-attention/matrix-edit";
import { Badge, Panel } from "@/components/experiments/tokenization/Panel";
import { Insight } from "@/components/experiments/tokenization/lab-ui";
import { WeightBars } from "@/components/multi-head/figures/patterns";
import { headStyle, tint } from "@/components/multi-head/palette";
import { HeadName, MathText, Scroll, ToggleGroup, WeightGrid } from "@/components/multi-head/ui";
import { COMPARE_PRESETS, MAX_TOKENS, WEIGHT_SOURCES } from "@/content/experiments/multi-head-attention/presets";
import { compareView, type CompareAction, type CompareState } from "./compare-state";
import { HEAD_COUNTS } from "./head-state";
import { headOptions, number, OptionGroup, PresetPicker, TokenArcs, tokenOptions } from "./lab-ui";

/** Entropy of every query in every head, as grouped bars against the largest possible value. */
function EntropyChart({ entropy, maxEntropy, tokens, query }: { entropy: readonly (readonly number[])[]; maxEntropy: readonly number[]; tokens: readonly string[]; query: number }) {
  const top = Math.max(1, ...maxEntropy);
  const groupWidth = 12 * entropy.length + 14;
  const left = 52;
  const width = Math.max(320, groupWidth * tokens.length + left + 10);
  const height = 150;
  const y = (bits: number) => 120 - (bits / top) * 100;
  // Capped at 1.3 × the viewBox width, so labels render near 13–14 px however wide the panel is.
  return (
    <svg viewBox={`0 0 ${width} ${height}`} className="w-full" style={{ maxWidth: width * 1.3, minWidth: width * 0.8 }} role="img" aria-label={`Entropy in bits per query and head: ${tokens.map((t, i) => `${t}: ${entropy.map((rows, h) => `head ${h + 1} ${number(rows[i] ?? 0)}`).join(", ")} (max ${number(maxEntropy[i] ?? 0)})`).join("; ")}`}>
      <line x1={left - 6} x2={width - 6} y1={120} y2={120} stroke="#475569" />
      <line x1={left - 6} x2={left - 6} y1={18} y2={120} stroke="#475569" />
      <text x={left - 10} y={y(top) + 4} textAnchor="end" className="fill-muted font-mono text-[10px]">
        {number(top)}
      </text>
      <text x={left - 10} y={10} textAnchor="end" className="fill-muted font-mono text-[10px]">
        bits
      </text>
      <text x={left - 10} y={123} textAnchor="end" className="fill-muted font-mono text-[10px]">
        0
      </text>
      {tokens.map((token, i) => {
        const x0 = left + i * groupWidth;
        return (
          <g key={token}>
            {i === query && <rect x={x0 - 4} y={14} width={groupWidth - 4} height={124} rx={4} fill="#3b82f6" fillOpacity={0.12} />}
            <line x1={x0 - 2} x2={x0 + 12 * entropy.length} y1={y(maxEntropy[i] ?? 0)} y2={y(maxEntropy[i] ?? 0)} stroke="#e2e8f0" strokeDasharray="3 3" strokeOpacity={0.7} />
            {entropy.map((rows, h) => (
              <rect key={h} x={x0 + h * 12} y={y(rows[i] ?? 0)} width={10} height={120 - y(rows[i] ?? 0)} fill={headStyle(h).hex} className="motion-safe:transition-all motion-safe:duration-500" />
            ))}
            <text x={x0 + (12 * entropy.length) / 2} y={136} textAnchor="middle" className={`font-mono text-[11px] ${i === query ? "fill-fg" : "fill-muted"}`}>
              {token}
            </text>
          </g>
        );
      })}
    </svg>
  );
}

/** h × h grid of mean |A_a − A_b|; buttons pick the pair shown in detail. */
function DifferenceMatrix({ values, headA, headB, onSelect }: { values: readonly (readonly number[])[]; headA: number; headB: number; onSelect: (a: number, b: number) => void }) {
  const top = Math.max(1e-9, ...values.flat());
  return (
    <table className="border-collapse font-mono text-xs">
      <caption className="sr-only">Mean absolute difference between every pair of heads&rsquo; weights. Press a cell to compare that pair.</caption>
      <thead>
        <tr>
          <td />
          {values.map((_, b) => (
            <th key={b} scope="col" className="px-1 pb-1 font-normal">
              <HeadName head={b} className="text-[10px]" />
            </th>
          ))}
        </tr>
      </thead>
      <tbody>
        {values.map((row, a) => (
          <tr key={a}>
            <th scope="row" className="pr-2 text-left font-normal">
              <HeadName head={a} className="text-[10px]" />
            </th>
            {row.map((d, b) => (
              <td key={b} className="p-0.5">
                <button
                  type="button"
                  disabled={a === b}
                  aria-pressed={a === headA && b === headB}
                  aria-label={`Head ${a + 1} versus head ${b + 1}: mean difference ${number(d, 3)}`}
                  onClick={() => onSelect(a, b)}
                  className={`h-9 w-14 rounded tabular-nums focus-visible:outline-2 focus-visible:outline-accent disabled:cursor-default ${a === headA && b === headB ? "outline-2 outline-fg" : ""}`}
                  style={{ backgroundColor: tint("#60a5fa", 0.08 + 0.8 * (d / top)) }}
                >
                  {number(d, 2)}
                </button>
              </td>
            ))}
          </tr>
        ))}
      </tbody>
    </table>
  );
}

/** Explorer 4: every head of the same layer on the same tokens, measured side by side. */
export function CompareExplorer({ state, dispatch }: { state: CompareState; dispatch: Dispatch<CompareAction> }) {
  const view = useMemo(() => compareView(state), [state]);
  const tokens = tokenLabels(state.n);
  const source = WEIGHT_SOURCES.find((s) => s.value === state.source);

  return (
    <div className="flex flex-col gap-6">
      <Panel title="1. Sequence, heads and weights" headingId="mh-compare-config" aside={<Badge>{state.source === "lesson" ? "Hand-made weights" : "Synthetic weights"}</Badge>} description={<MathText text={source?.description ?? ""} />}>
        <PresetPicker presets={COMPARE_PRESETS} current={state.preset} onSelect={(id) => dispatch({ type: "loadPreset", id })} />
        <div className="flex flex-wrap gap-x-6 gap-y-3">
          <OptionGroup label="Tokens n" options={Array.from({ length: MAX_TOKENS - 1 }, (_, i) => ({ value: i + 2, label: String(i + 2) }))} value={state.n} onChange={(n) => dispatch({ type: "setLength", n })} />
          <OptionGroup label="Heads h" options={HEAD_COUNTS.filter((h) => h > 1).map((value) => ({ value, label: String(value) }))} value={state.heads} onChange={(heads) => dispatch({ type: "setHeads", heads })} />
          <OptionGroup label="Weights" options={WEIGHT_SOURCES.map((s) => ({ value: s.value, label: s.label }))} value={state.source} onChange={(value) => dispatch({ type: "setSource", source: value })} />
          <OptionGroup
            label="Causal mask"
            options={[
              { value: "off", label: "Off" },
              { value: "on", label: "On" },
            ]}
            value={state.causal ? "on" : "off"}
            onChange={(value) => dispatch({ type: "setCausal", causal: value === "on" })}
          />
        </div>
        <ToggleGroup label="Query" options={tokenOptions(tokens)} value={state.query} onChange={(query) => dispatch({ type: "selectQuery", query })} />
        <ResetButton onReset={() => dispatch({ type: "reset" })} />
      </Panel>

      {!view.ok ? (
        <ComputeError message={view.message} />
      ) : (
        <>
          <Panel title="2. Every head's weights" headingId="mh-compare-heatmaps" description={<MathText text="Rows are queries, columns are keys; the selected query is outlined. Each head runs its own softmax, so each row sums to 1 in every head." />}>
            <div className="grid gap-4 lg:grid-cols-2">
              {view.value.result.heads.map((head) => (
                <div key={head.head} className="flex min-w-0 flex-col gap-2">
                  <HeadName head={head.head} className="text-sm" />
                  <Scroll label={`Head ${head.head + 1} weights`}>
                    <WeightGrid label={`Head ${head.head + 1}`} tokens={tokens} weights={head.weights} hex={headStyle(head.head).hex} selectedRow={state.query} allowed={head.allowed} />
                  </Scroll>
                </div>
              ))}
            </div>
          </Panel>

          <Panel title={`3. Where ${tokens[state.query]} looks, in each head`} headingId="mh-compare-arcs" description={<MathText text="The same query, the same keys, different weights: arc width and opacity grow with the weight." />}>
            <div className="grid gap-4 lg:grid-cols-2">
              {view.value.result.heads.map((head) => (
                <div key={head.head} className="flex min-w-0 flex-col gap-2 rounded-xl border border-line bg-canvas/40 p-3">
                  <HeadName head={head.head} className="text-sm" />
                  <TokenArcs tokens={tokens} weights={head.weights[state.query] ?? []} allowed={head.allowed[state.query] ?? []} query={state.query} hex={headStyle(head.head).hex} label={`Head ${head.head + 1}`} />
                  <WeightBars tokens={tokens} weights={head.weights[state.query] ?? []} hex={headStyle(head.head).hex} label={`Head ${head.head + 1}: weights of ${tokens[state.query]}`} />
                </div>
              ))}
            </div>
          </Panel>

          <Panel title="4. How spread out is each head?" headingId="mh-compare-entropy" description={<MathText text="Entropy in bits: 0 when all weight is on one key; log₂(allowed keys) (dashed line) when it is spread evenly." />}>
            <Scroll label="Entropy chart">
              <EntropyChart entropy={view.value.entropy} maxEntropy={view.value.maxEntropy} tokens={tokens} query={state.query} />
            </Scroll>
            <ul className="flex flex-wrap gap-x-6 gap-y-1 text-xs text-muted">
              {view.value.entropy.map((rows, h) => (
                <li key={h}>
                  <HeadName head={h} />: {tokens[state.query]} {number(rows[state.query] ?? 0, 2)} bits of {number(view.value.maxEntropy[state.query] ?? 0, 2)}; top key {tokens[view.value.topKey[h]?.[state.query] ?? 0]} (
                  {percent(view.value.result.heads[h]?.weights[state.query]?.[view.value.topKey[h]?.[state.query] ?? 0] ?? 0)})
                </li>
              ))}
            </ul>
          </Panel>

          <Panel title="5. How different are two heads?" headingId="mh-compare-difference" description={<MathText text="The mean of |A_a − A_b| over every cell: 0 when two heads attend identically, up to 1 when each query's weight sits on different keys." />}>
            <div className="flex flex-wrap items-start gap-6">
              <Scroll label="Pairwise differences">
                <DifferenceMatrix values={view.value.meanDifference} headA={state.headA} headB={state.headB} onSelect={(headA, headB) => dispatch({ type: "selectPair", headA, headB })} />
              </Scroll>
              <div className="flex min-w-0 flex-col gap-2">
                <p className="text-sm text-fg">
                  |A<sub>{state.headA + 1}</sub> − A<sub>{state.headB + 1}</sub>| cell by cell
                </p>
                <Scroll label="Cell-by-cell difference of the selected pair">
                  <WeightGrid label="Difference" tokens={tokens} weights={view.value.difference} hex="#60a5fa" selectedRow={state.query} />
                </Scroll>
              </div>
            </div>
            <ToggleGroup label="Compare" options={headOptions(state.heads)} value={state.headA} onChange={(headA) => dispatch({ type: "selectPair", headA, headB: headA === state.headB ? (headA + 1) % state.heads : state.headB })} />
          </Panel>

          <Insight title="What these measures can and cannot tell you">
            Entropy and differences describe these particular weights on these tokens. Here the weights are {state.source === "lesson" ? "hand-made, with the two heads' difference built in on purpose" : "synthetic, generated from a fixed seed"}, so
            the patterns carry no meaning. In trained models, heads also differ, but a head&rsquo;s pattern on a few examples does not reveal a fixed role, and a focused head is not
            necessarily more important than a spread-out one.
          </Insight>
        </>
      )}
    </div>
  );
}
