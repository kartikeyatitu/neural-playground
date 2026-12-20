"use client";

import { useId, useMemo, useState, type Dispatch } from "react";
import { percent } from "@/components/attention/format";
import { ComputeError, PaddingToggles, ResetButton } from "@/components/experiments/self-attention/controls";
import { Badge, Panel } from "@/components/experiments/tokenization/Panel";
import { Insight } from "@/components/experiments/tokenization/lab-ui";
import { OptionGroup } from "@/components/experiments/multi-head-attention/lab-ui";
import { Distribution, LlmFigureSwitch, TONES } from "@/components/llm/LlmFigureSwitch";
import { headStyle } from "@/components/multi-head/palette";
import { GroupedTensor, MathText, MiniMatrix, Scroll, ToggleGroup, WeightGrid } from "@/components/multi-head/ui";
import { FIG_FAMILIES } from "@/content/transformer-architectures/lesson-figures";
import type { TensorData } from "@/content/lessons/types";
import {
  MAX_ARCH_TOKENS,
  VOCAB,
  crossView,
  decoderView,
  encDecView,
  encoderView,
  familyView,
  labels,
  maskView,
  type CrossAction,
  type CrossState,
  type Family,
  type FamilyState,
  type ForwardAction,
  type ForwardState,
  type MaskAction,
  type MaskState,
  type Sequence,
  type SequenceAction,
} from "./state";

const D8 = Array.from({ length: 8 }, (_, i) => `d${i}`);
const tensor = (name: string, values: readonly (readonly number[])[], rows: readonly string[], cols: readonly string[] = D8, digits = 2): TensorData => ({ name, values, rowLabels: rows, columnLabels: cols, digits });

/** One native <select> per position: accessible, keyboard-friendly, and limited to the vocabulary. */
function SequenceEditor({ label, sequence, onChange, min = 1, padding = true }: { label: string; sequence: Sequence; onChange: (action: SequenceAction) => void; min?: number; padding?: boolean }) {
  const id = useId();
  return (
    <fieldset className="flex min-w-0 flex-col gap-2">
      <legend className="mb-1 text-sm font-medium text-fg">{label}</legend>
      <div className="flex flex-wrap items-end gap-1.5">
        {sequence.tokens.map((token, i) => (
          <label key={i} className="flex flex-col gap-0.5 text-[10px] text-muted" htmlFor={`${id}-${i}`}>
            {i}
            <select id={`${id}-${i}`} value={token} onChange={(e) => onChange({ type: "set", index: i, token: Number(e.target.value) })} className="rounded-lg border border-line bg-canvas px-1.5 py-1 font-mono text-xs text-fg focus-visible:outline-2 focus-visible:outline-accent">
              {VOCAB.map((word, v) => (
                <option key={word} value={v}>
                  {word}
                </option>
              ))}
            </select>
          </label>
        ))}
      </div>
      <OptionGroup label="Length" options={Array.from({ length: MAX_ARCH_TOKENS - min + 1 }, (_, i) => ({ value: i + min, label: String(i + min) }))} value={sequence.tokens.length} onChange={(n) => onChange({ type: "length", n })} />
      {padding && <PaddingToggles labels={labels(sequence.tokens)} padding={sequence.real} onToggle={(index) => onChange({ type: "toggleReal", index })} />}
    </fieldset>
  );
}

// ── 1. Families ─────────────────────────────────────────────────────────────────

export function FamiliesExplorer({ state, dispatch }: { state: FamilyState; dispatch: Dispatch<{ type: "family"; family: Family }> }) {
  const view = useMemo(() => familyView(state), [state]);
  return (
    <div className="flex flex-col gap-6">
      <LlmFigureSwitch figure={FIG_FAMILIES} />
      <Panel title="Real tensor shapes, stage by stage" headingId="ta-fam-shapes" aside={<Badge>Synthetic model</Badge>} description="One forward pass of the chosen family on the example sequences (source: “the cat sat on the mat <pad>”, target: “<bos> a cat sat”).">
        <OptionGroup label="Family" options={[{ value: "encoder-only", label: "Encoder-only" }, { value: "decoder-only", label: "Decoder-only" }, { value: "encoder-decoder", label: "Encoder–decoder" }]} value={state.family} onChange={(family) => dispatch({ type: "family", family })} />
        {!view.ok ? (
          <ComputeError message={view.message} />
        ) : (
          <ol className="flex flex-col gap-1.5">
            {view.value.map((row, i) => (
              <li key={`${row.stage}-${i}`} className="grid grid-cols-[1.5rem_minmax(9rem,14rem)_6rem_1fr] items-baseline gap-2 rounded-lg border border-line bg-canvas/40 px-3 py-1.5 text-sm max-sm:grid-cols-[1.5rem_1fr_5rem]">
                <span className="font-mono text-xs text-muted">{i + 1}</span>
                <span className="text-fg">{row.stage}</span>
                <span className="font-mono text-xs whitespace-nowrap text-blue-300">{row.shape}</span>
                <span className="text-xs text-muted max-sm:col-span-3 max-sm:pl-8">{row.note}</span>
              </li>
            ))}
          </ol>
        )}
      </Panel>
    </div>
  );
}

// ── 2. Masks ────────────────────────────────────────────────────────────────────

export function MasksExplorer({ state, dispatch }: { state: MaskState; dispatch: Dispatch<MaskAction> }) {
  const view = useMemo(() => maskView(state), [state]);
  const tokenLabels = labels(state.sequence.tokens);
  return (
    <div className="flex flex-col gap-6">
      <Panel title="1. Sequence and mask" headingId="ta-mask-config" description="Choose tokens, mark padding, and pick a mask. The weights below come from the first decoder block's attention weights with that mask.">
        <SequenceEditor label="Tokens" sequence={state.sequence} onChange={(action) => dispatch(action)} min={2} />
        <OptionGroup
          label="Mask"
          options={[
            { value: "bidirectional", label: "Bidirectional (encoder)" },
            { value: "causal", label: "Causal (decoder)" },
            { value: "prefix", label: "Prefix LM" },
            { value: "window", label: "Sliding window (3)" },
          ]}
          value={state.kind}
          onChange={(kind) => dispatch({ type: "kind", kind })}
        />
        {state.kind === "prefix" && <ToggleGroup label="Prefix ends at" options={tokenLabels.map((t, i) => ({ label: t, value: i }))} value={state.prefix} onChange={(prefix) => dispatch({ type: "prefix", prefix })} />}
        <ResetButton onReset={() => dispatch({ type: "reset" })} />
      </Panel>
      {!view.ok ? (
        <ComputeError message={view.message} />
      ) : (
        <Panel title="2. Mask and resulting weights" headingId="ta-mask-weights" description="Blocked cells are ✗ and get exactly 0 weight; rows with no allowed key are flagged.">
          <div className="grid gap-4 lg:grid-cols-2">
            {view.value.weights.map((w, h) => (
              <div key={h} className="flex min-w-0 flex-col gap-1">
                <p className="text-xs" style={{ color: headStyle(h).hex }}>
                  Head {h + 1}
                </p>
                <Scroll label={`Head ${h + 1} weights`}>
                  <WeightGrid label={`Head ${h + 1}`} tokens={tokenLabels} weights={w} hex={headStyle(h).hex} allowed={view.value.allowed} fullyMasked={view.value.fullyMasked} selectedRow={state.query} />
                </Scroll>
              </div>
            ))}
          </div>
          <ToggleGroup label="Highlight query" options={tokenLabels.map((t, i) => ({ label: t, value: i }))} value={state.query} onChange={(query) => dispatch({ type: "query", query })} />
          <Insight title="Read the rows">
            Causal: row i has weights only in columns 0 … i. Bidirectional: every real column, earlier or later. Prefix LM: the prefix is bidirectional, the rest causal. Sliding window: causal and
            at most 3 keys back. A padded position is never a key; as a query it may still have a row, whose output is ignored downstream.
          </Insight>
        </Panel>
      )}
    </div>
  );
}

// ── 3. Cross-attention ──────────────────────────────────────────────────────────

/** Target queries (bottom) linked to source keys (top), line width = weight, for one head. */
function CrossLinks({ source, target, weights, query, hex }: { source: readonly string[]; target: readonly string[]; weights: readonly (readonly number[])[]; query: number; hex: string }) {
  const W = Math.max(320, 58 * Math.max(source.length, target.length) + 40);
  const sx = (i: number) => (W / (source.length + 1)) * (i + 1);
  const tx = (i: number) => (W / (target.length + 1)) * (i + 1);
  const row = weights[query] ?? [];
  return (
    <Scroll label="Cross-attention links">
      <svg viewBox={`0 0 ${W} 170`} className="w-full" style={{ maxWidth: W * 1.3, minWidth: W }} role="img" aria-label={`Target ${target[query]} attends to the source: ${row.map((w, j) => `${source[j]} ${percent(w)}`).join(", ")}`}>
        {row.map((w, j) =>
          w > 0 ? <line key={j} x1={tx(query)} y1={128} x2={sx(j)} y2={40} stroke={hex} strokeOpacity={0.2 + 0.8 * w} strokeWidth={0.5 + 10 * w} className="motion-safe:transition-all motion-safe:duration-500" /> : null,
        )}
        {source.map((s, j) => (
          <g key={`s${j}`}>
            <rect x={sx(j) - 24} y={16} width={48} height={22} rx={6} fill="#17243a" stroke={TONES.cache.hex} />
            <text x={sx(j)} y={31} textAnchor="middle" className="fill-fg font-mono text-[11px]">
              {s}
            </text>
          </g>
        ))}
        {target.map((s, i) => (
          <g key={`t${i}`}>
            <rect x={tx(i) - 24} y={130} width={48} height={22} rx={6} fill={i === query ? "#3b82f6" : "#17243a"} stroke="#263449" />
            <text x={tx(i)} y={145} textAnchor="middle" className="fill-fg font-mono text-[11px]">
              {s}
            </text>
          </g>
        ))}
        <text x={8} y={12} className="fill-muted text-[10px]">
          source (keys, values)
        </text>
        <text x={8} y={166} className="fill-muted text-[10px]">
          target (queries)
        </text>
      </svg>
    </Scroll>
  );
}

export function CrossExplorer({ state, dispatch }: { state: CrossState; dispatch: Dispatch<CrossAction> }) {
  const view = useMemo(() => crossView(state), [state]);
  const src = labels(state.source.tokens);
  const tgt = labels(state.target.tokens);
  return (
    <div className="flex flex-col gap-6">
      <Panel title="1. Source and target" headingId="ta-cross-config" aside={<Badge>Synthetic model</Badge>} description="The source is encoded by the encoder stack; the target is embedded. Their lengths are independent.">
        <SequenceEditor label="Source (encoder input)" sequence={state.source} onChange={(action) => dispatch({ type: "source", action })} />
        <SequenceEditor label="Target (decoder input)" sequence={state.target} onChange={(action) => dispatch({ type: "target", action })} padding={false} />
        <ResetButton onReset={() => dispatch({ type: "reset" })} />
      </Panel>
      {!view.ok ? (
        <ComputeError message={view.message} />
      ) : (
        <Panel title={`2. Cross-attention: [${tgt.length} × ${src.length}]`} headingId="ta-cross-result" description="Q = target · Wq; K, V = memory · Wk, Wv. Each target query distributes weight over the real source tokens.">
          <div className="flex flex-wrap gap-4">
            <ToggleGroup label="Head" options={[0, 1].map((h) => ({ label: `Head ${h + 1}`, value: h, swatch: headStyle(h).hex }))} value={state.head} onChange={(head) => dispatch({ type: "head", head })} />
            <ToggleGroup label="Target query" options={tgt.map((t, i) => ({ label: t, value: i }))} value={state.query} onChange={(query) => dispatch({ type: "query", query })} />
          </div>
          <CrossLinks source={src} target={tgt} weights={view.value.result.heads[state.head]?.weights ?? []} query={state.query} hex={headStyle(state.head).hex} />
          <Scroll label="Cross-attention weights">
            <table className="border-collapse text-center font-mono text-xs">
              <caption className="sr-only">Rows: target queries; columns: source keys</caption>
              <thead>
                <tr>
                  <td />
                  {src.map((s) => (
                    <th key={s} scope="col" className="px-1 text-[10px] font-normal text-muted">
                      {s}
                    </th>
                  ))}
                </tr>
              </thead>
              <tbody>
                {(view.value.result.heads[state.head]?.weights ?? []).map((row, i) => (
                  <tr key={i} className={i === state.query ? "outline-2 -outline-offset-1 outline-fg" : ""}>
                    <th scope="row" className="pr-2 text-left text-[10px] font-normal text-muted">
                      {tgt[i]}
                    </th>
                    {row.map((w, j) => (
                      <td key={j} className="h-8 min-w-11 px-1 tabular-nums text-fg" style={{ backgroundColor: view.value.mask[i]?.[j] ? `${headStyle(state.head).hex}${Math.round((0.08 + 0.8 * w) * 255).toString(16).padStart(2, "0")}` : "transparent" }}>
                        {view.value.mask[i]?.[j] ? w.toFixed(2) : "✗"}
                      </td>
                    ))}
                  </tr>
                ))}
              </tbody>
            </table>
          </Scroll>
          <Scroll label="Cross-attention tensors">
            <div className="flex w-max items-start gap-4">
              <GroupedTensor tensor={tensor("Q (from target)", view.value.result.query, tgt)} nameClass={TONES.attention.text} highlightRow={state.query} />
              <GroupedTensor tensor={tensor("K (from source memory)", view.value.result.key, src)} nameClass={TONES.cache.text} />
              <GroupedTensor tensor={tensor("output", view.value.result.output, tgt)} nameClass={TONES.output.text} highlightRow={state.query} />
            </div>
          </Scroll>
        </Panel>
      )}
    </div>
  );
}

// ── 4–6. Forward passes ─────────────────────────────────────────────────────────

function StreamStrip({ name, input, layers, output, rows }: { name: string; input: number[][]; layers: number[][][]; output: number[][]; rows: readonly string[] }) {
  return (
    <Scroll label={`${name}: the stream after each layer`}>
      <ol className="flex w-max items-end gap-3" aria-label={`${name} layers`}>
        <li>
          <MiniMatrix name="embeddings" values={input} hex={TONES.input.hex} cell={11} />
        </li>
        {layers.map((l, i) => (
          <li key={i}>
            <MiniMatrix name={`layer ${i + 1}`} values={l} hex={TONES.attention.hex} cell={11} />
          </li>
        ))}
        <li>
          <MiniMatrix name="final" values={output} hex={TONES.output.hex} cell={11} />
        </li>
      </ol>
      <p className="sr-only">Rows are {rows.join(", ")}.</p>
    </Scroll>
  );
}

export function EncoderExplorer({ state, dispatch }: { state: ForwardState; dispatch: Dispatch<ForwardAction> }) {
  const view = useMemo(() => encoderView(state), [state]);
  const src = labels(state.source.tokens);
  return (
    <div className="flex flex-col gap-6">
      <Panel title="1. Input" headingId="ta-enc-config" aside={<Badge>Synthetic model</Badge>} description="A BERT-style encoder: embeddings + sinusoidal positions, two bidirectional Pre-LN blocks, final norm.">
        <SequenceEditor label="Tokens" sequence={state.source} onChange={(action) => dispatch({ type: "source", action })} />
        <ResetButton onReset={() => dispatch({ type: "reset" })} />
      </Panel>
      {!view.ok ? (
        <ComputeError message={view.message} />
      ) : (
        <Panel title="2. Through the encoder" headingId="ta-enc-run" description="The stream after each block, then one layer's attention in detail.">
          <StreamStrip name="Encoder" input={view.value.input} layers={view.value.layers} output={view.value.output} rows={src} />
          <ToggleGroup label="Layer" options={[0, 1].map((l) => ({ label: `Layer ${l + 1}`, value: l }))} value={state.layer} onChange={(layer) => dispatch({ type: "layer", layer })} />
          <div className="grid gap-4 lg:grid-cols-2">
            {(view.value.blocks[state.layer]?.attention.heads ?? []).map((h) => (
              <Scroll key={h.head} label={`Head ${h.head + 1}`}>
                <WeightGrid label={`Head ${h.head + 1}`} tokens={src} weights={h.weights} hex={headStyle(h.head).hex} allowed={view.value.mask} />
              </Scroll>
            ))}
          </div>
          <Scroll label="Encoder output">
            <GroupedTensor tensor={tensor("encoder output", view.value.output, src)} nameClass={TONES.output.text} />
          </Scroll>
          <Insight title="Bidirectional">Every real token attends to earlier and later tokens. Change the last word: the first token&rsquo;s output changes too. Padded positions get 0 weight as keys.</Insight>
        </Panel>
      )}
    </div>
  );
}

function ProbabilityPanel({ title, headingId, probabilities, position, tokens, onPosition }: { title: string; headingId: string; probabilities: readonly number[]; position: number; tokens: readonly string[]; onPosition: (p: number) => void }) {
  const best = probabilities.indexOf(Math.max(...probabilities));
  return (
    <Panel title={title} headingId={headingId} description="softmax of the logits at the chosen position. The weights are untrained: the ranking has no linguistic meaning.">
      <ToggleGroup label="Position" options={tokens.map((t, i) => ({ label: t, value: i }))} value={position} onChange={onPosition} />
      <Distribution tokens={VOCAB} variant={{ label: "", probabilities, sorted: true, selected: best, note: "" }} />
    </Panel>
  );
}

export function DecoderExplorer({ state, dispatch }: { state: ForwardState; dispatch: Dispatch<ForwardAction> }) {
  const view = useMemo(() => decoderView(state), [state]);
  const tgt = labels(state.target.tokens);
  const [compare, setCompare] = useState(true);
  return (
    <div className="flex flex-col gap-6">
      <Panel title="1. Input" headingId="ta-dec-config" aside={<Badge>Synthetic model</Badge>} description="A GPT-style decoder: causal Pre-LN blocks (no cross-attention), final norm, tied LM head.">
        <SequenceEditor label="Tokens" sequence={state.target} onChange={(action) => dispatch({ type: "target", action })} padding={false} />
        <ResetButton onReset={() => dispatch({ type: "reset" })} />
      </Panel>
      {!view.ok ? (
        <ComputeError message={view.message} />
      ) : (
        <>
          <Panel title="2. Through the decoder" headingId="ta-dec-run" description="The stream after each block and the causal weights of the chosen layer.">
            <StreamStrip name="Decoder" input={view.value.run.input} layers={view.value.run.layers} output={view.value.run.output} rows={tgt} />
            <ToggleGroup label="Layer" options={[0, 1].map((l) => ({ label: `Layer ${l + 1}`, value: l }))} value={state.layer} onChange={(layer) => dispatch({ type: "layer", layer })} />
            <div className="grid gap-4 lg:grid-cols-2">
              {(view.value.run.blocks[state.layer]?.attention.heads ?? []).map((h) => (
                <Scroll key={h.head} label={`Head ${h.head + 1}`}>
                  <WeightGrid label={`Head ${h.head + 1}`} tokens={tgt} weights={h.weights} hex={headStyle(h.head).hex} allowed={view.value.run.mask} />
                </Scroll>
              ))}
            </div>
            <OptionGroup label="Show logits" options={[{ value: "on", label: "On" }, { value: "off", label: "Off" }]} value={compare ? "on" : "off"} onChange={(v) => setCompare(v === "on")} />
            {compare && (
              <Scroll label="Logits">
                <GroupedTensor tensor={tensor("logits", view.value.run.logits, tgt, VOCAB, 1)} nameClass={TONES.logits.text} highlightRow={view.value.position} />
              </Scroll>
            )}
          </Panel>
          <ProbabilityPanel title="3. Next-token probabilities" headingId="ta-dec-probs" probabilities={view.value.probabilities} position={view.value.position} tokens={tgt} onPosition={(position) => dispatch({ type: "position", position })} />
        </>
      )}
    </div>
  );
}

export function EncDecExplorer({ state, dispatch }: { state: ForwardState; dispatch: Dispatch<ForwardAction> }) {
  const view = useMemo(() => encDecView(state), [state]);
  const src = labels(state.source.tokens);
  const tgt = labels(state.target.tokens);
  return (
    <div className="flex flex-col gap-6">
      <Panel title="1. Source and target" headingId="ta-ed-config" aside={<Badge>Synthetic model</Badge>} description="The source goes through the encoder once; the target (starting with <bos>) through two decoder layers with cross-attention.">
        <SequenceEditor label="Source" sequence={state.source} onChange={(action) => dispatch({ type: "source", action })} />
        <SequenceEditor label="Target" sequence={state.target} onChange={(action) => dispatch({ type: "target", action })} padding={false} />
        <ResetButton onReset={() => dispatch({ type: "reset" })} />
      </Panel>
      {!view.ok ? (
        <ComputeError message={view.message} />
      ) : (
        <>
          <Panel title="2. Encoder memory and decoder layers" headingId="ta-ed-run" description="Each decoder layer: causal self-attention, cross-attention to the memory, FFN.">
            <StreamStrip name="Encoder" input={view.value.run.encoder.input} layers={view.value.run.encoder.layers} output={view.value.run.encoder.output} rows={src} />
            <StreamStrip name="Decoder" input={view.value.run.input} layers={view.value.run.layers.map((l) => l.output)} output={view.value.run.output} rows={tgt} />
            <ToggleGroup label="Decoder layer" options={[0, 1].map((l) => ({ label: `Layer ${l + 1}`, value: l }))} value={state.layer} onChange={(layer) => dispatch({ type: "layer", layer })} />
            <div className="grid gap-4 lg:grid-cols-2">
              <div className="flex min-w-0 flex-col gap-1">
                <p className="text-xs text-muted">Self-attention (causal), head 1</p>
                <Scroll label="Decoder self-attention">
                  <WeightGrid label="Self" tokens={tgt} weights={view.value.run.layers[state.layer]?.self.heads[0]?.weights ?? []} hex={headStyle(0).hex} allowed={view.value.run.masks.self} />
                </Scroll>
              </div>
              <div className="flex min-w-0 flex-col gap-1">
                <p className="text-xs text-muted">
                  <MathText text={`Cross-attention, head 1: [${tgt.length} × ${src.length}]`} />
                </p>
                <Scroll label="Cross-attention">
                  <GroupedTensor tensor={tensor("cross weights", view.value.run.layers[state.layer]?.cross.heads[0]?.weights ?? [], tgt, src)} nameClass={TONES.cache.text} />
                </Scroll>
              </div>
            </div>
          </Panel>
          <ProbabilityPanel title="3. Next-token probabilities" headingId="ta-ed-probs" probabilities={view.value.probabilities} position={view.value.position} tokens={tgt} onPosition={(position) => dispatch({ type: "position", position })} />
        </>
      )}
    </div>
  );
}
