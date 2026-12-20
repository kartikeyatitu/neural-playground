"use client";

import { useMemo, type Dispatch, type ReactNode } from "react";
import { MatrixEditor } from "@/components/experiments/self-attention/MatrixEditor";
import { ComputeError, PaddingToggles } from "@/components/experiments/self-attention/controls";
import { columnLabels, tokenLabels } from "@/components/experiments/self-attention/matrix-edit";
import { Badge, Panel } from "@/components/experiments/tokenization/Panel";
import { BUTTON, Insight, StatList } from "@/components/experiments/tokenization/lab-ui";
import { headStyle } from "@/components/multi-head/palette";
import { GroupedTensor, HeadName, MathText, MiniMatrix, Scroll, ToggleGroup, WeightGrid } from "@/components/multi-head/ui";
import { MAX_TOKENS, MODEL_WIDTH, OUTPUT_SOURCES, WEIGHT_SOURCES } from "@/content/experiments/multi-head-attention/presets";
import type { TensorData } from "@/content/lessons/types";
import { MASK_MODES } from "./head-state";
import { formatBytes, headOptions, OptionGroup, PresetPicker, StageRail } from "./lab-ui";
import { PIPELINE_HEADS, PIPELINE_POSITIONS, PIPELINE_PRESETS, PIPELINE_STAGES, pipelineView, type PipelineAction, type PipelineState, type PipelineView } from "./pipeline-state";

const tensor = (name: string, values: readonly (readonly number[])[], rows: readonly string[], cols: readonly string[], digits = 3): TensorData => ({ name, values, rowLabels: rows, columnLabels: cols, digits });
const count = (value: number) => value.toLocaleString("en-US");
const ROLE = { query: "text-sky-300", key: "text-emerald-300", value: "text-violet-300" } as const;

function Tensors({ label, children }: { label: string; children: ReactNode }) {
  return (
    <Scroll label={label}>
      <div className="flex w-max items-start gap-4">{children}</div>
    </Scroll>
  );
}

function Explain({ text }: { text: string }) {
  return (
    <p className="text-sm leading-6 text-muted">
      <MathText text={text} />
    </p>
  );
}

/** The inspected stage: its tensors, read from the one multiHeadAttention result. */
function Inspector({ state, view, tokens }: { state: PipelineState; view: PipelineView; tokens: readonly string[] }) {
  const { result } = view;
  const { dK, dV, heads } = result.config;
  const head = result.heads[state.inspectHead] ?? result.heads[0];
  if (!head) return null;
  const h = head.head;
  const dims = columnLabels(MODEL_WIDTH, "d");
  const sub = (name: string) => `${name}_${h + 1}`;
  switch (state.stage) {
    case "input":
      return (
        <>
          <Tensors label="Embeddings, positions and X">
            <GroupedTensor tensor={tensor("E (embeddings)", result.embeddings, tokens, dims, 2)} />
            {result.positions && <GroupedTensor tensor={tensor(state.position === "learned" ? "P (learned, synthetic)" : "P (sinusoidal)", result.positions, tokens, dims)} />}
            <GroupedTensor tensor={tensor(result.positions ? "X = E + P" : "X = E", result.input, tokens, dims)} />
          </Tensors>
          <Explain text={result.positions ? "Positions are added once, here, before any projection: every head's Q, K and V will carry them." : state.position === "rope" ? "RoPE adds nothing to X; it rotates each head's Q_i and K_i after the split (stage 4)." : "No positional information: X is the embeddings."} />
        </>
      );
    case "packed":
      return (
        <>
          <Tensors label="Packed projections">
            <GroupedTensor tensor={tensor("Q = X·Wq", result.projected.query, tokens, columnLabels(heads * dK))} groupWidth={dK} nameClass={ROLE.query} />
            <GroupedTensor tensor={tensor("K = X·Wk", result.projected.key, tokens, columnLabels(heads * dK))} groupWidth={dK} nameClass={ROLE.key} />
            <GroupedTensor tensor={tensor("V = X·Wv", result.projected.value, tokens, columnLabels(heads * dV))} groupWidth={dV} nameClass={ROLE.value} />
          </Tensors>
          <Explain text={`One product per projection computes all ${heads} heads: the coloured column blocks of width d_k = ${dK} belong to the heads.`} />
        </>
      );
    case "split":
      return (
        <>
          <Tensors label={`Head ${h + 1}'s slices`}>
            <GroupedTensor tensor={tensor(sub("Q"), head.query, tokens, columnLabels(dK))} headOffset={h} nameClass={ROLE.query} />
            <GroupedTensor tensor={tensor(sub("K"), head.key, tokens, columnLabels(dK))} headOffset={h} nameClass={ROLE.key} />
            <GroupedTensor tensor={tensor(sub("V"), head.value, tokens, columnLabels(dV))} headOffset={h} nameClass={ROLE.value} />
          </Tensors>
          <Explain text={`Head ${h + 1} owns columns ${h * dK}–${(h + 1) * dK - 1}. Splitting copies those columns; no value changes.`} />
        </>
      );
    case "rope":
      return head.rotatedQuery && head.rotatedKey ? (
        <>
          <Tensors label="RoPE before and after">
            <GroupedTensor tensor={tensor(`${sub("Q")} before`, head.query, tokens, columnLabels(dK))} headOffset={h} nameClass={ROLE.query} />
            <GroupedTensor tensor={tensor(`${sub("Q")} rotated`, head.rotatedQuery, tokens, columnLabels(dK))} headOffset={h} nameClass={ROLE.query} />
            <GroupedTensor tensor={tensor(`${sub("K")} rotated`, head.rotatedKey, tokens, columnLabels(dK))} headOffset={h} nameClass={ROLE.key} />
            <GroupedTensor tensor={tensor(`${sub("V")} (not rotated)`, head.value, tokens, columnLabels(dV))} headOffset={h} nameClass={ROLE.value} />
          </Tensors>
          <Explain text="Row p of Q_i and K_i is rotated pair by pair by angles proportional to p (row t₀ is unchanged). V_i is not rotated, so position changes which values are chosen, not the values themselves." />
        </>
      ) : (
        <Explain text={state.position === "rope" ? "No rotation was applied." : "RoPE is not selected. With learned or sinusoidal positions, position already entered once at stage 1; it is never applied twice."} />
      );
    case "scores":
      return (
        <>
          <Tensors label="Scores, scaled and masked">
            <GroupedTensor tensor={tensor(`${sub("S")} = Q·K^T`, head.scores, tokens, tokens)} />
            <GroupedTensor tensor={tensor(`× ${head.scale.toFixed(4)}`, head.scaledScores, tokens, tokens)} />
            <GroupedTensor tensor={tensor("+ M", head.maskedScores, tokens, tokens)} />
          </Tensors>
          <Explain text={`Scale 1/√d_k = 1/√${dK}. Blocked cells are −∞ in every head: the mask is shared.`} />
        </>
      );
    case "weights":
      return (
        <>
          <Scroll label={`Head ${h + 1} weights`}>
            <WeightGrid label={sub("A")} tokens={tokens} weights={head.weights} hex={headStyle(h).hex} allowed={head.allowed} fullyMasked={head.fullyMaskedRows} />
          </Scroll>
          <Explain text={head.fullyMaskedRows.some(Boolean) ? "Hatched rows have no valid key: their weights are 0 and they are flagged in fullyMaskedRows, in every head." : "Each row is one softmax over the keys this query may see; every row sums to 1."} />
        </>
      );
    case "head-output":
      return (
        <>
          <Tensors label="Head output">
            <GroupedTensor tensor={tensor(`head_${h + 1} = A_${h + 1}·V_${h + 1}`, head.output, tokens, columnLabels(dV))} headOffset={h} nameClass={headStyle(h).text} />
          </Tensors>
          <Explain text="Row i mixes head i's value rows with its weights." />
        </>
      );
    case "concat":
      return (
        <>
          <Tensors label="Concatenated heads">
            <GroupedTensor tensor={tensor("Concat(head_1 … head_h)", result.concatenated, tokens, columnLabels(heads * dV))} groupWidth={dV} />
          </Tensors>
          <Explain text="Each head's d_v columns side by side, in head order: no number changes." />
        </>
      );
    case "output":
      return (
        <>
          <Tensors label="Output projection">
            <GroupedTensor tensor={tensor("W^O", view.wo, columnLabels(heads * dV), dims, 2)} />
            <GroupedTensor tensor={tensor(state.useBias ? "Concat·W^O + b_O" : "Concat·W^O", result.output, tokens, dims)} />
          </Tensors>
          <Explain text={result.fullyMaskedRows.some(Boolean) ? `Fully masked rows (${tokens.filter((_, i) => result.fullyMaskedRows[i]).join(", ")}) receive ${state.useBias ? "exactly b_O" : "0, since there is no bias"}.` : "Back to d_model = 8 columns per token: the shape of X, ready for the residual connection."} />
        </>
      );
  }
}

/** One lane per head: Q_i → A_i → head_i as small heat grids, so the whole layer is visible at once. */
function HeadLanes({ view }: { view: PipelineView }) {
  return (
    <Scroll label="Every head at a glance">
      <ol className="flex w-max flex-col gap-2" aria-label="Heads">
        {view.result.heads.map((head) => {
          const hex = headStyle(head.head).hex;
          return (
            <li key={head.head} className="flex items-center gap-3">
              <span className="w-16">
                <HeadName head={head.head} className="text-xs" />
              </span>
              <MiniMatrix name={`Q_${head.head + 1}`} values={head.rotatedQuery ?? head.query} hex="#38bdf8" cell={8} />
              <span aria-hidden="true" className="text-muted">
                →
              </span>
              <MiniMatrix name={`A_${head.head + 1}`} values={head.weights} hex={hex} cell={8} max={1} />
              <span aria-hidden="true" className="text-muted">
                →
              </span>
              <MiniMatrix name={`head_${head.head + 1}`} values={head.output} hex={hex} cell={8} />
            </li>
          );
        })}
      </ol>
    </Scroll>
  );
}

/** Explorer 6: the complete layer, configurable end to end, with a stage inspector. */
export function PipelineExplorer({ state, dispatch }: { state: PipelineState; dispatch: Dispatch<PipelineAction> }) {
  const view = useMemo(() => pipelineView(state), [state]);
  const tokens = tokenLabels(state.n);
  const usesPadding = state.mask === "padding" || state.mask === "both";
  const stage = PIPELINE_STAGES.find((s) => s.id === state.stage) ?? PIPELINE_STAGES[0];

  return (
    <div className="flex flex-col gap-6">
      <Panel title="1. Configure the layer" headingId="mh-pipe-config" aside={<Badge>Illustrative values</Badge>} description={<MathText text="d_model = 8. Changing any setting recomputes the layer; the stage you are inspecting stays open." />}>
        <PresetPicker presets={PIPELINE_PRESETS} current={state.preset} onSelect={(id) => dispatch({ type: "loadPreset", id })} />
        <div className="flex flex-wrap gap-x-6 gap-y-3">
          <OptionGroup label="Tokens n" options={Array.from({ length: MAX_TOKENS }, (_, i) => ({ value: i + 1, label: String(i + 1) }))} value={state.n} onChange={(n) => dispatch({ type: "setLength", n })} />
          <OptionGroup label="Heads h (d_k = d_v = 8 / h)" options={PIPELINE_HEADS.map((value) => ({ value, label: String(value) }))} value={state.heads} onChange={(heads) => dispatch({ type: "setHeads", heads })} />
          <OptionGroup label="Wq, Wk, Wv" options={WEIGHT_SOURCES.map((s) => ({ value: s.value, label: s.label }))} value={state.source} onChange={(source) => dispatch({ type: "setSource", source })} />
          <OptionGroup label="Wᴼ" options={OUTPUT_SOURCES.map((s) => ({ value: s.value, label: s.label }))} value={state.output} onChange={(output) => dispatch({ type: "setOutput", output })} />
          <OptionGroup
            label="Output bias b_O"
            options={[
              { value: "off", label: "Off" },
              { value: "on", label: "On (synthetic)" },
            ]}
            value={state.useBias ? "on" : "off"}
            onChange={(value) => dispatch({ type: "setBias", useBias: value === "on" })}
          />
          <OptionGroup label="Positional information" options={PIPELINE_POSITIONS.map((p) => ({ value: p.value, label: p.label }))} value={state.position} onChange={(position) => dispatch({ type: "setPosition", position })} />
          <OptionGroup label="Mask" options={MASK_MODES.map((m) => ({ value: m.value, label: m.label }))} value={state.mask} onChange={(mask) => dispatch({ type: "setMask", mask })} />
        </div>
        <p className="text-sm leading-6 text-muted">
          <MathText text={PIPELINE_POSITIONS.find((p) => p.value === state.position)?.where ?? ""} />
        </p>
        {usesPadding && <PaddingToggles labels={tokens} padding={state.padding} onToggle={(index) => dispatch({ type: "togglePadding", index })} />}
        <details className="rounded-xl border border-line bg-canvas/40 px-4 py-3">
          <summary className="cursor-pointer rounded text-sm text-blue-300 focus-visible:outline-2 focus-visible:outline-accent">Edit the token embeddings E</summary>
          <div className="mt-3 flex flex-col gap-3">
            <MatrixEditor name="E" rowLabels={tokens} columnLabels={columnLabels(MODEL_WIDTH, "d")} values={state.x.slice(0, state.n)} onInput={(row, column, raw) => dispatch({ type: "editX", row, column, raw })} hint="Rows beyond n keep their values when you shorten the sequence." />
            <div>
              <button type="button" className={BUTTON.secondary} onClick={() => dispatch({ type: "resetEmbeddings" })}>
                Reset embeddings
              </button>
            </div>
          </div>
        </details>
        <div>
          <button type="button" className={BUTTON.secondary} onClick={() => dispatch({ type: "reset" })}>
            Reset everything
          </button>
        </div>
      </Panel>

      {!view.ok ? (
        <ComputeError message={view.message} />
      ) : (
        <>
          <Panel title="2. The layer, stage by stage" headingId="mh-pipe-stages" description={<MathText text="Pick a stage to inspect its tensors. Per-head stages show the head you choose. The lanes show every head's queries, weights and output at once." />}>
            <StageRail
              label="Stages of multi-head attention"
              stages={PIPELINE_STAGES.map((s) => ({ id: s.id, label: s.label, disabled: s.id === "rope" && state.position !== "rope" }))}
              current={state.stage}
              onSelect={(id) => dispatch({ type: "inspect", stage: id })}
            />
            <HeadLanes view={view.value} />
            <div className="flex min-w-0 flex-col gap-3 rounded-xl border border-line bg-canvas/40 p-4">
              <div className="flex flex-wrap items-center justify-between gap-3">
                <p className="text-sm font-medium text-fg">
                  <MathText text={stage.label} />
                </p>
                {stage.perHead && <ToggleGroup label="Head" options={headOptions(state.heads)} value={state.inspectHead} onChange={(head) => dispatch({ type: "inspectHead", head })} />}
              </div>
              <Inspector state={state} view={view.value} tokens={tokens} />
            </div>
          </Panel>

          <Panel title="3. What this layer costs" headingId="mh-pipe-cost" description={<MathText text="Simplified counts from lib/attention for this configuration (one sequence, 32-bit values)." />}>
            <StatList
              label="Cost"
              stats={[
                { label: "Parameters", value: count(view.value.parameters.total + view.value.biasValues), hint: view.value.biasValues ? "weights + b_O" : "weights only" },
                { label: "Multiplications", value: count(view.value.cost.totalMultiplications), hint: `${count(view.value.cost.attentionMultiplications)} in the n² terms` },
                { label: "Attention matrices", value: count(view.value.cost.attentionMatrixEntries), hint: `${state.heads} × ${state.n}²` },
                { label: "Activations", value: formatBytes(view.value.memory.activationBytes), hint: `${count(view.value.memory.activationValues)} numbers` },
              ]}
            />
          </Panel>

          <Insight title="One call, every intermediate result">
            Everything on this page comes from a single call to multiHeadAttention, which returns each stage alongside the output. The order is fixed: positions (if added)
            → one packed projection → split → RoPE per head (if chosen) → attention per head with the shared mask → concatenate → Wᴼ.
          </Insight>
        </>
      )}
    </div>
  );
}
