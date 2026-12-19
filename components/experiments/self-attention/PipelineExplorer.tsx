import { useMemo, type Dispatch, type ReactNode } from "react";
import { formatCell } from "@/components/attention/format";
import { TensorTable } from "@/components/attention/TensorTable";
import { OptionGroup } from "@/components/experiments/positional-encoding/ui";
import { Badge, Panel } from "@/components/experiments/tokenization/Panel";
import { Insight } from "@/components/experiments/tokenization/lab-ui";
import { PIPELINE_PRESETS } from "@/content/experiments/self-attention/presets";
import type { TensorData } from "@/content/lessons/types";
import { ComputeError, PaddingToggles, PresetPicker, ResetButton } from "./controls";
import { columnLabels, tokenLabels } from "./matrix-edit";
import { PIPELINE_LENGTHS, POSITION_METHODS, pipelineView, type PipelineAction, type PipelineState } from "./pipeline-state";

function Step({ number, title, shape, children }: { number: number; title: string; shape: string; children: ReactNode }) {
  return (
    <li className="flex flex-col gap-2 border-l-2 border-line pb-2 pl-4">
      <p className="text-sm">
        <span className="font-mono text-xs text-blue-300">{number}</span> <span className="font-medium text-fg">{title}</span>{" "}
        <span className="font-mono text-xs text-muted">{shape}</span>
      </p>
      {children}
    </li>
  );
}

const Tables = ({ children }: { children: ReactNode }) => <div className="-mx-1 flex flex-wrap items-start gap-4 overflow-x-auto px-1 pb-1">{children}</div>;
const shape = (values: readonly (readonly number[])[]) => `[${values.length} × ${values[0]?.length ?? 0}]`;

/** Explorer 6: the whole operation, every intermediate matrix from selfAttentionWithPositions in lib/attention. */
export function PipelineExplorer({ state, dispatch }: { state: PipelineState; dispatch: Dispatch<PipelineAction> }) {
  const view = useMemo(() => pipelineView(state), [state]);
  const tokens = tokenLabels(state.n);
  const method = POSITION_METHODS.find((m) => m.value === state.position) ?? (POSITION_METHODS[0] as (typeof POSITION_METHODS)[number]);
  const t = (name: string, values: readonly (readonly number[])[], rows: readonly string[], columns: readonly string[], digits = 2): TensorData => ({ name, rowLabels: rows, columnLabels: columns, values, digits });

  return (
    <div className="flex flex-col gap-6">
      <Panel title="1. Configuration" headingId="sa-pipeline-inputs" aside={<Badge>Illustrative values</Badge>} description="The token vectors, weights and learned position table are hand-made, not trained. One positional method at a time.">
        <PresetPicker presets={PIPELINE_PRESETS} current={state.preset} onSelect={(id) => dispatch({ type: "loadPreset", id })} />
        <div className="flex flex-wrap gap-x-6 gap-y-3">
          <OptionGroup label="Tokens n" options={PIPELINE_LENGTHS.map((value) => ({ value, label: String(value) }))} value={state.n} onChange={(n) => dispatch({ type: "setLength", n })} />
          <OptionGroup label="Positional information" options={POSITION_METHODS.map((m) => ({ value: m.value, label: m.label }))} value={state.position} onChange={(position) => dispatch({ type: "setPosition", position })} />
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
        <p className="text-sm leading-6 text-muted">{method.where}</p>
        <PaddingToggles labels={tokens} padding={state.padding} onToggle={(index) => dispatch({ type: "togglePadding", index })} />
        <ResetButton onReset={() => dispatch({ type: "reset" })} />
      </Panel>

      <Panel title="2. Every step" headingId="sa-pipeline-steps" description="X → position → Q, K, V → QKᵀ → × 1/√dₖ → + M → softmax per row → A·V">
        {!view.ok ? (
          <ComputeError message={view.message} />
        ) : (
          <ol className="flex flex-col gap-4">
            <Step number={1} title="Token embeddings E" shape={shape(view.value.embeddings)}>
              <Tables>
                <TensorTable tensor={t("E", view.value.embeddings, tokens, columnLabels(view.value.embeddings[0]?.length ?? 0, "d"))} />
              </Tables>
            </Step>
            <Step number={2} title={view.value.positions ? "Add positions: X = E + P" : "X = E (nothing added)"} shape={shape(view.value.input)}>
              {view.value.positions ? (
                <Tables>
                  <TensorTable tensor={t(state.position === "learned" ? "P (learned)" : "P (sinusoidal)", view.value.positions, tokens, columnLabels(view.value.positions[0]?.length ?? 0, "d"), 3)} />
                  <TensorTable tensor={t("X = E + P", view.value.input, tokens, columnLabels(view.value.input[0]?.length ?? 0, "d"), 3)} />
                </Tables>
              ) : (
                <p className="text-sm text-muted">{state.position === "rope" ? "RoPE does not change X; it acts after the projections (step 4)." : "No positional information is added."}</p>
              )}
            </Step>
            <Step number={3} title="Projections Q = XWq, K = XWk, V = XWv" shape={`${shape(view.value.query)}, ${shape(view.value.key)}, ${shape(view.value.value)}`}>
              <Tables>
                <TensorTable tensor={t("Q", view.value.query, tokens, columnLabels(view.value.shape.dK), 3)} role="query" />
                <TensorTable tensor={t("K", view.value.key, tokens, columnLabels(view.value.shape.dK), 3)} role="key" />
                <TensorTable tensor={t("V", view.value.value, tokens, columnLabels(view.value.shape.dV), 3)} role="value" />
              </Tables>
            </Step>
            {view.value.rotatedQuery && view.value.rotatedKey && (
              <Step number={4} title="RoPE: rotate query i and key j by their positions (V is not rotated)" shape={shape(view.value.rotatedQuery)}>
                <Tables>
                  <TensorTable tensor={t("Q rotated", view.value.rotatedQuery, tokens, columnLabels(view.value.shape.dK), 3)} role="query" />
                  <TensorTable tensor={t("K rotated", view.value.rotatedKey, tokens, columnLabels(view.value.shape.dK), 3)} role="key" />
                </Tables>
              </Step>
            )}
            <Step number={view.value.rotatedQuery ? 5 : 4} title={`Scores S = QKᵀ${view.value.rotatedQuery ? " (rotated Q and K)" : ""}, then × 1/√${view.value.shape.dK}`} shape={shape(view.value.scores)}>
              <Tables>
                <TensorTable tensor={t("S", view.value.scores, tokens, tokens, 3)} />
                <TensorTable tensor={t(`S × ${formatCell(view.value.scale, 3)}`, view.value.scaledScores, tokens, tokens, 3)} />
              </Tables>
            </Step>
            <Step number={view.value.rotatedQuery ? 6 : 5} title={view.value.allowed.flat().every(Boolean) ? "Mask: nothing blocked here, so M is all 0" : "Mask: blocked scores become −∞"} shape={shape(view.value.maskedScores)}>
              <Tables>
                <TensorTable tensor={t("S × scale + M", view.value.maskedScores, tokens, tokens, 3)} />
              </Tables>
            </Step>
            <Step number={view.value.rotatedQuery ? 7 : 6} title="Softmax over each row: weights A" shape={shape(view.value.weights)}>
              <Tables>
                <TensorTable tensor={t("A", view.value.weights, tokens, tokens, 4)} />
              </Tables>
              {view.value.fullyMaskedRows.some(Boolean) && (
                <p className="text-xs text-amber-200">
                  Fully masked rows: {view.value.fullyMaskedRows.flatMap((full, i) => (full ? [tokens[i]] : [])).join(", ")}. Their weights and outputs are 0 and they are flagged in
                  fullyMaskedRows.
                </p>
              )}
            </Step>
            <Step number={view.value.rotatedQuery ? 8 : 7} title="Output O = A·V" shape={shape(view.value.output)}>
              <Tables>
                <TensorTable tensor={t("O", view.value.output, tokens, columnLabels(view.value.shape.dV), 4)} role="value" />
              </Tables>
            </Step>
          </ol>
        )}
        <Insight title="Position is applied once, in one place">
          Learned and sinusoidal vectors are added to X before the projections, so queries, keys and values all carry position. RoPE leaves X alone and
          rotates only queries and keys after the projections, so scores depend on the offset between positions and values are unchanged. The lab
          takes one method at a time, so a sequence can never be given both.
        </Insight>
      </Panel>
    </div>
  );
}
