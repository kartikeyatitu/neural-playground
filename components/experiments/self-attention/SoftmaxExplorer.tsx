import { useMemo, type Dispatch } from "react";
import { SoftmaxFigure } from "@/components/attention/AttentionFigures";
import { formatCell } from "@/components/attention/format";
import { TensorTable } from "@/components/attention/TensorTable";
import { OptionGroup, Slider } from "@/components/experiments/positional-encoding/ui";
import { Badge, Panel } from "@/components/experiments/tokenization/Panel";
import { Insight } from "@/components/experiments/tokenization/lab-ui";
import { SOFTMAX_PRESETS } from "@/content/experiments/self-attention/presets";
import { ComputeError, PresetPicker, ResetButton } from "./controls";
import { MatrixEditor } from "./MatrixEditor";
import { tokenLabels } from "./matrix-edit";
import { CUSTOM_SCALE_RANGE, KEY_DIMENSIONS, softmaxView, type SoftmaxAction, type SoftmaxState } from "./softmax-state";

const vector = (values: readonly number[], digits = 4) => `[${values.map((v) => (Number.isFinite(v) ? formatCell(v, digits) : "∞")).join(", ")}]`;

/** Explorer 3: raw scores → × scale → softmax per row, every step from lib/attention. */
export function SoftmaxExplorer({ state, dispatch }: { state: SoftmaxState; dispatch: Dispatch<SoftmaxAction> }) {
  const view = useMemo(() => softmaxView(state), [state]);
  const rows = tokenLabels(state.scores.length, "q");
  const keys = tokenLabels(state.scores[0]?.length ?? 0, "k");

  return (
    <div className="flex flex-col gap-6">
      <Panel title="1. Raw scores and the scale" headingId="sa-softmax-inputs" aside={<Badge>Illustrative scores</Badge>} description="Edit the raw scores S (up to ±5000), then choose dₖ (scale = 1/√dₖ) or any multiplier.">
        <PresetPicker presets={SOFTMAX_PRESETS} current={state.preset} onSelect={(id) => dispatch({ type: "loadPreset", id })} />
        <MatrixEditor name="S (raw scores)" rowLabels={rows} columnLabels={keys} values={state.scores} onInput={(row, column, raw) => dispatch({ type: "setScore", row, column, raw })} />
        <div className="grid gap-4 md:grid-cols-2">
          <OptionGroup
            label={`dₖ: scale = 1/√dₖ${state.scaleMode === "dk" ? " (in use)" : ""}`}
            options={KEY_DIMENSIONS.map((value) => ({ value, label: String(value) }))}
            value={state.scaleMode === "dk" ? state.dK : -1}
            onChange={(value) => dispatch({ type: "setDK", dK: value })}
          />
          <Slider
            label={`Custom multiplier${state.scaleMode === "custom" ? " (in use)" : ""}`}
            value={state.custom}
            min={CUSTOM_SCALE_RANGE.min}
            max={CUSTOM_SCALE_RANGE.max}
            step={CUSTOM_SCALE_RANGE.step}
            display={`× ${formatCell(state.custom, 2)}`}
            hint="Moving the slider switches to the custom multiplier; choosing a dₖ switches back."
            onChange={(value) => dispatch({ type: "setCustom", value })}
          />
        </div>
        <ResetButton onReset={() => dispatch({ type: "reset" })} />
      </Panel>

      {!view.ok ? (
        <ComputeError message={view.message} />
      ) : (
        <>
          <Panel title="2. One row, step by step" headingId="sa-softmax-row" description={`Scale in use: × ${formatCell(view.value.scale, 4)}. Softmax runs on each query's row separately, over the keys.`}>
            <OptionGroup label="Query row" options={rows.map((label, i) => ({ value: i, label }))} value={state.row} onChange={(row) => dispatch({ type: "selectRow", row })} />
            <SoftmaxFigure
              id="sa-softmax-steps"
              caption={`Row ${rows[state.row]}: scaled scores → minus the maximum → exponentials → divided by their total`}
              labels={keys}
              scores={view.value.scaled[state.row] ?? []}
              max={view.value.working.max}
              shifted={view.value.working.shifted}
              exponentials={view.value.working.exponentials}
              total={view.value.working.total}
              weights={view.value.working.weights}
              note="Every value comes from multiplyScores and softmaxWorking in lib/attention."
            />
            <div className="-mx-1 overflow-x-auto px-1 pb-1">
              <table className="w-full min-w-max border-collapse text-left text-sm">
                <caption className="pb-2 text-left text-sm font-medium text-fg">Why subtract the maximum: the same row, exponentiated directly</caption>
                <thead className="text-xs text-muted">
                  <tr>
                    <th scope="col" className="py-1 pr-4 font-medium">Method</th>
                    <th scope="col" className="py-1 font-medium">Exponentials</th>
                  </tr>
                </thead>
                <tbody className="font-mono text-xs sm:text-sm">
                  <tr className="border-t border-line">
                    <th scope="row" className="py-1.5 pr-4 font-sans font-normal text-muted">Naive exp(x)</th>
                    <td className="py-1.5 text-fg">
                      {vector(view.value.naiveExponentials, 2)}
                      {view.value.naiveExponentials.some((e) => !Number.isFinite(e)) && <span className="ml-2 font-sans text-amber-200">overflow: ∞ / ∞ is undefined</span>}
                    </td>
                  </tr>
                  <tr className="border-t border-line">
                    <th scope="row" className="py-1.5 pr-4 font-sans font-normal text-muted">Stable exp(x − max)</th>
                    <td className="py-1.5 text-fg">{vector(view.value.working.exponentials)}</td>
                  </tr>
                </tbody>
              </table>
            </div>
            <Insight title="Numerical stability">
              softmax(x) = softmax(x − max(x)): the factor exp(−max) cancels above and below the division. After subtracting the maximum every exponent
              is at most 0, so every exponential lies between 0 and 1 and none can overflow. Try “Very large scores”: exp(1000) is ∞ in 64-bit numbers.
            </Insight>
          </Panel>

          <Panel title="3. Every row: scaled and unscaled" headingId="sa-softmax-all" description="Each row of weights sums to 1. Compare them with the weights you would get without scaling (multiplier 1).">
            <div className="flex flex-wrap items-start gap-4">
              <div className="-mx-1 overflow-x-auto px-1 pb-1">
                <TensorTable tensor={{ name: `S × ${formatCell(view.value.scale, 3)}`, rowLabels: rows, columnLabels: keys, values: view.value.scaled }} highlightRow={state.row} />
              </div>
              <div className="-mx-1 overflow-x-auto px-1 pb-1">
                <TensorTable tensor={{ name: "Weights (scaled)", rowLabels: rows, columnLabels: keys, values: view.value.weights, digits: 4 }} highlightRow={state.row} />
              </div>
              <div className="-mx-1 overflow-x-auto px-1 pb-1">
                <TensorTable tensor={{ name: "Weights (unscaled)", rowLabels: rows, columnLabels: keys, values: view.value.unscaledWeights, digits: 4 }} highlightRow={state.row} />
              </div>
            </div>
            <Insight title="Scaling changes sharpness, not order">
              {view.value.orderKept ? "✓ " : ""}Row {rows[state.row]} ranks its keys {view.value.order.map((j) => keys[j]).join(" > ")} both before and after scaling: multiplying every
              score by the same positive number cannot reorder them. A smaller multiplier gives flatter weights, a larger one sharper weights. Without
              scaling, wide vectors (large dₖ) produce large scores and softmax puts almost all the weight on one key.
            </Insight>
          </Panel>
        </>
      )}
    </div>
  );
}
