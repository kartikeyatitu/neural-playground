import { useMemo, type Dispatch } from "react";
import { ContributionsFigure } from "@/components/attention/AttentionFigures";
import { formatCell } from "@/components/attention/format";
import { TensorTable } from "@/components/attention/TensorTable";
import { OptionGroup } from "@/components/experiments/positional-encoding/ui";
import { Badge, Panel } from "@/components/experiments/tokenization/Panel";
import { Insight } from "@/components/experiments/tokenization/lab-ui";
import { VALUES_PRESETS } from "@/content/experiments/self-attention/presets";
import { ComputeError, PresetPicker, ResetButton } from "./controls";
import { SHARPNESS, VALUE_WIDTHS, heatmapView, type HeatmapAction, type HeatmapState } from "./heatmap-state";
import { MatrixEditor } from "./MatrixEditor";
import { columnLabels, tokenLabels } from "./matrix-edit";
import { SelectableGrid } from "./SelectableGrid";

/** Explorer 4: attention weights A, a chosen query's contributions wⱼ·vⱼ, and O = A·V from lib/attention. */
export function HeatmapExplorer({ state, dispatch }: { state: HeatmapState; dispatch: Dispatch<HeatmapAction> }) {
  const view = useMemo(() => heatmapView(state), [state]);
  const tokens = tokenLabels(state.value.length);
  const dV = state.value[0]?.length ?? 0;
  const valueDims = columnLabels(dV);

  return (
    <div className="flex flex-col gap-6">
      <Panel
        title="1. Values and sharpness"
        headingId="sa-heatmap-inputs"
        aside={<Badge>Illustrative values</Badge>}
        description="The queries and keys are the lesson's, so the weights start as the lesson's. Edit V, or make the weights flatter or sharper."
      >
        <PresetPicker presets={VALUES_PRESETS} current={state.preset} onSelect={(id) => dispatch({ type: "loadPreset", id })} />
        <div className="flex flex-wrap gap-x-6 gap-y-3">
          <OptionGroup label="Weights" options={SHARPNESS.map((option) => ({ value: option.value, label: option.label }))} value={state.sharpness} onChange={(value) => dispatch({ type: "setSharpness", value })} />
          <OptionGroup label="dᵥ" options={VALUE_WIDTHS.map((value) => ({ value, label: String(value) }))} value={dV} onChange={(value) => dispatch({ type: "setWidth", dV: value })} />
        </div>
        <MatrixEditor name="V" role="value" rowLabels={tokens} columnLabels={valueDims} values={state.value} onInput={(row, column, raw) => dispatch({ type: "setValue", row, column, raw })} />
        <ResetButton onReset={() => dispatch({ type: "reset" })} />
      </Panel>

      {!view.ok ? (
        <ComputeError message={view.message} />
      ) : (
        <Panel title="2. Attention weights and the output" headingId="sa-heatmap-output" description="Choose a query. Its row of A says how much of each value goes into its output.">
          <SelectableGrid
            name="A"
            caption="Attention weights A: each row sums to 1. Choose a query on the left."
            rowLabels={tokens}
            columnLabels={tokens}
            values={view.value.result.weights}
            digits={2}
            colour="weights"
            mode="row"
            selectedRow={view.value.row}
            onSelect={(row) => dispatch({ type: "selectRow", row })}
          />
          <ContributionsFigure
            id="sa-heatmap-contributions"
            caption={`Output for query ${tokens[view.value.row]}: each value times its weight, then summed`}
            query={tokens[view.value.row] ?? ""}
            keys={tokens}
            weights={view.value.result.weights[view.value.row] ?? []}
            values={state.value}
            contributions={view.value.contributions}
            output={view.value.result.output[view.value.row] ?? []}
            note="Contributions from valueContributions and the output from scaledDotProductAttention, both in lib/attention."
          />
          <div className="-mx-1 overflow-x-auto px-1 pb-1">
            <table className="w-full min-w-max border-collapse text-right text-sm">
              <caption className="pb-2 text-left text-sm font-medium text-fg">A weighted average stays inside the values’ range</caption>
              <thead className="text-xs text-muted">
                <tr>
                  <th scope="col" className="py-1 pr-4 text-left font-medium">Column</th>
                  <th scope="col" className="px-3 py-1 font-medium">Smallest value</th>
                  <th scope="col" className="px-3 py-1 font-medium">Output</th>
                  <th scope="col" className="px-3 py-1 font-medium">Largest value</th>
                  <th scope="col" className="py-1 pl-3 text-left font-medium">Inside?</th>
                </tr>
              </thead>
              <tbody className="font-mono text-xs sm:text-sm">
                {view.value.bounds.map((bound, c) => (
                  <tr key={c} className="border-t border-line text-fg/85">
                    <th scope="row" className="py-1.5 pr-4 text-left font-normal text-muted">{valueDims[c]}</th>
                    <td className="px-3 py-1.5">{formatCell(bound.min, 2)}</td>
                    <td className="px-3 py-1.5 font-semibold text-fg">{formatCell(bound.output, 4)}</td>
                    <td className="px-3 py-1.5">{formatCell(bound.max, 2)}</td>
                    <td className="py-1.5 pl-3 text-left font-sans">{bound.inside ? "✓ yes" : "✗ no"}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
          <div className="-mx-1 overflow-x-auto px-1 pb-1">
            <TensorTable tensor={{ name: "O = A·V", rowLabels: tokens, columnLabels: valueDims, values: view.value.result.output, digits: 4 }} role="value" highlightRow={view.value.row} />
          </div>
          <Insight title="Why the output stays in range">
            The weights of a row that is not fully masked are non-negative and sum to 1, so each output is a weighted average of the values: every
            number lies between the smallest and largest value in its column. Sharper weights pull the output towards one value; flatter weights pull it
            towards the plain average.
          </Insight>
        </Panel>
      )}
    </div>
  );
}
