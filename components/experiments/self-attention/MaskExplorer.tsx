import { useMemo, type Dispatch } from "react";
import { MaskFigure } from "@/components/attention/AttentionFigures";
import { formatCell } from "@/components/attention/format";
import { OptionGroup } from "@/components/experiments/positional-encoding/ui";
import { Badge, Panel } from "@/components/experiments/tokenization/Panel";
import { Insight } from "@/components/experiments/tokenization/lab-ui";
import { MASK_PRESETS } from "@/content/experiments/self-attention/presets";
import { ComputeError, PaddingToggles, PresetPicker, ResetButton } from "./controls";
import { MAX_LENGTH, MIN_LENGTH, maskView, type MaskAction, type MaskState } from "./mask-state";
import { tokenLabels } from "./matrix-edit";
import { SelectableGrid } from "./SelectableGrid";

const LENGTHS = Array.from({ length: MAX_LENGTH - MIN_LENGTH + 1 }, (_, i) => MIN_LENGTH + i);
const row = (values: readonly number[], digits = 4) => `[${values.map((v) => formatCell(v, digits)).join(", ")}]`;

/** Explorer 5: unmasked, causal, padding and combined masks, with their effect on softmax, from lib/attention. */
export function MaskExplorer({ state, dispatch }: { state: MaskState; dispatch: Dispatch<MaskAction> }) {
  const view = useMemo(() => maskView(state), [state]);
  const tokens = state.padding.map((real, i) => (real ? (tokenLabels(state.n)[i] ?? "") : `${tokenLabels(state.n)[i] ?? ""} PAD`));
  const labels = tokenLabels(state.n);

  return (
    <div className="flex flex-col gap-6">
      <Panel title="1. Sequence and masks" headingId="sa-mask-inputs" aside={<Badge>Illustrative inputs</Badge>} description="Choose the length (1 to 8), switch the causal mask, and mark positions as padding.">
        <PresetPicker presets={MASK_PRESETS} current={state.preset} onSelect={(id) => dispatch({ type: "loadPreset", id })} />
        <div className="flex flex-wrap gap-x-6 gap-y-3">
          <OptionGroup label="Sequence length n" options={LENGTHS.map((value) => ({ value, label: String(value) }))} value={state.n} onChange={(n) => dispatch({ type: "setLength", n })} />
          <OptionGroup
            label="Causal mask"
            options={[
              { value: "off", label: "Off (bidirectional)" },
              { value: "on", label: "On (no future keys)" },
            ]}
            value={state.causal ? "on" : "off"}
            onChange={(value) => dispatch({ type: "setCausal", causal: value === "on" })}
          />
        </div>
        <PaddingToggles labels={labels} padding={state.padding} onToggle={(index) => dispatch({ type: "togglePadding", index })} />
        <ResetButton onReset={() => dispatch({ type: "reset" })} />
      </Panel>

      {!view.ok ? (
        <ComputeError message={view.message} />
      ) : (
        <>
          <Panel title="2. Four masks, side by side" headingId="sa-mask-grids" description="In this library true (✓) means “may attend” and false (✗) means blocked. The applied mask is the AND of the causal and padding masks.">
            <div className="grid gap-4 md:grid-cols-2">
              <MaskFigure id="sa-mask-none" caption="No mask: every key allowed" rowLabels={labels} columnLabels={tokens} allowed={view.value.unmasked} />
              <MaskFigure id="sa-mask-causal" caption="Causal only: keys 0 … i for query i" rowLabels={labels} columnLabels={tokens} allowed={view.value.causalOnly} />
              <MaskFigure id="sa-mask-padding" caption="Padding only: padding keys blocked for every query" rowLabels={labels} columnLabels={tokens} allowed={view.value.paddingOnly} />
              <MaskFigure
                id="sa-mask-applied"
                caption={`Applied: ${state.causal ? "causal" : "no causal mask"}${view.value.hasPadding ? " AND padding" : ", no padding"}`}
                rowLabels={labels}
                columnLabels={tokens}
                allowed={view.value.applied}
              />
            </div>
          </Panel>

          <Panel title="3. One query before and after masking" headingId="sa-mask-row" description="Blocked scores become −∞ before softmax, so their weights are exactly 0 and the rest still sum to 1.">
            <SelectableGrid
              name="A"
              caption="Masked attention weights: choose a query"
              rowLabels={labels}
              columnLabels={tokens}
              values={view.value.masked.weights}
              allowed={view.value.applied}
              colour="weights"
              mode="row"
              selectedRow={state.row}
              onSelect={(r) => dispatch({ type: "selectRow", row: r })}
            />
            <dl className="grid gap-2 text-sm sm:grid-cols-[auto_minmax(0,1fr)] sm:gap-x-4">
              <dt className="text-muted">Allowed keys</dt>
              <dd className="font-mono text-fg">{view.value.allowedKeys.length ? view.value.allowedKeys.map((j) => tokens[j]).join(", ") : "none: this row is fully masked"}</dd>
              <dt className="text-muted">Scaled scores + M</dt>
              <dd className="font-mono break-words text-fg">{row(view.value.masked.maskedScores[state.row] ?? [], 2)}</dd>
              <dt className="text-muted">Weights with the mask</dt>
              <dd className="font-mono break-words text-fg">{row(view.value.masked.weights[state.row] ?? [])}</dd>
              <dt className="text-muted">Weights without a mask</dt>
              <dd className="font-mono break-words text-muted">{row(view.value.unmaskedResult.weights[state.row] ?? [])}</dd>
              <dt className="text-muted">Output</dt>
              <dd className="font-mono text-fg">{row(view.value.masked.output[state.row] ?? [])}</dd>
              <dt className="text-muted">fullyMaskedRows</dt>
              <dd className="font-mono break-words text-fg">[{view.value.masked.fullyMaskedRows.join(", ")}]</dd>
            </dl>
            {view.value.masked.fullyMaskedRows[state.row] && (
              <Insight title="A fully masked row">
                Every key of this query is blocked, so softmax would divide 0 by 0. This library returns zero weights and a zero output for the row and
                sets fullyMaskedRows[{state.row}] to true, so no NaN reaches the output. (Exact −∞ arithmetic gives NaN; implementations that use a large
                negative number such as −1e9 give equal weights instead.)
              </Insight>
            )}
            <Insight title="Causal and padding masks answer different questions">
              A causal mask depends only on positions: query i may attend to itself and earlier keys, never later ones (decoders). A padding mask depends
              on the data: it blocks padding keys for every query, in encoders and decoders alike. A padded query still gets a row; its output is
              computed but ignored downstream.
            </Insight>
          </Panel>

          <Panel title="4. Mask conventions differ between libraries" headingId="sa-mask-conventions">
            <div className="-mx-1 overflow-x-auto px-1 pb-1">
              <table className="w-full min-w-max border-collapse text-left text-sm">
                <thead className="text-xs text-muted">
                  <tr>
                    <th scope="col" className="py-1.5 pr-4 font-medium">Where</th>
                    <th scope="col" className="py-1.5 pr-4 font-medium">Boolean argument</th>
                    <th scope="col" className="py-1.5 font-medium">true means</th>
                  </tr>
                </thead>
                <tbody>
                  {[
                    ["This lab (lib/attention)", "mask, keyPadding", "may attend / real token"],
                    ["PyTorch scaled_dot_product_attention", "attn_mask", "“should take part in attention”"],
                    ["PyTorch nn.MultiheadAttention", "attn_mask", "“not allowed to attend”"],
                    ["PyTorch nn.MultiheadAttention", "key_padding_mask", "the key “will be ignored”"],
                  ].map(([where, argument, meaning]) => (
                    <tr key={`${where}-${argument}`} className="border-t border-line">
                      <th scope="row" className="py-1.5 pr-4 font-medium text-fg">{where}</th>
                      <td className="py-1.5 pr-4 font-mono text-xs text-muted">{argument}</td>
                      <td className="py-1.5 text-muted">{meaning}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
            <p className="text-xs leading-5 text-muted">Quoted from the PyTorch documentation. Passing a mask written for one convention to the other blocks exactly the keys it should allow.</p>
          </Panel>
        </>
      )}
    </div>
  );
}
