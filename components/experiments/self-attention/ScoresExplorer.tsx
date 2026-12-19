import { useMemo, type Dispatch } from "react";
import { formatCell } from "@/components/attention/format";
import { TensorTable } from "@/components/attention/TensorTable";
import { OptionGroup } from "@/components/experiments/positional-encoding/ui";
import { Badge, Panel } from "@/components/experiments/tokenization/Panel";
import { Insight } from "@/components/experiments/tokenization/lab-ui";
import { SCORES_PRESETS } from "@/content/experiments/self-attention/presets";
import { ComputeError, PresetPicker, ResetButton, Working, dotTerms } from "./controls";
import { MatrixEditor } from "./MatrixEditor";
import { columnLabels, tokenLabels } from "./matrix-edit";
import { COUNTS, KEY_WIDTHS, scoresView, type ScoresAction, type ScoresState } from "./scores-state";
import { SelectableGrid } from "./SelectableGrid";

/** Explorer 2: S = QKᵀ from calculateAttentionScores, with any one cell explained. */
export function ScoresExplorer({ state, dispatch }: { state: ScoresState; dispatch: Dispatch<ScoresAction> }) {
  const view = useMemo(() => scoresView(state), [state]);
  const queries = tokenLabels(state.query.length, "q");
  const keys = tokenLabels(state.key.length, "k");
  const dK = state.query[0]?.length ?? 0;
  const dims = columnLabels(dK);

  return (
    <div className="flex flex-col gap-6">
      <Panel title="1. Queries and keys" headingId="sa-scores-inputs" aside={<Badge>Illustrative values</Badge>} description="Edit the queries and keys directly, or pick an example. They need the same width dₖ, not the same count.">
        <PresetPicker presets={SCORES_PRESETS} current={state.preset} onSelect={(id) => dispatch({ type: "loadPreset", id })} />
        <div className="flex flex-wrap gap-x-6 gap-y-3">
          <OptionGroup label="Queries" options={COUNTS.map((value) => ({ value, label: String(value) }))} value={state.query.length} onChange={(value) => dispatch({ type: "setSize", queries: value })} />
          <OptionGroup label="Keys" options={COUNTS.map((value) => ({ value, label: String(value) }))} value={state.key.length} onChange={(value) => dispatch({ type: "setSize", keys: value })} />
          <OptionGroup label="dₖ" options={KEY_WIDTHS.map((value) => ({ value, label: String(value) }))} value={dK} onChange={(value) => dispatch({ type: "setSize", dK: value })} />
        </div>
        <div className="flex flex-wrap gap-x-8 gap-y-4">
          <MatrixEditor name="Q" role="query" rowLabels={queries} columnLabels={dims} values={state.query} onInput={(row, column, raw) => dispatch({ type: "setCell", matrix: "query", row, column, raw })} />
          <MatrixEditor name="K" role="key" rowLabels={keys} columnLabels={dims} values={state.key} onInput={(row, column, raw) => dispatch({ type: "setCell", matrix: "key", row, column, raw })} />
        </div>
        <ResetButton onReset={() => dispatch({ type: "reset" })} />
      </Panel>

      <Panel title="2. S = Q · Kᵀ" headingId="sa-scores-matrix" description="Transposing K turns each key into a column, so row i of Q times column j of Kᵀ is the dot product qᵢ · kⱼ. Select any score.">
        {!view.ok ? (
          <ComputeError message={view.message} />
        ) : (
          <>
            <div className="flex flex-wrap items-start gap-4">
              <div className="-mx-1 overflow-x-auto px-1 pb-1">
                <TensorTable tensor={{ name: "Q", rowLabels: queries, columnLabels: dims, values: state.query }} role="query" highlightRow={state.row} />
              </div>
              <div className="-mx-1 overflow-x-auto px-1 pb-1">
                <TensorTable tensor={{ name: "Kᵀ", rowLabels: dims, columnLabels: keys, values: view.value.keyTransposed }} role="key" highlightColumn={state.column} />
              </div>
            </div>
            <SelectableGrid
              name="S"
              caption={`S = QKᵀ: [${state.query.length} × ${dK}] · [${dK} × ${state.key.length}] → [${state.query.length} × ${state.key.length}]. Rows are queries, columns are keys.`}
              rowLabels={queries}
              columnLabels={keys}
              values={view.value.scores}
              colour="scores"
              mode="cell"
              selectedRow={state.row}
              selectedColumn={state.column}
              onSelect={(row, column) => dispatch({ type: "select", row, column })}
            />
            <Working>
              S[{queries[state.row]}][{keys[state.column]}] = {queries[state.row]} · {keys[state.column]} = {dotTerms(view.value.working.query, view.value.working.key)} ={" "}
              {formatCell(view.value.working.score, 2)}
            </Working>
            <Insight title="Scores are not probabilities">
              A score can be negative, zero or larger than 1, and a row does not add up to anything in particular. Blue cells are positive, amber
              negative. Scaling and softmax (next explorer) turn each row into weights.
            </Insight>
            <Insight title="Is S symmetric?">
              {view.value.symmetric === null
                ? `No: S is ${state.query.length} × ${state.key.length}, not square, because there are different numbers of queries and keys.`
                : view.value.symmetric
                  ? "Yes, here every S[i][j] equals S[j][i]. That happens when keys equal queries; with separate learned Wq and Wk it is not guaranteed."
                  : `No: S[${view.value.asymmetricPair?.i}][${view.value.asymmetricPair?.j}] = ${formatCell(view.value.scores[view.value.asymmetricPair?.i ?? 0]?.[view.value.asymmetricPair?.j ?? 0] ?? 0, 2)} but S[${view.value.asymmetricPair?.j}][${view.value.asymmetricPair?.i}] = ${formatCell(view.value.scores[view.value.asymmetricPair?.j ?? 0]?.[view.value.asymmetricPair?.i ?? 0] ?? 0, 2)}. How query i matches key j need not equal how query j matches key i.`}
            </Insight>
          </>
        )}
      </Panel>
    </div>
  );
}
