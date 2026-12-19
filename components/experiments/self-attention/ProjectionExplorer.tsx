import { useMemo, type Dispatch } from "react";
import { ROLE_STYLE, formatCell } from "@/components/attention/format";
import { TensorTable } from "@/components/attention/TensorTable";
import { OptionGroup } from "@/components/experiments/positional-encoding/ui";
import { Badge, Panel } from "@/components/experiments/tokenization/Panel";
import { Insight } from "@/components/experiments/tokenization/lab-ui";
import { PROJECTION_PRESETS } from "@/content/experiments/self-attention/presets";
import type { TensorData } from "@/content/lessons/types";
import { ComputeError, PresetPicker, ResetButton, Working, dotTerms } from "./controls";
import { MatrixEditor } from "./MatrixEditor";
import { columnLabels, tokenLabels } from "./matrix-edit";
import { TOKEN_COUNTS, WIDTHS, projectionView, sizesOf, type ProjectionAction, type ProjectionState, type Role } from "./projection-state";

const ROLES: readonly { role: Role; weight: "wq" | "wk" | "wv"; bias: "bq" | "bk" | "bv"; output: string; weightName: string }[] = [
  { role: "query", weight: "wq", bias: "bq", output: "Q", weightName: "Wq" },
  { role: "key", weight: "wk", bias: "bk", output: "K", weightName: "Wk" },
  { role: "value", weight: "wv", bias: "bv", output: "V", weightName: "Wv" },
];

/** Explorer 1: edit X, Wq, Wk and Wv; Q, K and V come from createQueryKeyValue in lib/attention. */
export function ProjectionExplorer({ state, dispatch }: { state: ProjectionState; dispatch: Dispatch<ProjectionAction> }) {
  const view = useMemo(() => projectionView(state), [state]);
  const { n, dModel, dK, dV } = sizesOf(state);
  const tokens = tokenLabels(n);
  const modelDims = columnLabels(dModel, "d");
  const tensor = (name: string, values: readonly (readonly number[])[], rows: readonly string[], columns: readonly string[]): TensorData => ({ name, rowLabels: rows, columnLabels: columns, values, digits: 2 });
  const selected = ROLES.find((r) => r.role === state.target) ?? (ROLES[0] as (typeof ROLES)[number]);

  return (
    <div className="flex flex-col gap-6">
      <Panel title="1. Input and learned weights" headingId="sa-projection-inputs" aside={<Badge>Illustrative values</Badge>} description="Edit any number (between −9.99 and 9.99), change the sizes, or pick an example. The weights are hand-made, not trained.">
        <PresetPicker presets={PROJECTION_PRESETS} current={state.preset} onSelect={(id) => dispatch({ type: "loadPreset", id })} />
        <div className="flex flex-wrap gap-x-6 gap-y-3">
          <OptionGroup label="Tokens n" options={TOKEN_COUNTS.map((value) => ({ value, label: String(value) }))} value={n} onChange={(value) => dispatch({ type: "setSize", n: value })} />
          <OptionGroup label="d_model" options={WIDTHS.map((value) => ({ value, label: String(value) }))} value={dModel} onChange={(value) => dispatch({ type: "setSize", dModel: value })} />
          <OptionGroup label="dₖ (queries and keys)" options={WIDTHS.map((value) => ({ value, label: String(value) }))} value={dK} onChange={(value) => dispatch({ type: "setSize", dK: value })} />
          <OptionGroup label="dᵥ (values)" options={WIDTHS.map((value) => ({ value, label: String(value) }))} value={dV} onChange={(value) => dispatch({ type: "setSize", dV: value })} />
        </div>
        <MatrixEditor name="X" rowLabels={tokens} columnLabels={modelDims} values={state.x} onInput={(row, column, raw) => dispatch({ type: "setCell", matrix: "x", row, column, raw })} />
        <div className="flex flex-wrap gap-x-8 gap-y-4">
          {ROLES.map((r) => (
            <MatrixEditor
              key={r.role}
              name={r.weightName}
              role={r.role}
              rowLabels={modelDims}
              columnLabels={columnLabels(r.role === "value" ? dV : dK)}
              values={state[r.weight]}
              onInput={(row, column, raw) => dispatch({ type: "setCell", matrix: r.weight, row, column, raw })}
            />
          ))}
        </div>
        <label className="flex items-center gap-2 text-sm text-fg">
          <input type="checkbox" checked={state.bias} onChange={() => dispatch({ type: "toggleBias" })} className="size-4 accent-blue-500" />
          Add projection biases (bq, bk, bv), each added to every row
        </label>
        {state.bias && (
          <div className="flex flex-wrap gap-x-8 gap-y-4">
            {ROLES.map((r) => (
              <MatrixEditor
                key={r.bias}
                name={r.bias}
                role={r.role}
                rowLabels={["bias"]}
                columnLabels={columnLabels(r.role === "value" ? dV : dK)}
                values={[state[r.bias]]}
                onInput={(_row, column, raw) => dispatch({ type: "setBias", vector: r.bias, index: column, raw })}
              />
            ))}
          </div>
        )}
        <ResetButton onReset={() => dispatch({ type: "reset" })} />
      </Panel>

      <Panel title="2. Q, K and V" headingId="sa-projection-outputs" description="Each output row is that token's row of X times the weight matrix. Pick a cell to see its arithmetic.">
        {!view.ok ? (
          <ComputeError message={view.message} />
        ) : (
          <>
            <ol className="flex flex-col gap-4">
              {ROLES.map((r) => {
                const out = view.value.qkv[r.role];
                const width = out[0]?.length ?? 0;
                return (
                  <li key={r.role} className={`flex flex-col gap-2 border-l-4 py-1 pl-3 ${ROLE_STYLE[r.role].border}`}>
                    <p className="text-sm">
                      <span className={`font-semibold ${ROLE_STYLE[r.role].text}`}>
                        {r.output} = X · {r.weightName}
                        {state.bias ? ` + ${r.bias}` : ""}
                      </span>{" "}
                      <span className="font-mono text-xs text-muted">
                        [{n} × {dModel}] · [{dModel} × {width}] → [{n} × {width}]
                      </span>
                    </p>
                    <div className="-mx-1 overflow-x-auto px-1 pb-1">
                      <TensorTable
                        tensor={tensor(r.output, out, tokens, columnLabels(width))}
                        role={r.role}
                        {...(state.target === r.role ? { highlightRow: state.row, highlightColumn: state.column } : {})}
                      />
                    </div>
                  </li>
                );
              })}
            </ol>

            <div className="flex flex-wrap gap-x-6 gap-y-3">
              <OptionGroup
                label="Output"
                options={ROLES.map((r) => ({ value: r.role, label: r.output }))}
                value={state.target}
                onChange={(target) => dispatch({ type: "select", target, row: state.row, column: Math.min(state.column, (target === "value" ? dV : dK) - 1) })}
              />
              <OptionGroup label="Row (token)" options={tokens.map((label, i) => ({ value: i, label }))} value={state.row} onChange={(row) => dispatch({ type: "select", target: state.target, row, column: state.column })} />
              <OptionGroup
                label="Column"
                options={columnLabels(state.target === "value" ? dV : dK).map((label, i) => ({ value: i, label }))}
                value={state.column}
                onChange={(column) => dispatch({ type: "select", target: state.target, row: state.row, column })}
              />
            </div>
            <div className="flex flex-wrap items-start gap-4">
              <div className="-mx-1 overflow-x-auto px-1 pb-1">
                <TensorTable tensor={tensor("X", state.x, tokens, modelDims)} highlightRow={state.row} />
              </div>
              <div className="-mx-1 overflow-x-auto px-1 pb-1">
                <TensorTable tensor={tensor(selected.weightName, state[selected.weight], modelDims, columnLabels(state.target === "value" ? dV : dK))} role={selected.role} highlightColumn={state.column} />
              </div>
            </div>
            <Working>
              {selected.output}[{tokens[state.row]}][c{state.column}] = row {tokens[state.row]} of X · column c{state.column} of {selected.weightName}
              {view.value.working.bias !== null ? ` + ${selected.bias}[c${state.column}]` : ""} = {dotTerms(view.value.working.inputRow, view.value.working.weightColumn)}
              {view.value.working.bias !== null ? ` + ${formatCell(view.value.working.bias)}` : ""} = {formatCell(view.value.working.result, 2)}
            </Working>
            <Insight title="Same input, three different matrices">
              Q, K and V all start from the same rows of X; only the learned matrices differ. Queries and keys must share a width (dₖ = {dK}) because every
              query is compared with every key. Values are never compared, so their width is independent: here dᵥ = {dV}.
            </Insight>
          </>
        )}
      </Panel>
    </div>
  );
}
