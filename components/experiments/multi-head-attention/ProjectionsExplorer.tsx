"use client";

import { useMemo, type Dispatch } from "react";
import { MatrixEditor } from "@/components/experiments/self-attention/MatrixEditor";
import { ComputeError, ResetButton, Working } from "@/components/experiments/self-attention/controls";
import { columnLabels, tokenLabels } from "@/components/experiments/self-attention/matrix-edit";
import { Badge, Panel } from "@/components/experiments/tokenization/Panel";
import { Insight } from "@/components/experiments/tokenization/lab-ui";
import { SlidingBlocks } from "@/components/multi-head/figures/heads";
import { headStyle } from "@/components/multi-head/palette";
import { GroupedTensor, HeadName, MathText, PlayerControls, Scroll, ToggleGroup, usePlayer } from "@/components/multi-head/ui";
import { PROJECTION_PRESETS } from "@/content/experiments/multi-head-attention/presets";
import type { TensorData } from "@/content/lessons/types";
import { factor, number, OptionGroup, PresetPicker, tokenOptions } from "./lab-ui";
import { PROJECTION_D_K, PROJECTION_D_MODEL, PROJECTION_HEADS, PROJECTION_TARGETS, projectionView, type ProjectionAction, type ProjectionState } from "./projection-state";

const TOKENS = tokenLabels(3);
const X_COLUMNS = columnLabels(PROJECTION_D_MODEL, "x");
const PACKED_COLUMNS = columnLabels(PROJECTION_D_MODEL, "c");
const SPLIT_STAGES = ["One packed matrix: every head's columns side by side", "Mark the cut every d_k = 2 columns", "Each head takes its own block: values unchanged"];

const tensor = (name: string, values: readonly (readonly number[])[], rowLabels: readonly string[], cols: readonly string[]): TensorData => ({ name, values, rowLabels, columnLabels: cols, digits: 2 });

/** Explorer 2: X·W as one packed product, cut into heads, and the same heads computed separately. */
export function ProjectionsExplorer({ state, dispatch }: { state: ProjectionState; dispatch: Dispatch<ProjectionAction> }) {
  const view = useMemo(() => projectionView(state), [state]);
  const target = PROJECTION_TARGETS.find((t) => t.value === state.target) ?? (PROJECTION_TARGETS[0] as (typeof PROJECTION_TARGETS)[number]);
  const weightName = `W${target.output.toLowerCase()}`;
  const player = usePlayer(SPLIT_STAGES.length, 1500);

  return (
    <div className="flex flex-col gap-6">
      <Panel title="1. Inputs" headingId="mh-proj-inputs" aside={<Badge>Illustrative values</Badge>} description={<MathText text="X has three tokens of d_model = 4. The packed weights have h·d_k = 4 columns: columns c0–c1 belong to head 1, c2–c3 to head 2." />}>
        <PresetPicker presets={PROJECTION_PRESETS} current={state.preset} onSelect={(id) => dispatch({ type: "loadPreset", id })} />
        <OptionGroup label="Projection" options={PROJECTION_TARGETS.map((t) => ({ value: t.value, label: t.label }))} value={state.target} onChange={(value) => dispatch({ type: "setTarget", target: value })} />
        <div className="flex flex-wrap gap-6">
          <MatrixEditor name="X" rowLabels={TOKENS} columnLabels={X_COLUMNS} values={state.x} onInput={(row, column, raw) => dispatch({ type: "editX", row, column, raw })} />
          <MatrixEditor
            name={`${weightName} (packed)`}
            role={target.value}
            rowLabels={X_COLUMNS}
            columnLabels={PACKED_COLUMNS}
            values={view.ok ? view.value.weight : state.wq}
            onInput={(row, column, raw) => dispatch({ type: "editW", row, column, raw })}
            hint="Values from −9.99 to 9.99."
          />
        </div>
        <ResetButton onReset={() => dispatch({ type: "reset" })} />
      </Panel>

      {!view.ok ? (
        <ComputeError message={view.message} />
      ) : (
        <>
          <Panel title={`2. One packed product: ${target.output} = X·${weightName}`} headingId="mh-proj-product" description={<MathText text="Pick an output cell: its row of X and its column of the packed weights light up, and the dot product is written out with its running sum." />}>
            <div className="flex flex-wrap gap-4">
              <ToggleGroup label="Token (row)" options={tokenOptions(TOKENS)} value={state.token} onChange={(token) => dispatch({ type: "selectCell", token, column: state.column })} />
              <ToggleGroup
                label="Packed column"
                options={PACKED_COLUMNS.map((label, c) => ({ label, value: c, swatch: headStyle(Math.floor(c / PROJECTION_D_K)).hex }))}
                value={state.column}
                onChange={(column) => dispatch({ type: "selectCell", token: state.token, column })}
              />
            </div>
            <Scroll label="X times the packed weights">
              <div className="flex w-max items-center gap-3">
                <GroupedTensor tensor={tensor("X", state.x, TOKENS, X_COLUMNS)} highlightRow={state.token} />
                <span className="text-lg text-muted">·</span>
                <GroupedTensor tensor={tensor(weightName, view.value.weight, X_COLUMNS, PACKED_COLUMNS)} groupWidth={PROJECTION_D_K} highlightColumn={state.column} />
                <span className="text-lg text-muted">=</span>
                <GroupedTensor tensor={tensor(target.output, view.value.packed, TOKENS, PACKED_COLUMNS)} groupWidth={PROJECTION_D_K} highlightCell={[state.token, state.column]} />
              </div>
            </Scroll>
            <Working>
              {target.output}[{TOKENS[state.token]}][c{state.column}] = {view.value.cell.terms.map((term, k) => `${factor(state.x[state.token]?.[k] ?? 0, 3)}·${factor(view.value.weight[k]?.[state.column] ?? 0, 3)}`).join(" + ")} ={" "}
              {number(view.value.cell.value, 3)}
            </Working>
            <ol className="flex flex-wrap gap-2 font-mono text-xs" aria-label="Running sum">
              {view.value.cell.running.map((sum, k) => (
                <li key={k} className="rounded-lg border border-line bg-canvas px-2 py-1 text-muted">
                  after x{k}: <span className="text-fg">{number(sum)}</span>
                </li>
              ))}
            </ol>
            <p className="text-sm text-muted">
              Column c{state.column} belongs to <HeadName head={view.value.cell.head} />: it is column {view.value.cell.headColumn} of{" "}
              <MathText text={`${target.output}_${view.value.cell.head + 1}`} />.
            </p>
          </Panel>

          <Panel title="3. Split into heads (animated)" headingId="mh-proj-split" description={<MathText text="splitHeads cuts the packed result every d_k columns. Nothing is computed: each head's block keeps exactly the numbers it had." />}>
            <PlayerControls player={player} label="Head splitting" stepLabel={SPLIT_STAGES[player.step] ?? ""} />
            <Scroll label="The packed result cut into heads">
              <div className="w-max py-1">
                <SlidingBlocks
                  parts={view.value.split.map((part, h) => tensor(`${target.output}_${h + 1}`, part, TOKENS, Array.from({ length: PROJECTION_D_K }, (_, c) => `c${h * PROJECTION_D_K + c}`)))}
                  together={player.step < 2}
                  framed={player.step >= 1}
                  showCut={player.step === 1}
                />
              </div>
            </Scroll>
          </Panel>

          <Panel title="4. The same heads, computed separately" headingId="mh-proj-independent" description={<MathText text="Each head's own weights W_i are its block of packed columns. Multiplying X by each W_i separately gives the same slices as one packed product." />}>
            <div className="flex flex-col gap-4">
              {Array.from({ length: PROJECTION_HEADS }, (_, h) => (
                <Scroll key={h} label={`Head ${h + 1} computed on its own`}>
                  <div className="flex w-max items-center gap-3">
                    <GroupedTensor tensor={tensor("X", state.x, TOKENS, X_COLUMNS)} />
                    <span className="text-lg text-muted">·</span>
                    <GroupedTensor tensor={tensor(`${weightName}_${h + 1}`, view.value.headWeights[h] ?? [], X_COLUMNS, columnLabels(PROJECTION_D_K))} headOffset={h} nameClass={headStyle(h).text} />
                    <span className="text-lg text-muted">=</span>
                    <GroupedTensor tensor={tensor(`${target.output}_${h + 1}`, view.value.independent[h] ?? [], TOKENS, columnLabels(PROJECTION_D_K))} headOffset={h} nameClass={headStyle(h).text} />
                  </div>
                </Scroll>
              ))}
            </div>
            <p className={`rounded-xl px-4 py-3 text-sm ${view.value.largestDifference === 0 ? "bg-emerald-500/10 text-emerald-200" : "bg-amber-500/10 text-amber-200"}`} role="status">
              Largest difference between the split slices and the separate products: <span className="font-mono">{number(view.value.largestDifference, 6)}</span>
              {view.value.largestDifference === 0 ? " — identical, whatever values you type." : "."}
            </p>
            <Insight title="Why one packed product is enough">
              Column c of X·W depends only on column c of W. So multiplying X by the packed matrix computes every head&rsquo;s columns at once, and cutting the result
              gives exactly what each head would get on its own. Implementations pack the weights because one large product runs faster than h small ones.
            </Insight>
          </Panel>
        </>
      )}
    </div>
  );
}
