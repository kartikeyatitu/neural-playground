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
import { OUTPUT_PRESETS } from "@/content/experiments/multi-head-attention/presets";
import type { TensorData } from "@/content/lessons/types";
import { ContributionBars, factor, number, OptionGroup, PresetPicker, tokenOptions } from "./lab-ui";
import { OUTPUT_D_MODEL, OUTPUT_D_V, OUTPUT_MASKS, outputView, type OutputAction, type OutputState } from "./output-state";

const TOKENS = tokenLabels(3);
const FEATURES = columnLabels(OUTPUT_D_MODEL, "o");
/** Concatenated features: head 1's c0, c1 then head 2's c0, c1. */
const CONCAT_COLUMNS = Array.from({ length: OUTPUT_D_MODEL }, (_, c) => `h${Math.floor(c / OUTPUT_D_V) + 1}·c${c % OUTPUT_D_V}`);
const CONCAT_STAGES = ["Two head outputs, side by side", "Slide them together: nothing is added or averaged", "One [n × h·d_v] matrix, each head keeping its columns"];

const tensor = (name: string, values: readonly (readonly number[])[], rows: readonly string[], cols: readonly string[], digits = 3): TensorData => ({ name, values, rowLabels: rows, columnLabels: cols, digits });

/** Explorer 5: Concat(head_1, head_2) · W^O + b_O, with each head's share of every output feature. */
export function OutputExplorer({ state, dispatch }: { state: OutputState; dispatch: Dispatch<OutputAction> }) {
  const view = useMemo(() => outputView(state), [state]);
  const player = usePlayer(CONCAT_STAGES.length, 1500);

  return (
    <div className="flex flex-col gap-6">
      <Panel title="1. The output projection" headingId="mh-output-config" aside={<Badge>Editable Wᴼ and bias</Badge>} description={<MathText text="X and the head projections are fixed (the “Each head reads half” example). Edit Wᴼ and the bias b_O, and choose a mask." />}>
        <PresetPicker presets={OUTPUT_PRESETS} current={state.preset} onSelect={(id) => dispatch({ type: "loadPreset", id })} />
        <OptionGroup label="Mask" options={OUTPUT_MASKS.map((m) => ({ value: m.value, label: m.label }))} value={state.mask} onChange={(mask) => dispatch({ type: "setMask", mask })} />
        <p className="text-xs text-muted">{OUTPUT_MASKS.find((m) => m.value === state.mask)?.description}</p>
        <div className="flex flex-wrap items-start gap-6">
          <MatrixEditor name="Wᴼ" rowLabels={CONCAT_COLUMNS} columnLabels={FEATURES} values={state.wo} onInput={(row, column, raw) => dispatch({ type: "editWo", row, column, raw })} hint="Rows: concatenated features (head 1's, then head 2's). Columns: output features." />
          <div className="flex flex-col gap-2">
            <OptionGroup
              label="Output bias b_O"
              options={[
                { value: "off", label: "Off" },
                { value: "on", label: "On" },
              ]}
              value={state.useBias ? "on" : "off"}
              onChange={(value) => dispatch({ type: "setBias", useBias: value === "on" })}
            />
            {state.useBias && <MatrixEditor name="b_O" rowLabels={["b"]} columnLabels={FEATURES} values={[state.bo]} onInput={(_, column, raw) => dispatch({ type: "editBias", index: column, raw })} />}
          </div>
        </div>
        <ResetButton onReset={() => dispatch({ type: "reset" })} />
      </Panel>

      {!view.ok ? (
        <ComputeError message={view.message} />
      ) : (
        <>
          <Panel title="2. Concatenate the heads (animated)" headingId="mh-output-concat" description={<MathText text="concatenateHeads joins row i of head 1 and row i of head 2. No number changes; each head keeps its own columns and colour." />}>
            <PlayerControls player={player} label="Concatenation" stepLabel={CONCAT_STAGES[player.step] ?? ""} />
            <Scroll label="Head outputs being joined">
              <div className="w-max py-1">
                <SlidingBlocks
                  parts={view.value.result.heads.map((head) => tensor(`head_${head.head + 1}`, head.output, TOKENS, Array.from({ length: OUTPUT_D_V }, (_, c) => `h${head.head + 1}·c${c}`)))}
                  together={player.step >= 1}
                  framed={player.step < 2}
                  showCut={false}
                />
              </div>
            </Scroll>
            <div className="grid gap-4 md:grid-cols-2">
              <div className="flex min-w-0 flex-col gap-2 rounded-xl border border-emerald-400/40 bg-canvas/40 p-3">
                <p className="text-sm font-medium text-emerald-200">Concatenation: what multi-head attention does</p>
                <Scroll label="Concatenated head outputs">
                  <GroupedTensor tensor={tensor("Concat", view.value.result.concatenated, TOKENS, CONCAT_COLUMNS)} groupWidth={OUTPUT_D_V} />
                </Scroll>
                <p className="text-xs leading-5 text-muted">Width h·d_v = 4. Wᴼ can still tell which number came from which head and weigh each one separately.</p>
              </div>
              <div className="flex min-w-0 flex-col gap-2 rounded-xl border border-dashed border-line p-3">
                <p className="text-sm font-medium text-muted">Averaging: shown only for contrast</p>
                <Scroll label="Average of the head outputs">
                  <GroupedTensor tensor={tensor("(head_1 + head_2) / 2", view.value.average, TOKENS, columnLabels(OUTPUT_D_V))} />
                </Scroll>
                <p className="text-xs leading-5 text-muted">Width d_v = 2. Opposite head outputs could cancel out, and nothing could tell the heads apart afterwards. Multi-head attention never does this.</p>
              </div>
            </div>
          </Panel>

          <Panel title="3. Mix with Wᴼ: output = Concat·Wᴼ + bias" headingId="mh-output-mix" description={<MathText text="Pick an output cell. Its value is a sum over every concatenated feature, so each head contributes a part, positive or negative." />}>
            <div className="flex flex-wrap gap-4">
              <ToggleGroup label="Token" options={tokenOptions(TOKENS)} value={state.token} onChange={(token) => dispatch({ type: "selectCell", token, feature: state.feature })} />
              <ToggleGroup label="Output feature" options={tokenOptions(FEATURES)} value={state.feature} onChange={(feature) => dispatch({ type: "selectCell", token: state.token, feature })} />
            </div>
            <Scroll label="Concat times W^O">
              <div className="flex w-max items-center gap-3">
                <GroupedTensor tensor={tensor("Concat", view.value.result.concatenated, TOKENS, CONCAT_COLUMNS)} groupWidth={OUTPUT_D_V} highlightRow={state.token} />
                <span className="text-lg text-muted">·</span>
                <GroupedTensor tensor={tensor("W^O", state.wo, CONCAT_COLUMNS, FEATURES, 2)} highlightColumn={state.feature} />
                {state.useBias && <span className="text-lg text-muted">+ b_O =</span>}
                {!state.useBias && <span className="text-lg text-muted">=</span>}
                <GroupedTensor tensor={tensor("Output", view.value.result.output, TOKENS, FEATURES)} highlightCell={[state.token, state.feature]} />
              </div>
            </Scroll>
            <Working>
              {FEATURES[state.feature]}[{TOKENS[state.token]}] = {view.value.terms.map((_, r) => `${factor(view.value.result.concatenated[state.token]?.[r] ?? 0, 3)}·${factor(state.wo[r]?.[state.feature] ?? 0)}`).join(" + ")}
              {state.useBias ? ` + ${factor(view.value.bias, 3)}` : ""} = {number(view.value.result.output[state.token]?.[state.feature] ?? 0, 3)}
            </Working>
            <div className="grid gap-4 md:grid-cols-2">
              <div className="flex flex-col gap-2">
                <p className="text-sm font-medium text-fg">Each term</p>
                <ContributionBars
                  label="Every term of the selected output feature"
                  rows={view.value.terms.map((term, r) => ({ label: CONCAT_COLUMNS[r] ?? "", value: term, hex: headStyle(Math.floor(r / OUTPUT_D_V)).hex }))}
                />
              </div>
              <div className="flex flex-col gap-2">
                <p className="text-sm font-medium text-fg">Grouped by head</p>
                <ContributionBars
                  label="Each head's share of the selected output feature"
                  rows={[
                    ...view.value.perHead.map((value, h) => ({ label: `head ${h + 1}`, value, hex: headStyle(h).hex })),
                    ...(state.useBias ? [{ label: "b_O", value: view.value.bias, hex: "#94a3b8" }] : []),
                    { label: "total", value: view.value.result.output[state.token]?.[state.feature] ?? 0, hex: "#60a5fa" },
                  ]}
                />
              </div>
            </div>
          </Panel>

          <Panel title={`4. Every output feature of ${TOKENS[state.token]}`} headingId="mh-output-final" description={<MathText text="Each row splits one output feature into head 1's part, head 2's part and the bias." />}>
            <ul className="flex flex-col gap-3">
              {FEATURES.map((feature, f) => {
                const parts = view.value.byFeature[f] ?? [];
                return (
                  <li key={feature} className="flex flex-col gap-1">
                    <span className="font-mono text-xs text-fg">
                      {feature} = {number(view.value.result.output[state.token]?.[f] ?? 0, 3)}
                    </span>
                    <ContributionBars
                      label={`Parts of ${feature}`}
                      rows={[...parts.map((value, h) => ({ label: `head ${h + 1}`, value, hex: headStyle(h).hex })), ...(state.useBias ? [{ label: "b_O", value: state.bo[f] ?? 0, hex: "#94a3b8" }] : [])]}
                    />
                  </li>
                );
              })}
            </ul>
            {view.value.result.fullyMaskedRows.some(Boolean) && (
              <p role="status" className="rounded-xl border border-red-400/50 bg-red-500/10 px-4 py-3 text-sm leading-6 text-red-100">
                {TOKENS.filter((_, i) => view.value.result.fullyMaskedRows[i]).join(", ")} may attend to no key, so <HeadName head={0} /> and <HeadName head={1} /> both output 0 for it, its concatenated row is
                all 0, and its output is exactly <MathText text="b_O" /> = [{(state.useBias ? state.bo : [0, 0, 0, 0]).map((v) => number(v)).join(", ")}]
                {state.useBias ? "." : " (no bias: all 0)."} Downstream layers receive the bias, not a mixture of tokens.
              </p>
            )}
          </Panel>

          <Insight title="Why Wᴼ is needed">
            After concatenation, output features o₀ … o₃ are still each head&rsquo;s own numbers. Wᴼ is the only step in which the heads&rsquo; results are combined: with the identity
            nothing is mixed, while the sum-and-difference matrix makes every output feature depend on both heads. In a trained model Wᴼ is learned like the other weights.
          </Insight>
        </>
      )}
    </div>
  );
}
