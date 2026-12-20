"use client";

import { useMemo, type Dispatch, type ReactNode } from "react";
import { ComputeError, PaddingToggles, ResetButton, Working } from "@/components/experiments/self-attention/controls";
import { columnLabels, tokenLabels } from "@/components/experiments/self-attention/matrix-edit";
import { Badge, Panel } from "@/components/experiments/tokenization/Panel";
import { headStyle } from "@/components/multi-head/palette";
import { GroupedTensor, MathText, MiniMatrix, PlayerControls, Scroll, ToggleGroup, usePlayer, WeightGrid } from "@/components/multi-head/ui";
import { MAX_TOKENS, WEIGHT_SOURCES } from "@/content/experiments/multi-head-attention/presets";
import type { TensorData } from "@/content/lessons/types";
import { factor, headOptions, number, OptionGroup, PresetPicker, StageRail, TokenArcs, tokenOptions, VectorStrip } from "./lab-ui";
import { HEAD_COUNTS, HEAD_PRESETS, HEAD_STAGES, headView, MASK_MODES, type HeadAction, type HeadState, type HeadView } from "./head-state";

const ROLE_HEX = { query: "#38bdf8", key: "#34d399", value: "#a78bfa" } as const;
const tensor = (name: string, values: readonly (readonly number[])[], rows: readonly string[], cols: readonly string[], digits = 2): TensorData => ({ name, values, rowLabels: rows, columnLabels: cols, digits });

function Row({ label, children }: { label: string; children: ReactNode }) {
  return (
    <tr className="border-t border-line">
      <th scope="row" className="px-2 py-1 text-left font-sans text-xs font-normal whitespace-nowrap text-muted">
        <MathText text={label} />
      </th>
      {children}
    </tr>
  );
}

/** The selected query's row through masking and softmax: one column per key. */
function SoftmaxTable({ view, tokens }: { view: HeadView; tokens: readonly string[] }) {
  const q = view.query;
  const head = view.head;
  const cell = (value: number, blocked: boolean, key: number) => (
    <td key={key} className={`px-2 py-1 text-right tabular-nums ${blocked ? "text-muted" : "text-fg"}`}>
      {number(value, 3)}
    </td>
  );
  const blocked = (j: number) => head.allowed[q]?.[j] === false;
  return (
    <Scroll label="Softmax working for the selected query">
      <table className="w-max border-collapse font-mono text-xs">
        <caption className="sr-only">Softmax of query {tokens[q]}&rsquo;s scores, one column per key</caption>
        <thead>
          <tr>
            <td />
            {tokens.map((token, j) => (
              <th key={token} scope="col" className={`px-2 py-1 text-right font-normal ${blocked(j) ? "text-red-300" : "text-muted"}`}>
                {token}
                {blocked(j) ? " ✗" : ""}
              </th>
            ))}
          </tr>
        </thead>
        <tbody>
          <Row label="score s_j">{(head.scores[q] ?? []).map((s, j) => cell(s, blocked(j), j))}</Row>
          <Row label={`× ${number(head.scale, 4)}`}>{(head.scaledScores[q] ?? []).map((s, j) => cell(s, blocked(j), j))}</Row>
          <Row label="+ M">{(head.maskedScores[q] ?? []).map((s, j) => cell(s, blocked(j), j))}</Row>
          {view.softmax && (
            <>
              <Row label={`− max (${number(view.softmax.max, 3)})`}>{view.softmax.shifted.map((s, j) => cell(s, blocked(j), j))}</Row>
              <Row label="exp(s − max)">{view.softmax.exponentials.map((s, j) => cell(s, blocked(j), j))}</Row>
              <Row label={`÷ ${number(view.softmax.total, 4)}`}>{view.softmax.weights.map((s, j) => cell(s, blocked(j), j))}</Row>
            </>
          )}
        </tbody>
      </table>
    </Scroll>
  );
}

function FullyMaskedNote({ token }: { token: string }) {
  return (
    <p role="status" className="rounded-xl border border-red-400/50 bg-red-500/10 px-4 py-3 text-sm leading-6 text-red-100">
      Query {token} may attend to <strong>no key</strong>: every score is −∞, and softmax would be 0 ÷ 0. The library detects the row before softmax and follows its documented policy:
      weights 0, output 0, and <code className="font-mono">fullyMaskedRows[{token.slice(1)}]</code> = true. Every head receives the same mask, so this query is fully masked in every head.
    </p>
  );
}

/** The current stage's picture and working. */
function StageBody({ stage, view, tokens }: { stage: (typeof HEAD_STAGES)[number]["id"]; view: HeadView; tokens: readonly string[] }) {
  const { head, query } = view;
  const h = head.head;
  const hex = headStyle(h).hex;
  const dK = head.shape.dK;
  const dV = head.shape.dV;
  const qName = `Q_${h + 1}`;
  const kName = `K_${h + 1}`;
  const vName = `V_${h + 1}`;
  switch (stage) {
    case "qkv":
      return (
        <>
          <Scroll label="This head's queries, keys and values">
            <div className="flex w-max items-start gap-4">
              <GroupedTensor tensor={tensor(qName, head.query, tokens, columnLabels(dK))} headOffset={h} nameClass="text-sky-300" highlightRow={query} />
              <GroupedTensor tensor={tensor(kName, head.key, tokens, columnLabels(dK))} headOffset={h} nameClass="text-emerald-300" />
              <GroupedTensor tensor={tensor(vName, head.value, tokens, columnLabels(dV))} headOffset={h} nameClass="text-violet-300" />
            </div>
          </Scroll>
          <p className="text-sm text-muted">
            <MathText text={`This head's d_k = ${dK} query and key columns and d_v = ${dV} value columns, cut from the packed projections X·Wq, X·Wk and X·Wv. The highlighted row is the query being followed.`} />
          </p>
        </>
      );
    case "scores":
      return (
        <>
          <VectorStrip name={`q = ${qName}[${tokens[query]}]`} values={head.query[query] ?? []} hex={ROLE_HEX.query} />
          <Working>
            {head.key.map((key, j) => (
              <span key={j} className="block">
                q·k<sub>{j}</sub> = {(view.scoreTerms[j] ?? []).map((_, c) => `${factor(head.query[query]?.[c] ?? 0, 3)}·${factor(key[c] ?? 0, 3)}`).join(" + ")} = {number(head.scores[query]?.[j] ?? 0, 3)}
              </span>
            ))}
          </Working>
          <Scroll label="The head's score matrix">
            <GroupedTensor tensor={tensor(`S_${h + 1} = ${qName}·${kName}^T`, head.scores, tokens, tokens)} highlightRow={query} />
          </Scroll>
        </>
      );
    case "scaled":
    case "masked":
      return (
        <>
          <SoftmaxTable view={{ ...view, softmax: null }} tokens={tokens} />
          <p className="text-sm text-muted">
            {stage === "scaled" ? (
              <>
                Each score is multiplied by 1/√d_k = 1/√{dK} = {number(head.scale, 4)}, so dot products of wider heads do not push softmax into saturation.
              </>
            ) : (
              <>A blocked key&rsquo;s scaled score is replaced by −∞; allowed keys are unchanged (M adds 0).</>
            )}
          </p>
        </>
      );
    case "softmax":
      return view.fullyMasked ? <FullyMaskedNote token={tokens[query] ?? ""} /> : <SoftmaxTable view={view} tokens={tokens} />;
    case "weights":
      return (
        <>
          {view.fullyMasked && <FullyMaskedNote token={tokens[query] ?? ""} />}
          <div className="flex flex-wrap items-start gap-6">
            <Scroll label={`Attention weights of head ${h + 1}`}>
              <WeightGrid label={`A_${h + 1}`} tokens={tokens} weights={head.weights} hex={hex} selectedRow={query} allowed={head.allowed} fullyMasked={head.fullyMaskedRows} />
            </Scroll>
            <div className="min-w-0 flex-1">
              <TokenArcs tokens={tokens} weights={head.weights[query] ?? []} allowed={head.allowed[query] ?? []} query={query} hex={hex} label={`Head ${h + 1}`} />
            </div>
          </div>
        </>
      );
    case "weighted":
      return view.fullyMasked ? (
        <FullyMaskedNote token={tokens[query] ?? ""} />
      ) : (
        <div className="flex flex-col gap-2">
          {view.contributions.map((row, j) => (
            <div key={j} className="flex flex-wrap items-end gap-3">
              <span className="w-28 font-mono text-xs text-muted">
                {number(head.weights[query]?.[j] ?? 0, 3)} × v<sub>{j}</sub> =
              </span>
              <VectorStrip name={`w_${j}·v_${j}`} values={row} hex={ROLE_HEX.value} />
            </div>
          ))}
        </div>
      );
    case "output":
      return (
        <>
          <VectorStrip name={`head_${h + 1}[${tokens[query]}]`} values={head.output[query] ?? []} hex={hex} />
          <Scroll label={`Every output row of head ${h + 1}`}>
            <GroupedTensor tensor={tensor(`head_${h + 1} = A_${h + 1}·${vName}`, head.output, tokens, columnLabels(dV), 3)} headOffset={h} nameClass={headStyle(h).text} highlightRow={query} />
          </Scroll>
          <p className="text-sm text-muted">
            {view.fullyMasked ? "A fully masked query’s output row is all 0." : "The sum of the weighted value rows. Every head produces such a row for every token; the next explorer joins them."}
          </p>
        </>
      );
  }
}

/** Explorer 3: one head's attention, one stage at a time, for one query. */
export function HeadExplorer({ state, dispatch }: { state: HeadState; dispatch: Dispatch<HeadAction> }) {
  const view = useMemo(() => headView(state), [state]);
  const tokens = tokenLabels(state.n);
  const player = usePlayer(HEAD_STAGES.length, 1600);
  const stage = HEAD_STAGES[player.step] ?? HEAD_STAGES[0];
  const usesPadding = state.mask === "padding" || state.mask === "both";

  return (
    <div className="flex flex-col gap-6">
      <Panel title="1. Choose a head, a query and a mask" headingId="mh-head-config" aside={<Badge>d_model = 8</Badge>} description={<MathText text="The same mask reaches every head. The weights are the lesson's hand-made matrices or reproducible synthetic values, never trained ones." />}>
        <PresetPicker presets={HEAD_PRESETS} current={state.preset} onSelect={(id) => dispatch({ type: "loadPreset", id })} />
        <div className="flex flex-wrap gap-x-6 gap-y-3">
          <OptionGroup label="Tokens n" options={Array.from({ length: MAX_TOKENS }, (_, i) => ({ value: i + 1, label: String(i + 1) }))} value={state.n} onChange={(n) => dispatch({ type: "setLength", n })} />
          <OptionGroup label="Heads h (d_k = 8 / h)" options={HEAD_COUNTS.map((value) => ({ value, label: String(value) }))} value={state.heads} onChange={(heads) => dispatch({ type: "setHeads", heads })} />
          <OptionGroup label="Weights" options={WEIGHT_SOURCES.map((s) => ({ value: s.value, label: s.label }))} value={state.source} onChange={(source) => dispatch({ type: "setSource", source })} />
          <OptionGroup label="Mask" options={MASK_MODES.map((m) => ({ value: m.value, label: m.label }))} value={state.mask} onChange={(mask) => dispatch({ type: "setMask", mask })} />
        </div>
        {usesPadding && <PaddingToggles labels={tokens} padding={state.padding} onToggle={(index) => dispatch({ type: "togglePadding", index })} />}
        <div className="flex flex-wrap gap-4">
          <ToggleGroup label="Head" options={headOptions(state.heads)} value={state.head} onChange={(head) => dispatch({ type: "selectHead", head })} />
          <ToggleGroup label="Query" options={tokenOptions(tokens)} value={state.query} onChange={(query) => dispatch({ type: "selectQuery", query })} />
        </div>
        <ResetButton onReset={() => dispatch({ type: "reset" })} />
      </Panel>

      {!view.ok ? (
        <ComputeError message={view.message} />
      ) : (
        <Panel title={`2. Head ${view.value.head.head + 1}, query ${tokens[view.value.query]}: every step`} headingId="mh-head-steps" description={<MathText text="Play steps through the pipeline; pick any stage to jump to it. The thumbnails show the whole head; the working follows the selected query." />}>
          <PlayerControls player={player} label="Head pipeline" stepLabel={stage.label} />
          <StageRail label="Stages of one head" stages={HEAD_STAGES.map((s) => ({ id: s.id, label: s.label.split(":")[0] ?? s.label }))} current={stage.id} onSelect={(id) => player.goTo(HEAD_STAGES.findIndex((s) => s.id === id))} />
          <Scroll label="Thumbnails of every stage">
            <div className="flex w-max items-end gap-3" aria-hidden="true">
              {[
                { id: "qkv", name: `Q_${view.value.head.head + 1}`, values: view.value.head.query, hex: ROLE_HEX.query },
                { id: "scores", name: "S", values: view.value.head.scores, hex: headStyle(view.value.head.head).hex },
                { id: "scaled", name: "S×scale", values: view.value.head.scaledScores, hex: headStyle(view.value.head.head).hex },
                { id: "weights", name: "A", values: view.value.head.weights, hex: headStyle(view.value.head.head).hex },
                { id: "output", name: "head", values: view.value.head.output, hex: headStyle(view.value.head.head).hex },
              ].map((thumb) => (
                <span key={thumb.id} className={`rounded-md p-1 ${thumb.id === stage.id || (thumb.id === "weights" && stage.id === "softmax") ? "ring-2 ring-accent" : ""}`}>
                  <MiniMatrix name={thumb.name} values={thumb.values} hex={thumb.hex} cell={9} />
                </span>
              ))}
            </div>
          </Scroll>
          <div className="flex min-w-0 flex-col gap-3 rounded-xl border border-line bg-canvas/40 p-4">
            <p className="text-sm font-medium text-fg">
              <MathText text={stage.label} />
            </p>
            <StageBody stage={stage.id} view={view.value} tokens={tokens} />
          </div>
        </Panel>
      )}
    </div>
  );
}
