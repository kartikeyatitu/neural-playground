import { useMemo, type Dispatch } from "react";
import { MatrixGrid } from "@/components/experiments/shared/MatrixGrid";
import { NumberField } from "@/components/experiments/shared/NumberField";
import { Badge, Panel } from "@/components/experiments/tokenization/Panel";
import { Insight, pillClass } from "@/components/experiments/tokenization/lab-ui";
import { EXAMPLE_EMBEDDINGS, EXAMPLE_VOCABULARY } from "@/content/embeddings/example-data";
import { formatVector } from "@/lib/embeddings/vector-math";
import { PositionalError } from "@/lib/positional/errors";
import { addPositionToEmbedding, lookupPosition } from "@/lib/positional/learned";
import { createSinusoidalEncoding } from "@/lib/positional/sinusoidal";
import { LEARNED_MAX_POSITION, type LearnedAction, type LearnedState } from "./lab-state";
import { Slider } from "./ui";

const TOKENS = EXAMPLE_VOCABULARY.map((text, id) => ({ text, id })).filter((token) => token.id !== 0);

function VectorLine({ label, value, tone = "text-muted" }: { label: string; value: string; tone?: string }) {
  return (
    <div className="flex flex-wrap items-baseline gap-x-3 gap-y-0.5 font-mono text-sm">
      <span className="w-44 shrink-0 text-xs text-muted">{label}</span>
      <span className={tone}>{value}</span>
    </div>
  );
}

/**
 * Learned Position Table explorer: a small editable table P, a position lookup, and x = E[t] + P[pos],
 * side by side with the fixed sinusoidal vector for the same position.
 */
export function LearnedExplorer({ state, dispatch }: { state: LearnedState; dispatch: Dispatch<LearnedAction> }) {
  const embedding = useMemo(() => EXAMPLE_EMBEDDINGS[state.token] ?? [], [state.token]);
  const tokenText = EXAMPLE_VOCABULARY[state.token] ?? "";
  const rows = state.table.length;
  const inTable = state.position < rows;

  const lookup = useMemo((): { ok: true; p: readonly number[]; x: number[] } | { ok: false; message: string } => {
    try {
      const p = lookupPosition(state.table, state.position);
      return { ok: true, p, x: addPositionToEmbedding(embedding, p) };
    } catch (error) {
      if (error instanceof PositionalError) return { ok: false, message: error.message };
      throw error;
    }
  }, [state.table, state.position, embedding]);

  const sinusoidal = createSinusoidalEncoding(state.position, embedding.length);
  const xSinusoidal = addPositionToEmbedding(embedding, sinusoidal);

  return (
    <div className="flex flex-col gap-6">
      <div className="grid gap-6 xl:grid-cols-[minmax(0,1fr)_minmax(0,1fr)] xl:items-start">
        <Panel
          title="Position table P"
          headingId="learned-table-heading"
          aside={<Badge>{state.source === "example" ? "Educational example values" : `Random start, seed ${state.seed}`}</Badge>}
          description={`One row per position (0 to ${rows - 1}), d = ${embedding.length} columns. In a real model, training sets every value.`}
        >
          <div className="flex flex-wrap gap-2">
            <button type="button" aria-pressed={state.source === "example"} onClick={() => dispatch({ type: "loadExample" })} className={pillClass(state.source === "example")}>
              Example values
            </button>
            <button type="button" aria-pressed={state.source === "random"} onClick={() => dispatch({ type: "randomise" })} className={pillClass(state.source === "random")}>
              {state.source === "random" ? "New random start" : "Random start (before training)"}
            </button>
          </div>
          <MatrixGrid
            id="learned-table"
            caption={`P: ${rows} × ${embedding.length}`}
            rowLabels={state.table.map((_, position) => `pos ${position}`)}
            columnLabels={Array.from({ length: embedding.length }, (_, i) => `dim ${i}`)}
            values={state.table}
            highlightedRow={inTable ? state.position : null}
            onSelectRow={(position) => dispatch({ type: "setPosition", value: position })}
            indexHeader="Row"
            labelHeader="Position"
            compact
          />
          {inTable && (
            <fieldset className="flex flex-col gap-1.5">
              <legend className="mb-1 text-xs font-medium text-muted">Edit row {state.position}: these numbers are parameters</legend>
              <div className="flex flex-wrap gap-1.5">
                {(state.table[state.position] ?? []).map((value, column) => (
                  <NumberField
                    key={`${state.position}-${column}`}
                    label={`P[${state.position}], dimension ${column}`}
                    value={value}
                    onInput={(raw) => dispatch({ type: "setCell", row: state.position, column, raw })}
                  />
                ))}
              </div>
            </fieldset>
          )}
          <p className="text-xs leading-5 text-muted">
            Real tables are learned from data: BERT’s default configuration has 512 rows and GPT-2’s 1,024, each as wide as the model. These values are
            {state.source === "example" ? " hand-made for teaching." : " small random numbers, what a table looks like before any training step."}
          </p>
        </Panel>

        <Panel title="Lookup and addition" headingId="learned-lookup-heading" description="Pick a token and a position: x = E[token] + P[position].">
          <div className="flex flex-col gap-1.5">
            <p className="text-xs font-medium text-muted">Token (from the Embeddings example table)</p>
            <div role="group" aria-label="Token" className="flex flex-wrap gap-2">
              {TOKENS.map((token) => (
                <button key={token.id} type="button" aria-pressed={token.id === state.token} onClick={() => dispatch({ type: "setToken", id: token.id })} className={pillClass(token.id === state.token)}>
                  {token.text}
                </button>
              ))}
            </div>
          </div>
          <Slider
            label="Position"
            value={state.position}
            min={0}
            max={LEARNED_MAX_POSITION}
            hint={`The table covers positions 0 to ${rows - 1}; positions ${rows} to ${LEARNED_MAX_POSITION} are past its end.`}
            onChange={(value) => dispatch({ type: "setPosition", value })}
          />

          <div className="flex flex-col gap-1.5 rounded-xl bg-canvas p-3">
            <p className="text-sm font-medium text-fg">Learned table</p>
            <VectorLine label={`E[${tokenText}] (token)`} value={formatVector(embedding)} />
            {lookup.ok ? (
              <>
                <VectorLine label={`P[${state.position}] (looked up)`} value={formatVector(lookup.p)} />
                <VectorLine label="x = E + P" value={formatVector(lookup.x)} tone="font-semibold text-blue-300" />
              </>
            ) : (
              <p role="status" className="text-sm text-amber-200">
                {lookup.message} A learned table cannot produce a row it was never given.
              </p>
            )}
          </div>

          <label className="flex items-center gap-2 text-sm text-fg">
            <input type="checkbox" checked={state.compareSinusoidal} onChange={() => dispatch({ type: "toggleCompare" })} className="size-4 accent-blue-500" />
            Compare with the sinusoidal vector for the same position
          </label>
          {state.compareSinusoidal && (
            <div className="flex flex-col gap-1.5 rounded-xl bg-canvas p-3">
              <p className="text-sm font-medium text-fg">Sinusoidal encoding (fixed formula)</p>
              <VectorLine label={`PE(${state.position})`} value={formatVector(sinusoidal)} />
              <VectorLine label="x = E + PE" value={formatVector(xSinusoidal)} tone="font-semibold text-amber-200" />
            </div>
          )}
        </Panel>
      </div>

      <Insight title="Learned versus fixed">
        Change a value in P and only the learned result moves: those numbers are parameters that training would update. The sinusoidal
        vector comes from a formula, so it never changes and exists for every position, including those past the table’s end. Both are
        added to the token embedding in the same way.
      </Insight>
    </div>
  );
}
