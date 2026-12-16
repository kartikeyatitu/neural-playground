import { useId, useMemo, type Dispatch } from "react";
import { Badge, Panel } from "@/components/experiments/tokenization/Panel";
import { BUTTON, EmptyState, Insight, StatList, pillClass } from "@/components/experiments/tokenization/lab-ui";
import { EXAMPLE_DIMENSIONS, EXAMPLE_VOCABULARY } from "@/content/embeddings/example-data";
import { LOOKUP_PRESETS } from "@/content/experiments/embeddings/presets";
import { MAX_LOOKUP_INPUT, MAX_LOOKUP_TOKENS, lookupSequence, oneHotLookup, positionsUsingRow, tokenizeToy } from "@/lib/embeddings/lookup";
import { formatVector } from "@/lib/embeddings/vector-math";
import {
  isTableEdited,
  selectedRowId,
  type LookupAction,
  type LookupState,
  type TableAction,
  type TableState,
} from "./lab-state";
import { MatrixGrid } from "@/components/experiments/shared/MatrixGrid";
import { NumberField } from "@/components/experiments/shared/NumberField";

interface LookupExplorerProps {
  table: TableState;
  tableDispatch: Dispatch<TableAction>;
  lookup: LookupState;
  lookupDispatch: Dispatch<LookupAction>;
}

const V = EXAMPLE_VOCABULARY.length;
const D = EXAMPLE_DIMENSIONS.length;

const listPositions = (positions: readonly number[]) =>
  positions.length === 0
    ? ""
    : positions.length === 1
      ? `position ${positions[0]}`
      : `positions ${positions.slice(0, -1).join(", ")} and ${positions[positions.length - 1]}`;

/**
 * Embedding Lookup Explorer: a sentence becomes token IDs, each ID selects one row of the
 * embedding matrix, and the rows, in order, become the sequence of vectors.
 */
export function LookupExplorer({ table, tableDispatch, lookup, lookupDispatch }: LookupExplorerProps) {
  const inputId = useId();
  const hintId = useId();

  // Pure calculations from lib/embeddings; the component only renders them.
  const { tokens, truncated } = useMemo(() => tokenizeToy(lookup.text, EXAMPLE_VOCABULARY), [lookup.text]);
  const steps = useMemo(() => lookupSequence(table.values, tokens), [table.values, tokens]);
  const ids = steps.map((step) => step.id);
  const rowId = selectedRowId(lookup.selection, ids);
  const sharedPositions = rowId === null ? [] : positionsUsingRow(steps, rowId);
  const selectedPosition = lookup.selection?.kind === "position" ? lookup.selection.position : null;
  const selectedUnknown = selectedPosition !== null && steps[selectedPosition]?.id === null ? steps[selectedPosition] : null;
  const rowNotes = table.values.map((_, row) => listPositions(positionsUsingRow(steps, row)) || null);
  const oneHot = rowId === null ? null : oneHotLookup(table.values, rowId);
  const edited = isTableEdited(table);

  return (
    <div className="flex flex-col gap-6">
      <div className="grid gap-6 xl:grid-cols-[minmax(0,1.15fr)_minmax(0,1fr)] xl:items-start">
        <div className="flex min-w-0 flex-col gap-6">
          {/* 1 ── Sentence → token IDs */}
          <Panel
            title="1. Sentence → token IDs"
            headingId="lookup-tokens-heading"
            aside={<Badge>Toy tokenizer</Badge>}
            description="Type a sentence or pick an example. Select a token to look it up."
          >
            <div className="flex flex-col gap-2">
              <label htmlFor={inputId} className="text-sm font-medium text-fg">
                Sentence
              </label>
              <input
                id={inputId}
                type="text"
                value={lookup.text}
                maxLength={MAX_LOOKUP_INPUT}
                spellCheck={false}
                autoComplete="off"
                aria-describedby={hintId}
                onChange={(event) => lookupDispatch({ type: "setText", text: event.target.value })}
                className="w-full rounded-xl border border-line bg-canvas px-3 py-2.5 font-mono text-sm text-fg focus-visible:outline-2 focus-visible:outline-accent"
              />
              <p id={hintId} className="text-xs text-muted">
                Updates as you type. This toy tokenizer lowercases and splits on spaces and punctuation; it knows{" "}
                {V - 1} words: {EXAMPLE_VOCABULARY.slice(1).join(", ")}.
              </p>
            </div>

            <div role="group" aria-label="Example sentences" className="flex flex-wrap gap-2">
              {LOOKUP_PRESETS.map((preset) => (
                <button
                  key={preset.id}
                  type="button"
                  aria-pressed={lookup.text === preset.text}
                  onClick={() => lookupDispatch({ type: "setText", text: preset.text })}
                  className={pillClass(lookup.text === preset.text)}
                  title={preset.focus}
                >
                  {preset.label}
                </button>
              ))}
            </div>

            {steps.length === 0 ? (
              <EmptyState title="No tokens yet">Type a sentence, for example “the cat and the dog”.</EmptyState>
            ) : (
              <ol aria-label="Tokens and their IDs" className="flex flex-wrap gap-2">
                {steps.map((step) => {
                  const selected = selectedPosition === step.position;
                  const sameRow = !selected && rowId !== null && step.id === rowId;
                  return (
                    <li key={step.position}>
                      <button
                        type="button"
                        aria-pressed={selected}
                        aria-label={`Position ${step.position}: ${step.text}, ${step.id === null ? "not in the vocabulary" : `ID ${step.id}`}${sameRow ? ", same row as the selection" : ""}`}
                        onClick={() => lookupDispatch({ type: "selectPosition", position: step.position })}
                        className={`flex flex-col items-center rounded-lg border px-3 py-1.5 font-mono focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-accent ${
                          step.id === null
                            ? "border-dashed border-amber-300/70 text-amber-200"
                            : selected
                              ? "border-accent bg-accent/25 text-fg"
                              : sameRow
                                ? "border-accent text-fg"
                                : "border-line bg-canvas text-fg hover:bg-surface"
                        }`}
                      >
                        <span className="text-sm">{step.text}</span>
                        <span className={`text-xs ${step.id === null ? "" : "text-blue-300"}`}>
                          {step.id === null ? "no ID" : `ID ${step.id}`}
                          {sameRow && " ●"}
                        </span>
                      </button>
                    </li>
                  );
                })}
              </ol>
            )}
            {truncated && (
              <p className="text-xs text-amber-200">Only the first {MAX_LOOKUP_TOKENS} tokens are looked up in this lab.</p>
            )}

            <Insight title="A token ID is an index, not a value">
              An ID only says which row to read. Its size means nothing: “dog” (ID 3) is not “one more” than
              “cat” (ID 2), and renumbering the vocabulary would change nothing once the rows were reordered to match.
            </Insight>
          </Panel>

        </div>

        {/* 3 ── The lookup itself */}
        <Panel
          title="3. The lookup"
          headingId="lookup-detail-heading"
          description="What happens for the selected token."
        >
          {selectedUnknown ? (
            <EmptyState title={`“${selectedUnknown.text}” has no row`}>
              This toy vocabulary has no entry for it, so there is nothing to look up. Real tokenizers avoid this by
              splitting unknown words into smaller pieces or bytes (Module 01); some older ones map them to an [UNK] token
              with its own row.
            </EmptyState>
          ) : rowId === null || !oneHot ? (
            <EmptyState title="Nothing selected">Select a token above or a row of the matrix.</EmptyState>
          ) : (
            <>
              <ol className="flex flex-col gap-3 text-sm leading-6 text-muted">
                <li>
                  <span className="font-medium text-fg">Token → ID.</span> “{EXAMPLE_VOCABULARY[rowId]}” is entry{" "}
                  <span className="font-mono text-blue-300">{rowId}</span> of the vocabulary.
                </li>
                <li>
                  <span className="font-medium text-fg">ID → row.</span> Read row {rowId} of E:
                  <span className="mt-1 block rounded-lg bg-canvas px-3 py-2 font-mono text-blue-300">
                    E[{rowId}] = {formatVector(table.values[rowId] ?? [])}
                  </span>
                </li>
                <li>
                  <span className="font-medium text-fg">Row → vector.</span> That row is the token’s vector. It is
                  copied, not computed:{" "}
                  {sharedPositions.length > 1
                    ? `${listPositions(sharedPositions)} all receive exactly these numbers.`
                    : "every position that holds this token receives exactly these numbers."}
                </li>
              </ol>

              <div className="flex flex-col gap-2">
                <p className="text-sm font-medium text-fg">The same lookup as a matrix product</p>
                <p className="rounded-lg bg-canvas px-3 py-2 font-mono text-[13px] leading-6 break-words text-blue-300 sm:text-sm">
                  onehot({rowId}) = {formatVector(oneHot.oneHot, 0)}
                  <br />
                  onehot({rowId}) · E = {formatVector(oneHot.product)}
                </p>
                <p className="text-xs leading-5 text-muted">
                  onehot({rowId}) is a 1 × {V} row with a 1 at index {rowId} and 0 everywhere else. Multiplying it by E
                  keeps only row {rowId}, so the product equals E[{rowId}]: the lookup is this product, without the
                  wasted multiplications by zero.
                </p>
              </div>

              <div className="flex flex-col gap-2">
                <p className="text-sm font-medium text-fg">Edit row {rowId}</p>
                <div className="flex flex-wrap gap-2">
                  {(table.values[rowId] ?? []).map((value, column) => (
                    <label key={column} className="flex flex-col gap-1 text-xs text-muted">
                      {EXAMPLE_DIMENSIONS[column]}
                      <NumberField
                        label={`E[${rowId}], ${EXAMPLE_DIMENSIONS[column]}`}
                        value={value}
                        onInput={(raw) => tableDispatch({ type: "editCell", row: rowId, column, raw })}
                      />
                    </label>
                  ))}
                </div>
                <p className="text-xs text-muted">
                  Change a value and every position that reads row {rowId} changes with it. Values are limited to ±9.99.
                </p>
                {edited && (
                  <button type="button" onClick={() => tableDispatch({ type: "resetTable" })} className={`${BUTTON.secondary} self-start`}>
                    Reset example values
                  </button>
                )}
              </div>
            </>
          )}
        </Panel>
      </div>

      {/* 2 ── The matrix */}
      <Panel
        title="2. Embedding matrix E"
        headingId="lookup-matrix-heading"
        aside={<Badge>Educational values</Badge>}
        description={`V = ${V} rows (one per vocabulary token) × d = ${D} columns (the vector length): ${V * D} learned numbers. Select a row to see which tokens read it.`}
      >
        <MatrixGrid
          id="lookup-matrix"
          caption={`E: ${V} × ${D}${edited ? " (edited)" : ""}`}
          rowLabels={EXAMPLE_VOCABULARY}
          columnLabels={EXAMPLE_DIMENSIONS}
          values={table.values}
          highlightedRow={rowId}
          rowNotes={rowNotes}
          onSelectRow={(row) => lookupDispatch({ type: "selectRow", id: row })}
        />
        <p className="text-xs leading-5 text-muted">
          Hand-picked example values, the same as in the Learn lesson. A real table is learned during training and has
          tens of thousands of rows and hundreds or thousands of columns.
        </p>
      </Panel>

      {/* 4 ── The output sequence */}
      <Panel
        title="4. Output: one vector per position"
        headingId="lookup-output-heading"
        description="The lookup runs for every token, in order. The result X has one row per position."
      >
        <StatList
          label="Output size"
          stats={[
            { label: "Tokens T", value: steps.length },
            { label: "Looked up", value: steps.filter((step) => step.vector).length, hint: "tokens with a row" },
            { label: "Vector length d", value: D },
            { label: "Output X", value: `${steps.filter((step) => step.vector).length} × ${D}` },
          ]}
        />
        {steps.length > 0 && (
          <ol aria-label="Output vectors in sequence order" className="flex flex-col gap-1.5">
            {steps.map((step) => {
              const shared = rowId !== null && step.id === rowId;
              return (
                <li
                  key={step.position}
                  className={`flex flex-wrap items-baseline gap-x-3 gap-y-0.5 rounded-lg px-2 py-1 font-mono text-sm ${shared ? "bg-accent/15" : ""}`}
                >
                  <span className="w-28 shrink-0 text-muted">
                    {step.position}: {step.text}
                  </span>
                  {step.vector ? (
                    <>
                      <span className="text-xs text-muted">row {step.id} →</span>
                      <span className={shared ? "text-fg" : "text-blue-300"}>{formatVector(step.vector)}</span>
                      {shared && sharedPositions.length > 1 && <span className="font-sans text-xs text-muted">same row</span>}
                    </>
                  ) : (
                    <span className="font-sans text-xs text-amber-200">no row in this vocabulary</span>
                  )}
                </li>
              );
            })}
          </ol>
        )}
        <div className="grid gap-3 md:grid-cols-2">
          <Insight title="Repeated tokens, identical vectors">
            Every occurrence of a token reads the same row, so “the” at two positions gets the same numbers. The vector
            says which token is there, not where it is; position is added separately (Module 03).
          </Insight>
          <Insight title="Lookup is not a prediction">
            No weights are multiplied and nothing is estimated: the same ID always returns the same stored row. The
            numbers in E are learned during training, and the computing starts in the layers after the lookup.
          </Insight>
        </div>
      </Panel>
    </div>
  );
}
