import { useMemo, type Dispatch } from "react";
import { Badge, Panel } from "@/components/experiments/tokenization/Panel";
import { BUTTON, EmptyState, Insight, pillClass } from "@/components/experiments/tokenization/lab-ui";
import { EXAMPLE_POSITIONS } from "@/content/embeddings/example-data";
import { ORDER_PRESETS } from "@/content/experiments/positional-encoding/presets";
import { ORDER_VOCABULARY, ORDER_VOCABULARY_EMBEDDINGS } from "@/content/positional-encoding/example-data";
import { formatNumber, formatVector } from "@/lib/embeddings/vector-math";
import { PositionalError } from "@/lib/positional/errors";
import { compareOrders, type OrderComparison } from "@/lib/positional/order";
import { createPositionalEncodingMatrix } from "@/lib/positional/sinusoidal";
import { MAX_ORDER_TOKENS, reorderIndices, type OrderAction, type OrderState, type ReorderKind } from "./lab-state";
import { OptionGroup } from "./ui";

const REORDERS: readonly { value: ReorderKind; label: string }[] = [
  { value: "reverse", label: "Reverse" },
  { value: "swap-ends", label: "Swap first and last" },
  { value: "rotate", label: "Move first to end" },
];

/** Differences below this are floating-point rounding, not a real difference. */
const SAME = 1e-12;

function Sequence({ label, tokens }: { label: string; tokens: readonly string[] }) {
  return (
    <ol aria-label={label} className="flex flex-wrap gap-2">
      {tokens.map((token, position) => (
        <li key={position} className="flex flex-col items-center rounded-lg border border-line bg-canvas px-3 py-1.5 font-mono">
          <span className="text-sm text-fg">{token}</span>
          <span className="text-xs text-blue-300">pos {position}</span>
        </li>
      ))}
    </ol>
  );
}

function OutputTable({ comparison, tokens, kind }: { comparison: OrderComparison; tokens: readonly string[]; kind: "plain" | "positioned" }) {
  return (
    <ul aria-label={kind === "plain" ? "Outputs without positions" : "Outputs with positions"} className="flex flex-col gap-2">
      {comparison.rows.map((row) => {
        const a = kind === "plain" ? row.plainA : row.positionedA;
        const b = kind === "plain" ? row.plainB : row.positionedB;
        const same = (kind === "plain" ? row.plainDifference : row.positionedDifference) < SAME;
        return (
          <li key={row.positionA} className="flex flex-col gap-1 rounded-xl border border-line bg-canvas px-3 py-2">
            <div className="flex flex-wrap items-baseline justify-between gap-2">
              <span className="font-mono text-sm font-medium text-fg">
                {tokens[row.positionA]} <span className="text-xs font-normal text-muted">(A: pos {row.positionA}, B: pos {row.positionB})</span>
              </span>
              <span className={`text-xs font-medium ${same ? "text-emerald-300" : "text-amber-200"}`}>{same ? "same output in A and B" : "output changed"}</span>
            </div>
            <p className="font-mono text-xs break-words text-muted">
              <span className="text-blue-300">in A</span> {formatVector(a, 3)}
            </p>
            <p className="font-mono text-xs break-words text-muted">
              <span className="text-amber-200">in B</span> {formatVector(b, 3)}
            </p>
          </li>
        );
      })}
    </ul>
  );
}

/**
 * Sequence Order explorer: the same tokens in two orders, run through a minimal attention step
 * with and without position vectors. All numbers come from lib/positional/order.ts.
 */
export function OrderExplorer({ state, dispatch }: { state: OrderState; dispatch: Dispatch<OrderAction> }) {
  const order = useMemo(() => reorderIndices(state.reorder, state.tokens.length), [state.reorder, state.tokens.length]);
  const tokensB = order.map((i) => state.tokens[i] ?? "");
  const positions = useMemo(
    () => (state.positions === "learned" ? EXAMPLE_POSITIONS : createPositionalEncodingMatrix(state.tokens.length, 4)),
    [state.positions, state.tokens.length],
  );

  const result = useMemo((): { ok: true; comparison: OrderComparison } | { ok: false; message: string } => {
    try {
      const rows = state.tokens.map((token) => ORDER_VOCABULARY_EMBEDDINGS[token]);
      return { ok: true, comparison: compareOrders(rows, order, positions) };
    } catch (error) {
      if (error instanceof PositionalError) return { ok: false, message: error.message };
      throw error;
    }
  }, [state.tokens, order, positions]);

  return (
    <div className="flex flex-col gap-6">
      <div className="grid gap-6 xl:grid-cols-[minmax(0,1fr)_minmax(0,1fr)] xl:items-start">
        <Panel title="1. Sequence A" headingId="order-a-heading" aside={<Badge>Educational vectors</Badge>} description="Build a short sequence. Move tokens with the arrows to change their order.">
          <div role="group" aria-label="Example sequences" className="flex flex-wrap gap-2">
            {ORDER_PRESETS.map((preset) => {
              const active = preset.tokens.join(" ") === state.tokens.join(" ");
              return (
                <button key={preset.id} type="button" aria-pressed={active} onClick={() => dispatch({ type: "loadPreset", id: preset.id })} className={pillClass(active)}>
                  {preset.label}
                </button>
              );
            })}
          </div>

          <ol aria-label="Sequence A" className="flex flex-wrap gap-2">
            {state.tokens.map((token, position) => (
              <li key={`${position}-${token}`} className="flex flex-col items-center gap-1 rounded-lg border border-line bg-canvas px-2 py-1.5">
                <span className="font-mono text-sm text-fg">{token}</span>
                <span className="font-mono text-xs text-blue-300">pos {position}</span>
                <span className="flex gap-0.5">
                  <button type="button" aria-label={`Move ${token} at position ${position} left`} disabled={position === 0} onClick={() => dispatch({ type: "move", index: position, by: -1 })} className={BUTTON.ghost}>
                    ←
                  </button>
                  <button type="button" aria-label={`Move ${token} at position ${position} right`} disabled={position === state.tokens.length - 1} onClick={() => dispatch({ type: "move", index: position, by: 1 })} className={BUTTON.ghost}>
                    →
                  </button>
                  <button type="button" aria-label={`Remove ${token} at position ${position}`} disabled={state.tokens.length === 1} onClick={() => dispatch({ type: "removeAt", index: position })} className={BUTTON.ghost}>
                    ✕
                  </button>
                </span>
              </li>
            ))}
          </ol>

          <div className="flex flex-col gap-1.5">
            <p className="text-xs font-medium text-muted">
              Add a token ({state.tokens.length} of {MAX_ORDER_TOKENS})
            </p>
            <div role="group" aria-label="Add a token" className="flex flex-wrap gap-2">
              {ORDER_VOCABULARY.map((token) => (
                <button key={token} type="button" disabled={state.tokens.length >= MAX_ORDER_TOKENS} onClick={() => dispatch({ type: "append", token })} className={BUTTON.secondary}>
                  + {token}
                </button>
              ))}
            </div>
          </div>

          <div role="region" aria-label="Token embeddings" tabIndex={0} className="overflow-x-auto rounded-xl border border-line focus-visible:outline-2 focus-visible:outline-accent">
            <table className="w-full min-w-max border-collapse text-left text-sm">
              <thead className="bg-canvas">
                <tr>
                  <th scope="col" className="px-3 py-2 font-medium text-fg">Position</th>
                  <th scope="col" className="px-3 py-2 font-medium text-fg">Token</th>
                  <th scope="col" className="px-3 py-2 font-medium text-fg">Token embedding (identity)</th>
                  <th scope="col" className="px-3 py-2 font-medium text-fg">Position vector</th>
                </tr>
              </thead>
              <tbody>
                {state.tokens.map((token, position) => (
                  <tr key={position} className="border-t border-line">
                    <td className="px-3 py-2 font-mono text-blue-300">{position}</td>
                    <th scope="row" className="px-3 py-2 font-mono font-medium text-fg">{token}</th>
                    <td className="px-3 py-2 font-mono text-muted">{formatVector(ORDER_VOCABULARY_EMBEDDINGS[token])}</td>
                    <td className="px-3 py-2 font-mono text-muted">{positions[position] ? formatVector(positions[position] ?? []) : "none: past the table's end"}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
          <p className="text-xs text-muted">A repeated token has the same embedding at every position; only the position vector differs.</p>
        </Panel>

        <Panel title="2. Sequence B: the same tokens, reordered" headingId="order-b-heading" description="B contains exactly the same tokens as A, in a different order.">
          <OptionGroup label="Make B by" options={REORDERS} value={state.reorder} onChange={(reorder) => dispatch({ type: "setReorder", reorder })} />
          <Sequence label="Sequence B" tokens={tokensB} />
          <OptionGroup
            label="Position vectors"
            options={[
              { value: "sinusoidal", label: "Sinusoidal (d = 4)" },
              { value: "learned", label: "Learned table (5 rows, example values)" },
            ]}
            value={state.positions}
            onChange={(positions) => dispatch({ type: "setPositions", positions })}
          />
          <p className="rounded-lg bg-canvas px-3 py-2 font-mono text-[13px] leading-6 text-fg">output = softmax(X·Xᵀ / √d) · X</p>
          <p className="text-xs leading-5 text-muted">
            A simplified attention step: every vector acts as its own query, key and value, with no learned weight matrices. Real
            attention adds learned projections (Module 04), which act on each row separately and do not change what this shows.
          </p>
        </Panel>
      </div>

      {result.ok ? (
        <div className="grid gap-6 xl:grid-cols-2 xl:items-start">
          <Panel
            title="3. Without position information"
            headingId="order-plain-heading"
            aside={<Badge>{result.comparison.plainDifference < SAME ? "each token: same output" : "outputs changed"}</Badge>}
            description="Each token's attention output, computed in A and in B."
          >
            <OutputTable comparison={result.comparison} tokens={state.tokens} kind="plain" />
            <p className="font-mono text-sm text-fg">largest difference: {formatNumber(result.comparison.plainDifference, 6)}</p>
            <Insight title="Reordering only reorders the outputs">
              Tokens still get different outputs from one another, but each token’s output is the same in A and in B: moving the inputs
              just moves the outputs with them (permutation equivariance). So nothing in the outputs records where a token sat. A repeated
              token, like the two “the”s in “the dog bites the man”, even gets the same output twice within one sequence.
            </Insight>
          </Panel>
          <Panel
            title="4. With position vectors added"
            headingId="order-positioned-heading"
            aside={<Badge>{result.comparison.positionedDifference < SAME ? "each token: same output" : "outputs changed"}</Badge>}
            description="The same computation after adding each position's vector to its token's embedding."
          >
            <OutputTable comparison={result.comparison} tokens={state.tokens} kind="positioned" />
            <p className="font-mono text-sm text-fg">largest difference: {formatNumber(result.comparison.positionedDifference, 6)}</p>
            <Insight title="Now order matters">
              A token at a different position has a different input vector, so attention produces a different output for it, and the
              outputs are no longer just a reordering. If B is the same
              as A (for example, reversing a palindrome), nothing changes, because no token moved.
            </Insight>
          </Panel>
        </div>
      ) : (
        <EmptyState title="No position vector for every token">
          {result.message} The learned example table has 5 rows; remove a token or switch to sinusoidal vectors, which exist for any position.
        </EmptyState>
      )}
    </div>
  );
}
