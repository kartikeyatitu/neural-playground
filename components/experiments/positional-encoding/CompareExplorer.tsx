import { useMemo, type Dispatch } from "react";
import { Badge, Panel } from "@/components/experiments/tokenization/Panel";
import { BUTTON, Insight, pillClass } from "@/components/experiments/tokenization/lab-ui";
import { EXAMPLE_EMBEDDINGS, EXAMPLE_POSITIONS, EXAMPLE_VOCABULARY } from "@/content/embeddings/example-data";
import { formatNumber, formatVector } from "@/lib/embeddings/vector-math";
import { compareMethods, isShiftInvariant, type MethodId } from "@/lib/positional/compare";
import { COMPARE_LIMITS, type CompareAction, type CompareState } from "./lab-state";
import { Slider } from "./ui";

const TOKENS = EXAMPLE_VOCABULARY.map((text, id) => ({ text, id })).filter((token) => token.id !== 0);

const METHODS: Readonly<Record<MethodId, { title: string; formula: string; first: string; second: string; where: string }>> = {
  learned: { title: "Learned absolute", formula: "(a + P[i]) · (b + P[j])", first: "a + P[i]", second: "b + P[j]", where: "Added to the input, once" },
  sinusoidal: { title: "Sinusoidal", formula: "(a + PE(i)) · (b + PE(j))", first: "a + PE(i)", second: "b + PE(j)", where: "Added to the input, once" },
  rope: { title: "RoPE", formula: "R(i)a · R(j)b", first: "R(i)a", second: "R(j)b", where: "Queries and keys, every layer" },
};

const FACTS: readonly (readonly [string, string, string, string])[] = [
  ["Learned?", "Yes: one row of parameters per position", "No: fixed formula", "No: fixed angles"],
  ["Longest sequence", "The table's number of rows", "Any position can be computed", "Any position can be computed; long offsets need care"],
  ["Same offset, shifted", "Score generally changes: each row is separate", "Score generally changes: position is mixed into content", "Score unchanged: depends only on the offset"],
];

/**
 * Method Comparison explorer: the same two token vectors, scored under each method, then scored
 * again with both positions shifted. All results come from lib/positional/compare.ts.
 */
export function CompareExplorer({ state, dispatch }: { state: CompareState; dispatch: Dispatch<CompareAction> }) {
  const comparison = useMemo(
    () => compareMethods(EXAMPLE_EMBEDDINGS[state.first] ?? [], EXAMPLE_EMBEDDINGS[state.second] ?? [], state.i, state.j, state.shift, EXAMPLE_POSITIONS),
    [state.first, state.second, state.i, state.j, state.shift],
  );

  return (
    <div className="flex flex-col gap-6">
      <Panel title="Two tokens at two positions" headingId="compare-inputs-heading" aside={<Badge>Educational values</Badge>} description="a and b are rows of the Embeddings example table, standing in for a query and a key (no learned projections).">
        <div className="grid gap-4 lg:grid-cols-2">
          {(["first", "second"] as const).map((slot) => (
            <div key={slot} className="flex flex-col gap-1.5">
              <p className="text-xs font-medium text-muted">{slot === "first" ? "Token a" : "Token b"}</p>
              <div role="group" aria-label={slot === "first" ? "Token a" : "Token b"} className="flex flex-wrap gap-2">
                {TOKENS.map((token) => (
                  <button key={token.id} type="button" aria-pressed={state[slot] === token.id} onClick={() => dispatch({ type: "setToken", slot, id: token.id })} className={pillClass(state[slot] === token.id)}>
                    {token.text}
                  </button>
                ))}
              </div>
            </div>
          ))}
        </div>
        <div className="grid gap-4 sm:grid-cols-3">
          <Slider label="Position i of a" value={state.i} min={0} max={COMPARE_LIMITS.position} onChange={(value) => dispatch({ type: "setPosition", slot: "i", value })} />
          <Slider label="Position j of b" value={state.j} min={0} max={COMPARE_LIMITS.position} onChange={(value) => dispatch({ type: "setPosition", slot: "j", value })} />
          <Slider label="Shift both by s" value={state.shift} min={0} max={COMPARE_LIMITS.shift} onChange={(value) => dispatch({ type: "setShift", value })} />
        </div>
        <p className="text-xs text-muted">
          Offset j − i = {formatNumber(comparison.offset, 0)}. The learned table is the 5-row example (positions 0 to 4); sinusoids and RoPE use d = 4 and base 10000.
        </p>
        <div>
          <button type="button" onClick={() => dispatch({ type: "reset" })} className={BUTTON.secondary}>
            Reset
          </button>
        </div>
      </Panel>

      <div className="grid gap-6 lg:grid-cols-3 lg:items-start">
        {comparison.results.map((result) => {
          const info = METHODS[result.method];
          const invariant = isShiftInvariant(result);
          return (
            <Panel
              key={result.method}
              title={info.title}
              headingId={`compare-${result.method}-heading`}
              aside={<Badge>{result.score === null ? "no score" : invariant === null ? "shifted: no score" : invariant ? "shift-invariant here" : "changes with shift"}</Badge>}
              description={info.where}
            >
              <p className="rounded-lg bg-canvas px-3 py-2 font-mono text-[13px] text-fg">{info.formula}</p>
              {result.first && result.second && result.score !== null ? (
                <dl className="flex flex-col gap-1 font-mono text-xs">
                  <div className="flex flex-wrap justify-between gap-2"><dt className="text-muted">{info.first}</dt><dd className="text-blue-300">{formatVector(result.first)}</dd></div>
                  <div className="flex flex-wrap justify-between gap-2"><dt className="text-muted">{info.second}</dt><dd className="text-amber-200">{formatVector(result.second)}</dd></div>
                  <div className="flex flex-wrap justify-between gap-2 border-t border-line pt-1"><dt className="text-muted">score at ({state.i}, {state.j})</dt><dd className="text-sm font-semibold text-fg">{formatNumber(result.score, 4)}</dd></div>
                  <div className="flex flex-wrap justify-between gap-2">
                    <dt className="text-muted">score at ({state.i + state.shift}, {state.j + state.shift})</dt>
                    <dd className="text-sm font-semibold text-fg">{result.shiftedScore === null ? "—" : formatNumber(result.shiftedScore, 4)}</dd>
                  </div>
                </dl>
              ) : null}
              {result.problem && (
                <p role="status" className="text-sm text-amber-200">
                  {result.problem}
                </p>
              )}
            </Panel>
          );
        })}
      </div>

      <Panel title="At a glance" headingId="compare-facts-heading" description="How the three methods differ in general, not just for these vectors.">
        <div role="region" aria-label="Method comparison" tabIndex={0} className="overflow-x-auto rounded-xl border border-line focus-visible:outline-2 focus-visible:outline-accent">
          <table className="w-full min-w-max border-collapse text-left text-sm">
            <thead className="bg-canvas">
              <tr>
                <th scope="col" className="px-3 py-2 font-medium text-fg" />
                {(["learned", "sinusoidal", "rope"] as const).map((method) => (
                  <th key={method} scope="col" className="px-3 py-2 font-medium text-fg">{METHODS[method].title}</th>
                ))}
              </tr>
            </thead>
            <tbody>
              <tr className="border-t border-line">
                <th scope="row" className="px-3 py-2 font-medium text-fg">Where</th>
                {(["learned", "sinusoidal", "rope"] as const).map((method) => (
                  <td key={method} className="px-3 py-2 text-muted">{METHODS[method].where}</td>
                ))}
              </tr>
              {FACTS.map(([label, ...cells]) => (
                <tr key={label} className="border-t border-line">
                  <th scope="row" className="px-3 py-2 font-medium text-fg">{label}</th>
                  {cells.map((cell, index) => (
                    <td key={index} className="px-3 py-2 text-muted">{cell}</td>
                  ))}
                </tr>
              ))}
            </tbody>
          </table>
        </div>
        <Insight title="What the shift test shows">
          Moving both tokens by the same amount keeps their offset. Only RoPE’s score depends on nothing but the offset, so only it stays the same. Additive
          methods mix position into the vector itself, so the score also depends on where the pair sits. That does not make them worse: models learn to
          use whatever signal they are given.
        </Insight>
      </Panel>
    </div>
  );
}
