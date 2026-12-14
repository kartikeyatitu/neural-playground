import { useId, type Dispatch } from "react";
import { DataTable } from "@/components/learn/lesson/DataTable";
import { Insight } from "@/components/experiments/tokenization/lab-ui";
import { EXAMPLE_VOCABULARY } from "@/content/embeddings/example-data";
import { analyseVectors } from "@/lib/embeddings/similarity";
import { formatNumber, formatVector, type Matrix, type Vector } from "@/lib/embeddings/vector-math";
import { COMPARABLE_IDS, type SimilarityAction } from "../similarity-state";

interface BeyondTwoDProps {
  /** The shared example table, including any edits made in the Lookup explorer. */
  table: Matrix;
  compare: readonly [number, number];
  dispatch: Dispatch<SimilarityAction>;
}

const VIEWS = [
  { label: "All 4 dimensions (the real comparison)", from: 0, to: 4 },
  { label: "Only dimensions 0 and 1", from: 0, to: 2 },
  { label: "Only dimensions 2 and 3", from: 2, to: 4 },
] as const;

function describe(a: Vector, b: Vector): [string, string] {
  const result = analyseVectors(a, b);
  if (!result.ok) return ["—", "—"];
  if (!result.cosine.defined) return ["undefined", "zero vector"];
  return [formatNumber(result.cosine.value, 3), `${formatNumber(result.cosine.degrees, 1)}°`];
}

/** The same formulas on the 4D example table, and what keeping only two dimensions does to them. */
export function BeyondTwoD({ table, compare, dispatch }: BeyondTwoDProps) {
  const ids = [useId(), useId()];
  const [first, second] = compare;
  const a = table[first] ?? [];
  const b = table[second] ?? [];
  // Three tiny calculations; cheaper to redo than to memoise.
  const rows = VIEWS.map((view) => [view.label, ...describe(a.slice(view.from, view.to), b.slice(view.from, view.to))]);

  return (
    <div className="flex flex-col gap-4">
      <div className="flex flex-wrap gap-4">
        {compare.map((id, slot) => (
          <label key={slot} htmlFor={ids[slot]} className="flex flex-col gap-1 text-sm font-medium text-fg">
            Token {slot === 0 ? "A" : "B"}
            <select
              id={ids[slot]}
              value={id}
              onChange={(event) => dispatch({ type: "setCompare", slot: slot as 0 | 1, id: Number(event.target.value) })}
              className="rounded-lg border border-line bg-canvas px-3 py-2 font-mono text-sm text-fg focus-visible:outline-2 focus-visible:outline-accent"
            >
              {COMPARABLE_IDS.map((option) => (
                <option key={option} value={option}>
                  {EXAMPLE_VOCABULARY[option]}
                </option>
              ))}
            </select>
          </label>
        ))}
      </div>

      <dl className="flex flex-col gap-1 font-mono text-sm">
        {[first, second].map((id, slot) => (
          <div key={slot} className="flex flex-wrap gap-x-3">
            <dt className="w-16 text-muted">{EXAMPLE_VOCABULARY[id]}</dt>
            <dd className="text-blue-300">{formatVector(table[id] ?? [])}</dd>
          </div>
        ))}
      </dl>

      <DataTable
        id="beyond-2d"
        caption={`Cosine similarity of “${EXAMPLE_VOCABULARY[first]}” and “${EXAMPLE_VOCABULARY[second]}”`}
        columns={["Which coordinates", "cos θ", "θ"]}
        rows={rows}
      />

      <Insight title="Why no 2D picture can show this faithfully">
        The calculation is identical in any number of dimensions, but a drawing has two. Keeping only two coordinates is
        the crudest way to flatten the vectors, and it can change the angle completely: for “cat” and “and” it even flips
        the sign. PCA and t-SNE flatten more cleverly, but every 2D view of real embeddings, which have hundreds of
        dimensions, keeps some relationships and distorts others.
      </Insight>
      <p className="text-xs leading-5 text-muted">
        Uses the example table from Embedding lookup, including any values you edited there. Educational values, not a
        trained model.
      </p>
    </div>
  );
}
