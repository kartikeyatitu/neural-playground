import { useMemo, type Dispatch } from "react";
import { Badge, Panel } from "@/components/experiments/tokenization/Panel";
import { EmptyState, Insight } from "@/components/experiments/tokenization/lab-ui";
import { DEFAULT_FRAME, angleArc } from "@/lib/embeddings/plot-geometry";
import { analyseVectors, formatCompact, projectOnto, scalarProjection } from "@/lib/embeddings/similarity";
import { formatNumber, type Matrix } from "@/lib/embeddings/vector-math";
import { BeyondTwoD } from "./similarity/BeyondTwoD";
import { CosineSteps, DotProductSteps, MagnitudeSteps, SimilarityInsights } from "./similarity/CalculationSteps";
import { VectorInputs } from "./similarity/VectorInputs";
import type { SimilarityAction, SimilarityState } from "./similarity-state";
import { VectorCanvas } from "@/components/experiments/shared/VectorCanvas";

interface SimilarityExplorerProps {
  state: SimilarityState;
  dispatch: Dispatch<SimilarityAction>;
  /** The shared example table, for the 4D comparison. */
  table: Matrix;
}

const point = (v: readonly [number, number]) => ({ x: v[0], y: v[1] });
const coords = (v: readonly [number, number]) => `(${formatCompact(v[0])}, ${formatCompact(v[1])})`;

/**
 * Similarity explorer: two editable 2D vectors, their plot, and every step from dot product
 * and magnitudes to cosine similarity and angle. All values come from lib/embeddings.
 */
export function SimilarityExplorer({ state, dispatch, table }: SimilarityExplorerProps) {
  const analysis = useMemo(() => analyseVectors(state.a, state.b), [state.a, state.b]);
  const defined = analysis.ok && analysis.cosine.defined ? analysis.cosine : null;
  const arc = defined ? angleArc(DEFAULT_FRAME, point(state.a), point(state.b), 40) : null;
  const foot = state.showProjection ? projectOnto(state.a, state.b) : null;
  const shadow = state.showProjection ? scalarProjection(state.a, state.b) : null;

  const description = [
    `Vector A from the origin to ${coords(state.a)}, vector B to ${coords(state.b)}.`,
    defined ? `The angle between them is about ${formatNumber(defined.degrees, 1)} degrees.` : "No angle: a vector has length 0.",
    foot ? `A dashed line drops from A's tip to ${coords([foot[0] ?? 0, foot[1] ?? 0])} on B's line: the projection of A onto B.` : "",
  ]
    .filter(Boolean)
    .join(" ");

  return (
    <div className="flex flex-col gap-6">
      <div className="grid gap-6 xl:grid-cols-[minmax(0,1fr)_minmax(0,1fr)] xl:items-start">
        <div className="flex min-w-0 flex-col gap-6">
          <Panel
            title="Vectors"
            headingId="similarity-vectors-heading"
            description="Edit the coordinates, pick an example pair, or scale B to see what changes and what does not."
          >
            <VectorInputs state={state} dispatch={dispatch} />
          </Panel>

          <Panel
            title="Geometry"
            headingId="similarity-geometry-heading"
            aside={<Badge>2D only</Badge>}
            description="Both vectors start at the origin. θ is the angle between them."
          >
            <VectorCanvas
              id="similarity-plot"
              frame={DEFAULT_FRAME}
              vectors={[
                { name: "A", ...point(state.a), tone: "a" },
                { name: "B", ...point(state.b), tone: "b" },
              ]}
              arc={arc}
              projection={foot ? { from: point(state.a), foot: { x: foot[0] ?? 0, y: foot[1] ?? 0 } } : null}
              description={description}
            />
            <dl className="grid grid-cols-2 gap-x-4 gap-y-1 font-mono text-sm sm:grid-cols-4">
              <div>
                <dt className="text-xs text-muted">A</dt>
                <dd className="text-blue-300">{coords(state.a)}</dd>
              </div>
              <div>
                <dt className="text-xs text-muted">B</dt>
                <dd className="text-amber-200">{coords(state.b)}</dd>
              </div>
              <div>
                <dt className="text-xs text-muted">cos θ</dt>
                <dd className="text-fg">{defined ? formatNumber(defined.value, 3) : "undefined"}</dd>
              </div>
              <div>
                <dt className="text-xs text-muted">θ</dt>
                <dd className="text-fg">{defined ? `${formatNumber(defined.degrees, 1)}°` : "—"}</dd>
              </div>
            </dl>
            {state.showProjection && (
              <p className="rounded-lg bg-canvas px-3 py-2 font-mono text-[13px] leading-6 break-words text-fg">
                {shadow === null || !foot ? (
                  <span className="font-sans text-amber-200">No projection: B has length 0, so it has no direction to project onto.</span>
                ) : (
                  <>
                    (A · B) / ‖B‖ = {analysis.ok ? formatCompact(analysis.dot.sum) : "?"} / {analysis.ok ? formatCompact(analysis.magnitudeB.value) : "?"} ≈{" "}
                    <span className="font-semibold text-blue-300">{formatCompact(shadow)}</span>
                    <br />
                    projection point = {coords([foot[0] ?? 0, foot[1] ?? 0])}
                  </>
                )}
              </p>
            )}
            {foot && (
              <p className="text-xs leading-5 text-muted">
                The shaded segment is A’s shadow on B’s line. Its signed length is (A · B) / ‖B‖, so A · B = ‖B‖ × (that
                length): the dot product measures how far A reaches along B, scaled by B’s own length.
              </p>
            )}
            <Insight title="A 2D picture, not an embedding space">
              These are two-coordinate vectors so they can be drawn. Real embeddings have hundreds or thousands of
              coordinates; the formulas are the same, but no flat drawing can show them faithfully (see Beyond 2D below).
            </Insight>
          </Panel>
        </div>

        <Panel title="The calculation" headingId="similarity-steps-heading" description="Every step, from the current vectors.">
          {analysis.ok ? (
            <>
              <DotProductSteps analysis={analysis} />
              <MagnitudeSteps analysis={analysis} />
              <CosineSteps analysis={analysis} />
              <SimilarityInsights />
            </>
          ) : (
            <EmptyState title="These vectors cannot be compared">
              {analysis.reason === "dimension-mismatch"
                ? "A and B need the same number of coordinates."
                : analysis.reason === "empty"
                  ? "Both vectors need at least one coordinate."
                  : "Every coordinate must be a finite number."}
            </EmptyState>
          )}
        </Panel>
      </div>

      <Panel
        title="Beyond 2D"
        headingId="similarity-beyond-heading"
        aside={<Badge>Educational values</Badge>}
        description="Compare two tokens from the 4-dimensional example table, then see what flattening to two dimensions does."
      >
        <BeyondTwoD table={table} compare={state.compare} dispatch={dispatch} />
      </Panel>
    </div>
  );
}
