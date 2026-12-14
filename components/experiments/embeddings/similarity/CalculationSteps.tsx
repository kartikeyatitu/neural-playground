import type { ReactNode } from "react";
import { Insight } from "@/components/experiments/tokenization/lab-ui";
import { formatCompact, formatTerm, type Magnitude, type Relation, type VectorAnalysis } from "@/lib/embeddings/similarity";
import { formatNumber } from "@/lib/embeddings/vector-math";
import { CosineScale } from "./CosineScale";

type ValidAnalysis = Extract<VectorAnalysis, { ok: true }>;

/** Names of the two vectors being compared; the 2D explorer always uses A and B. */
type Names = readonly [string, string];
const AB: Names = ["A", "B"];

/** A worked line of maths in the lab's monospace style. */
function MathLines({ children, label }: { children: ReactNode; label: string }) {
  return (
    <p aria-label={label} className="rounded-lg bg-canvas px-3 py-2 font-mono text-[13px] leading-7 break-words whitespace-pre-wrap text-fg sm:text-sm">
      {children}
    </p>
  );
}

function StepHeading({ number, children }: { number: number; children: ReactNode }) {
  return (
    <h4 className="flex items-baseline gap-2 text-sm font-semibold text-fg">
      <span className="font-mono text-xs text-blue-300">{number}</span>
      {children}
    </h4>
  );
}

const SUBSCRIPTS = ["₁", "₂", "₃", "₄", "₅", "₆", "₇", "₈", "₉"];

/** A · B = a₁b₁ + a₂b₂ + … with every product written out. */
export function DotProductSteps({ analysis, names = AB }: { analysis: ValidAnalysis; names?: Names }) {
  const { terms, sum } = analysis.dot;
  const [first, second] = [names[0].toLowerCase(), names[1].toLowerCase()];
  const generic = terms.map((_, i) => `${first}${SUBSCRIPTS[i] ?? i + 1}${second}${SUBSCRIPTS[i] ?? i + 1}`).join(" + ");
  return (
    <section aria-labelledby="dot-step-heading" className="flex flex-col gap-2">
      <StepHeading number={1}>
        <span id="dot-step-heading">Dot product: multiply matching coordinates, then add</span>
      </StepHeading>
      <MathLines label="Dot product calculation">
        {names[0]} · {names[1]} = {generic}
        <br />
        {"      "}= {terms.map((t) => `${formatTerm(t.a)} × ${formatTerm(t.b)}`).join(" + ")}
        <br />
        {"      "}= {terms.map((t) => formatTerm(t.product)).join(" + ")}
        <br />
        {"      "}= <span className="font-semibold text-blue-300">{formatCompact(sum)}</span>
      </MathLines>
    </section>
  );
}

function MagnitudeLine({ name, magnitude }: { name: string; magnitude: Magnitude }) {
  const squares = magnitude.squares;
  return (
    <>
      ‖{name}‖ = √({squares.map((_, i) => `${name.toLowerCase()}${SUBSCRIPTS[i] ?? i + 1}²`).join(" + ")})
      <br />
      {"     "}= √({squares.map((s) => formatCompact(s)).join(" + ")}) = √{formatCompact(magnitude.sumOfSquares)} ≈{" "}
      <span className="font-semibold text-blue-300">{formatCompact(magnitude.value)}</span>
    </>
  );
}

/** ‖v‖ = √(sum of squares), for both vectors. */
export function MagnitudeSteps({ analysis, names = AB }: { analysis: ValidAnalysis; names?: Names }) {
  return (
    <section aria-labelledby="magnitude-step-heading" className="flex flex-col gap-2">
      <StepHeading number={2}>
        <span id="magnitude-step-heading">Magnitudes: square, add, take the square root</span>
      </StepHeading>
      <MathLines label={`Magnitude of ${names[0]}`}>
        <MagnitudeLine name={names[0]} magnitude={analysis.magnitudeA} />
      </MathLines>
      <MathLines label={`Magnitude of ${names[1]}`}>
        <MagnitudeLine name={names[1]} magnitude={analysis.magnitudeB} />
      </MathLines>
      <p className="text-xs leading-5 text-muted">
        In 2D this is Pythagoras: the vector is the hypotenuse of a right triangle whose sides are its coordinates. The
        same formula works in any number of dimensions.
      </p>
    </section>
  );
}

const RELATION_TEXT: Record<Relation, string> = {
  "same-direction": "Same direction: θ = 0° and cos θ = 1, whatever the two lengths are.",
  acute: "An acute angle (under 90°): the vectors point broadly the same way, so cos θ is positive.",
  perpendicular: "Perpendicular: θ = 90°, so cos θ = 0 and the dot product is 0. Neither vector has any component along the other.",
  obtuse: "An obtuse angle (over 90°): the vectors point broadly apart, so cos θ is negative.",
  opposite: "Opposite directions: θ = 180° and cos θ = −1.",
};

/** cos θ = (A · B) / (‖A‖ ‖B‖) and θ = arccos(cos θ), or why it is undefined. */
export function CosineSteps({ analysis, names = AB }: { analysis: ValidAnalysis; names?: Names }) {
  const { cosine, magnitudeA, magnitudeB, dot } = analysis;
  const product = magnitudeA.value * magnitudeB.value;

  return (
    <section aria-labelledby="cosine-step-heading" className="flex flex-col gap-2">
      <StepHeading number={3}>
        <span id="cosine-step-heading">Cosine similarity and angle</span>
      </StepHeading>
      {cosine.defined ? (
        <>
          <MathLines label="Cosine similarity calculation">
            cos θ = ({names[0]} · {names[1]}) / (‖{names[0]}‖ × ‖{names[1]}‖)
            <br />
            {"      "}= {formatTerm(dot.sum)} / ({formatCompact(magnitudeA.value)} × {formatCompact(magnitudeB.value)})
            <br />
            {"      "}= {formatTerm(dot.sum)} / {formatCompact(product)} ={" "}
            <span className="font-semibold text-blue-300">{formatNumber(cosine.value, 3)}</span>
          </MathLines>
          <MathLines label="Angle calculation">
            θ = arccos({formatNumber(cosine.value, 3)}) ≈{" "}
            <span className="font-semibold text-blue-300">{formatNumber(cosine.degrees, 1)}°</span>
          </MathLines>
          <p className="text-sm leading-6 text-muted">{RELATION_TEXT[cosine.relation]}</p>
          <p className="text-xs leading-5 text-muted">
            Rounding can push a computed cosine a hair outside −1…1, so it is clamped before arccos. Results within
            0.000000001 of 0°, 90° or 180° are shown exactly.
          </p>
        </>
      ) : (
        <div role="status" className="flex flex-col gap-2 rounded-lg border border-dashed border-amber-300/70 px-3 py-2">
          <p className="text-sm font-medium text-amber-200">cos θ is undefined</p>
          <p className="text-sm leading-6 text-muted">
            {cosine.zeroVectors.length === 2
              ? `${names[0]} and ${names[1]} both have`
              : `${cosine.zeroVectors[0] === "a" ? names[0] : names[1]} has`}{" "}
            length
            0. A zero vector points nowhere, so there is no angle to measure, and the formula would divide by
            ‖{names[0]}‖ × ‖{names[1]}‖ = 0. The dot product is still defined: it is 0.
          </p>
        </div>
      )}
      <CosineScale value={cosine.defined ? cosine.value : null} />
    </section>
  );
}

/** What the three numbers mean together. */
export function SimilarityInsights() {
  return (
    <div className="grid gap-3">
      <Insight title="The dot product mixes direction and length">
        A · B = ‖A‖ ‖B‖ cos θ. Doubling either vector doubles the dot product even though the angle is unchanged, so on
        its own it cannot tell “more aligned” from “longer”.
      </Insight>
      <Insight title="Cosine similarity keeps only direction">
        Dividing by both lengths cancels them, which leaves cos θ: 1 for the same direction, 0 for perpendicular, −1 for
        opposite. Scaling a non-zero vector by any positive number leaves it unchanged; a negative number flips its sign.
      </Insight>
      <Insight title="Similar direction is not the same meaning">
        For embeddings, high cosine similarity means the vectors point the same way, which usually reflects tokens used in
        similar contexts. It is not proof of equal meaning: opposites such as “hot” and “cold” often score high too.
      </Insight>
    </div>
  );
}
