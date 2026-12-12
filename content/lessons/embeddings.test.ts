import { describe, expect, it } from "vitest";
import {
  ANALOGY_POINTS,
  EXAMPLE_EMBEDDINGS,
  EXAMPLE_POSITIONS,
  EXAMPLE_TOKENS,
  EXAMPLE_VOCABULARY,
  embeddingsLesson,
} from "./embeddings";
import type { LessonBlock } from "./types";

const blocks = embeddingsLesson.sections.flatMap((section) => section.blocks);

/** Every string a reader sees, joined, so tests can check that computed numbers are displayed. */
function visibleText(block: LessonBlock): string {
  switch (block.type) {
    case "paragraph":
      return block.text;
    case "callout":
      return `${block.title} ${block.text}`;
    case "list":
      return block.items.join(" ");
    case "table":
      return [block.caption, ...block.rows.flat()].join(" ");
    case "vectors":
    case "matrix":
    case "flow":
      return `${block.caption} ${block.note ?? ""}`;
    default:
      return "";
  }
}
const allText = blocks.map(visibleText).join(" ");

describe("Embeddings lesson structure", () => {
  it("covers the twelve curriculum topics in order", () => {
    expect(embeddingsLesson.sections.map((section) => section.id)).toEqual([
      "why-embeddings",
      "ids-versus-vectors",
      "what-a-vector-represents",
      "embedding-matrix",
      "embedding-lookup",
      "initialisation",
      "training",
      "vector-geometry",
      "similarity",
      "transformer-input",
      "static-versus-contextual",
      "limitations",
    ]);
  });

  it("gives every section a learning objective and addresses a misconception", () => {
    for (const section of embeddingsLesson.sections) {
      expect(section.objective?.trim(), section.id).toBeTruthy();
      const misconception = section.blocks.some(
        (block) => block.type === "callout" && block.tone === "caution" && block.title.startsWith("Misconception:"),
      );
      expect(misconception, `${section.id} has a misconception callout`).toBe(true);
    }
  });

  it("labels every example matrix as educational", () => {
    for (const block of blocks) {
      if (block.type === "matrix") expect(block.note).toMatch(/Educational example/);
    }
  });

  it("does not use Markdown emphasis, which lesson text does not render", () => {
    expect(allText).not.toMatch(/\*\*|__/);
  });
});

describe("Embeddings example data", () => {
  it("has one row per vocabulary token and a zero padding row", () => {
    expect(EXAMPLE_EMBEDDINGS).toHaveLength(EXAMPLE_VOCABULARY.length);
    for (const row of EXAMPLE_EMBEDDINGS) expect(row).toHaveLength(4);
    expect(EXAMPLE_EMBEDDINGS[0]).toEqual([0, 0, 0, 0]);
  });

  it("uses IDs that match the vocabulary, with one position vector per token", () => {
    for (const token of EXAMPLE_TOKENS) expect(EXAMPLE_VOCABULARY[token.id]).toBe(token.text);
    expect(EXAMPLE_POSITIONS).toHaveLength(EXAMPLE_TOKENS.length);
  });

  it("draws the analogy so king − man + woman lands exactly on queen", () => {
    const at = (label: string) => ANALOGY_POINTS.find((point) => point.label === label);
    const [man, woman, king, queen] = ["man", "woman", "king", "queen"].map(at);
    expect(king!.x - man!.x + woman!.x).toBeCloseTo(queen!.x, 12);
    expect(king!.y - man!.y + woman!.y).toBeCloseTo(queen!.y, 12);
  });
});

/**
 * The lesson computes its numbers with lib/embeddings/vector-math.ts. These tests check the
 * displayed values against independent hand calculations, written out in full.
 */
describe("Embeddings worked examples (hand-checked)", () => {
  it("shows one-hot vectors as √2 apart", () => {
    expect(Math.SQRT2.toFixed(2)).toBe("1.41");
    expect(allText).toContain("√2 ≈ 1.41");
  });

  it("shows the realistic parameter count and memory", () => {
    // 50,000 × 768 = 38,400,000 parameters; × 4 bytes = 153.6 MB.
    expect(allText).toContain("38,400,000");
    expect(allText).toContain("153.6 MB");
  });

  it("shows that one-hot × E returns the cat row", () => {
    expect(allText).toContain("giving `[0.80, 0.10, −0.40, 0.30]`");
  });

  it("shows cosine similarities from the example matrix", () => {
    // cat · dog = 0.56 + 0.02 + 0.12 + 0.12 = 0.82; ‖cat‖ = √0.90; ‖dog‖ = √0.78.
    const catDog = 0.82 / Math.sqrt(0.9 * 0.78);
    expect(catDog.toFixed(3)).toBe("0.979");
    // cat · sat = −0.16 + 0.09 − 0.04 − 0.15 = −0.26; ‖sat‖ = √1.11.
    const catSat = -0.26 / Math.sqrt(0.9 * 1.11);
    expect(catSat.toFixed(3)).toBe("-0.260");
    expect(allText).toContain("cat · dog = 0.82 and cos(cat, dog) = 0.979");
    expect(allText).toContain("cos(cat, sat) = −0.260");
  });

  it("shows the 2D cosine example: A = [1, 3], B = [3, 1]", () => {
    // 6 / (√10 · √10) = 0.6; arccos(0.6) = 53.13°.
    expect(((Math.acos(0.6) * 180) / Math.PI).toFixed(1)).toBe("53.1");
    expect(allText).toContain("cos θ = 6 / 10 = 0.60, and θ ≈ 53.1°");
  });

  it("shows a correct gradient step", () => {
    // z = [0.5, −0.2]; p_sat = 1 / (1 + e^−0.7).
    const pSat = 1 / (1 + Math.exp(-0.7));
    const loss = -Math.log(pSat);
    // ∂L/∂e = (p_sat − 1)·[1, 0] + p_ran·[0, 1] = [p_sat − 1, 1 − p_sat].
    const g = pSat - 1;
    const updated = [0.5 - 0.5 * g, -0.2 + 0.5 * g];
    const newPSat = 1 / (1 + Math.exp(-(updated[0]! - updated[1]!)));
    const newLoss = -Math.log(newPSat);

    expect(pSat.toFixed(3)).toBe("0.668");
    expect(loss.toFixed(3)).toBe("0.403");
    expect(updated.map((v) => v.toFixed(3))).toEqual(["0.666", "-0.366"]);
    expect(newPSat.toFixed(3)).toBe("0.737");
    expect(newLoss.toFixed(3)).toBe("0.305");

    expect(allText).toContain("p_sat = 0.668, p_ran = 0.332");
    expect(allText).toContain("`[−0.332, 0.332]`");
    expect(allText).toContain("`[0.666, −0.366]`");
    expect(allText).toContain("p_sat = 0.737, L = 0.305");
    expect(newLoss).toBeLessThan(loss);
  });

  it("shows the two “the” tokens becoming different once positions are added", () => {
    // the = [0.10, −0.30, 0.20, 0.05]; P[0] = [0.05, 0, 0.10, −0.05]; P[3] = [0.10, −0.05, −0.05, 0.05].
    expect(allText).toContain("`[0.15, −0.30, 0.30, 0.00]` at position 0");
    expect(allText).toContain("`[0.20, −0.35, 0.15, 0.10]` at position 3");
  });
});
