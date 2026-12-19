import { describe, expect, it } from "vitest";
import { attentionCost } from "../../lib/attention/complexity";
import { createCausalMask } from "../../lib/attention/masks";
import { transposeMatrix } from "../../lib/attention/matrix";
import { selfAttention } from "../../lib/attention/self-attention";
import { softmaxWorking } from "../../lib/attention/softmax";
import { EXAMPLE_WEIGHTS, EXAMPLE_X } from "../self-attention/example-data";
import { embeddingsLesson } from "./embeddings";
import { positionalEncodingLesson } from "./positional-encoding";
import { selfAttentionLesson } from "./self-attention";
import { tokenizationLesson } from "./tokenization";
import type { LessonBlock, TensorData } from "./types";

const sections = selfAttentionLesson.sections;
const blocks = sections.flatMap((section) => section.blocks);
const section = (id: string) => sections.find((s) => s.id === id)?.blocks ?? [];
const ofType = <T extends LessonBlock["type"]>(list: readonly LessonBlock[], type: T) =>
  list.filter((b): b is Extract<LessonBlock, { type: T }> => b.type === type);

/** Every string a reader sees, joined, for content checks. */
function visibleText(block: LessonBlock): string {
  switch (block.type) {
    case "paragraph":
      return block.text;
    case "callout":
      return `${block.title} ${block.text}`;
    case "list":
      return block.items.join(" ");
    case "definitions":
      return block.items.map((item) => `${item.term} ${item.definition}`).join(" ");
    case "table":
      return [block.caption, ...block.columns, ...block.rows.flat()].join(" ");
    case "formula":
      return [block.caption, block.expression, ...block.where.map((w) => `${w.symbol} ${w.meaning}`)].join(" ");
    case "check":
      return block.questions.flatMap((q) => [q.question, ...q.options, q.explanation]).join(" ");
    case "flow":
      return [block.caption, block.note ?? "", ...block.steps.map((s) => `${s.label} ${s.detail ?? ""}`)].join(" ");
    case "tokenFocus":
      return `${block.caption} ${block.note}`;
    case "tensor":
    case "projection":
    case "matmul":
    case "softmax":
    case "contributions":
    case "mask":
    case "attention":
      return `${block.caption} ${block.note ?? ""}`;
    default:
      return "";
  }
}
const allText = blocks.map(visibleText).join(" ");
const sectionText = (id: string) => section(id).map(visibleText).join(" ");

const base = selfAttention(EXAMPLE_X, EXAMPLE_WEIGHTS);
const causal = selfAttention(EXAMPLE_X, EXAMPLE_WEIGHTS, { causal: true });
const tensorsNamed = (name: string): TensorData[] =>
  blocks.flatMap((b) =>
    b.type === "tensor"
      ? [b.tensor]
      : b.type === "projection"
        ? [b.input, ...b.branches.flatMap((branch) => [branch.weight, branch.output])]
        : b.type === "matmul"
          ? [b.left, b.right, b.result]
          : [],
  ).filter((t) => t.name === name);

describe("Self-Attention lesson structure", () => {
  it("has the fifteen sections in five chapters, in order", () => {
    expect(selfAttentionLesson.chapters?.map((c) => [c.title, c.sectionIds])).toEqual([
      ["Foundations", ["what-is-attention", "why-attention", "query-key-value", "projections"]],
      ["Attention mathematics", ["matrix-multiplication", "attention-scores", "scaling", "softmax", "attention-weights"]],
      ["Computing attention", ["weighted-values", "attention-pipeline"]],
      ["Masking and position", ["causal-masking", "padding-masking", "position-and-attention"]],
      ["Transformer context", ["complexity"]],
    ]);
    expect(sections).toHaveLength(15);
  });

  it("gives every section a learning objective and addresses a misconception", () => {
    for (const s of sections) {
      expect(s.objective?.trim(), s.id).toBeTruthy();
      const misconception = s.blocks.some((b) => b.type === "callout" && b.tone === "caution" && b.title.startsWith("Misconception:"));
      expect(misconception, `${s.id} has a misconception callout`).toBe(true);
    }
  });

  it("checks understanding in every section", () => {
    for (const s of sections) expect(s.blocks.some((b) => b.type === "check"), s.id).toBe(true);
  });

  it("leaves the other lessons without chapters, so they render as before", () => {
    for (const lesson of [tokenizationLesson, embeddingsLesson, positionalEncodingLesson]) expect(lesson.chapters).toBeUndefined();
  });

  it("does not use Markdown emphasis, which lesson text does not render", () => {
    expect(allText).not.toMatch(/\*\*|__/);
  });

  it("links only to this module's experiment explorers", () => {
    for (const related of ofType(blocks, "related")) {
      for (const item of related.items) expect(item.href).toMatch(/^\/learn\/self-attention\/experiment#(projections|scores|softmax|heatmap|masks|pipeline)$/);
    }
  });
});

describe("Self-Attention worked example: every figure comes from lib/attention", () => {
  it("shows X, Wq, Wk, Wv, Q, K and V exactly as computed", () => {
    const expected: [string, readonly (readonly number[])[]][] = [
      ["X", EXAMPLE_X],
      ["Wq", EXAMPLE_WEIGHTS.wq],
      ["Wk", EXAMPLE_WEIGHTS.wk],
      ["Wv", EXAMPLE_WEIGHTS.wv],
      ["Q", base.query],
      ["K", base.key],
      ["V", base.value],
      ["Kᵀ", transposeMatrix(base.key)],
      ["S = QKᵀ", base.scores],
      ["A", base.weights],
      ["O", base.output],
    ];
    for (const [name, values] of expected) {
      const shown = tensorsNamed(name);
      expect(shown.length, `${name} is shown`).toBeGreaterThan(0);
      for (const t of shown) expect(t.values, name).toEqual(values);
    }
  });

  it("matches the hand-calculated values", () => {
    // Independent of the code: the integers worked by hand in the Stage B review.
    expect(tensorsNamed("Q")[0]?.values).toEqual([
      [1, 1, 1, 1],
      [-2, 0, 2, 0],
      [0, 0, 2, 1],
    ]);
    expect(tensorsNamed("S = QKᵀ")[0]?.values).toEqual([
      [0, 4, 3],
      [4, 0, 2],
      [3, 4, 5],
    ]);
    expect(tensorsNamed("S / √4")[0]?.values).toEqual([
      [0, 2, 1.5],
      [2, 0, 1],
      [1.5, 2, 2.5],
    ]);
    expect(allText).toContain("[1, 1, 1, 1] [−2, 0, 2, 0] [0, 0, 2, 1]");
    const weights = ofType(section("attention-weights"), "attention")[0]?.weights ?? [];
    [
      [0.0777, 0.5741, 0.3482],
      [0.6652, 0.09, 0.2447],
      [0.1863, 0.3072, 0.5065],
    ].forEach((row, i) => row.forEach((w, j) => expect(weights[i]?.[j]).toBeCloseTo(w, 4)));
  });

  it("works out the highlighted products with the library's results", () => {
    const [projection] = ofType(section("matrix-multiplication"), "matmul");
    expect(projection?.working).toBe("0·1 + 2·1 + 0·0 = 2");
    const [score] = ofType(section("attention-scores"), "matmul");
    expect(score?.working).toBe("q0 · k1 = 1·2 + 1·0 + 1·2 + 1·0 = 4");
  });

  it("shows the softmax steps of query t₀ from softmaxWorking", () => {
    const [block] = ofType(section("softmax"), "softmax");
    const working = softmaxWorking(base.scaledScores[0] ?? []);
    expect(block?.scores).toEqual(base.scaledScores[0]);
    expect(block?.exponentials).toEqual(working.exponentials);
    expect(block?.total).toBe(working.total);
    expect(block?.weights).toEqual(base.weights[0]);
  });

  it("shows query t₀'s contributions summing to its output", () => {
    const [block] = ofType(section("weighted-values"), "contributions");
    expect(block?.output).toEqual(base.output[0]);
    expect(block?.values).toEqual(base.value);
  });

  it("states that the example values are educational, not trained", () => {
    const [projection] = ofType(section("projections"), "projection");
    expect(projection?.note).toMatch(/Educational example/);
    expect(projection?.note).toMatch(/not trained/);
  });
});

describe("Self-Attention masks", () => {
  it("shows the causal mask lower-triangular, and causal weights from the library", () => {
    const [mask] = ofType(section("causal-masking"), "mask");
    expect(mask?.allowed).toEqual(createCausalMask(6));
    const [attention] = ofType(section("causal-masking"), "attention");
    expect(attention?.weights).toEqual(causal.weights);
    expect(attention?.weights[0]).toEqual([1, 0, 0]);
  });

  it("explains masking before softmax with the computed wrong alternative", () => {
    const text = sectionText("causal-masking");
    expect(text).toContain("masking first gives [0.8808, 0.1192, 0]");
    expect(text).toContain("zeroing afterwards gives [0.6652, 0.0900, 0], which sums to 0.7553");
  });

  it("documents the library convention next to PyTorch's and Hugging Face's", () => {
    const text = sectionText("padding-masking");
    for (const phrase of ["This library", "scaled_dot_product_attention", "nn.MultiheadAttention", "key_padding_mask", "Hugging Face", "Annotated Transformer"]) {
      expect(text).toContain(phrase);
    }
  });

  it("describes the fully masked row and the library's flag", () => {
    const text = sectionText("padding-masking");
    expect(text).toContain("0/0");
    expect(text).toContain("fullyMaskedRows = [true, false, false]");
    expect(text).toContain("weights [0, 0, 0], output [0, 0]");
  });

  it("distinguishes unmasked, causal and padding attention", () => {
    const [table] = ofType(section("causal-masking"), "table");
    expect(table?.rows.map((row) => row[1])).toEqual(["None (padding only)", "Causal", "None (padding only)"]);
    expect(allText).toContain("Misconception: “padding and causal masks are the same thing”");
  });
});

describe("Self-Attention position, explanations and cost", () => {
  it("shows order mattering only once a mask or position is present", () => {
    const [table] = ofType(section("position-and-attention"), "table");
    expect(table?.rows.map((row) => [row[0], row[3]])).toEqual([
      ["No mask, no position", "Yes"],
      ["Causal mask, no position", "No"],
      ["Sinusoidal positions added to X", "No"],
      ["RoPE on Q and K", "No"],
    ]);
  });

  it("explains additive positions and RoPE as separate paths", () => {
    const flows = ofType(section("position-and-attention"), "flow").map((f) => f.caption);
    expect(flows.some((c) => c.includes("before the projections"))).toBe(true);
    expect(flows.some((c) => c.includes("after the projections"))).toBe(true);
  });

  it("says attention weights are not a complete explanation, citing both sides", () => {
    const text = sectionText("attention-weights");
    expect(text).toContain("Attention is not Explanation");
    expect(text).toContain("Attention is not not Explanation");
  });

  it("presents simplified multiplication counts, not FLOPs, from attentionCost", () => {
    const text = sectionText("complexity");
    expect(text).toContain("simplified counts");
    expect(text).toContain("not runtime FLOPs");
    const [exampleTable, scaleTable] = ofType(section("complexity"), "table");
    const cost = attentionCost(3, 3, 4, 2);
    expect(exampleTable?.rows.map((row) => row[3])).toEqual([
      String(cost.projectionMultiplications),
      String(cost.scoreMultiplications),
      String(cost.aggregationMultiplications),
      String(cost.attentionMatrixEntries),
    ]);
    expect(scaleTable?.rows[0]?.[3]).toBe("262,144");
    expect(text).toContain("n = 6,144");
  });

  it("explains Q/K/V by the guaranteed symmetry of X·Xᵀ, not by a claim that tokens attend to themselves", () => {
    const text = sectionText("query-key-value");
    expect(text).toContain("S = X·Xᵀ, and that matrix is always symmetric");
    expect(text).toContain("S = X·Wq·Wkᵀ·Xᵀ, which is not symmetric in general");
    expect(text).toContain("The value projection Wv is independent of both");
    expect(text).not.toMatch(/mostly attend to itself|attend to each other equally/);
  });

  it("ties the cost crossover to the illustrative dimensions, not a general threshold", () => {
    const text = sectionText("complexity");
    expect(text).toContain("For this illustrative configuration only (one head, d_model = 4096, dₖ = dᵥ = 128, counting multiplications alone) that is n = 6,144");
    expect(text).toContain("for the worked example's tiny dimensions it is n = 5");
    expect(text).toContain("It is not a general threshold");
  });

  it("attributes claims to their sources accurately", () => {
    // Checked against the sources: Bahdanau et al. (ICLR 2015) §3.1 wording; Vaswani et al. §3.2.1's
    // scaling footnote is unnumbered here because its number differs between the PDF and arXiv HTML.
    expect(sectionText("what-is-attention")).toContain("“decides parts of the source sentence to pay attention to”");
    expect(allText).not.toMatch(/Attention was introduced|footnote 4/);
    expect(sectionText("projections")).toContain("d_model = 512 and each of its 8 heads used dₖ = dᵥ = d_model / 8 = 64 (Vaswani et al., §3.2.2)");
  });

  it("cites its primary and implementation sources", () => {
    for (const source of [
      "Attention Is All You Need",
      "Neural Machine Translation by Jointly Learning to Align and Translate",
      "The Annotated Transformer",
      "CS231n",
      "torch.nn.functional.scaled_dot_product_attention",
      "FlashAttention",
      "Hugging Face",
      "On Layer Normalization in the Transformer Architecture",
    ]) {
      expect(allText, source).toContain(source);
    }
  });

  it("labels the “it” example as illustrative", () => {
    const [focus] = ofType(section("what-is-attention"), "tokenFocus");
    expect(focus?.note).toMatch(/^Illustrative weights, made by hand/);
    expect(focus?.variants.map((v) => v.tokens[v.focus])).toEqual(["it", "it"]);
  });
});
