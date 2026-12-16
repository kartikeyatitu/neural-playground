import { describe, expect, it } from "vitest";
import { positionalEncodingLesson } from "./positional-encoding";
import type { LessonBlock } from "./types";

const sections = positionalEncodingLesson.sections;
const blocks = sections.flatMap((section) => section.blocks);
const section = (id: string) => sections.find((s) => s.id === id)?.blocks ?? [];
const tables = (id: string) => section(id).filter((b): b is Extract<LessonBlock, { type: "table" }> => b.type === "table");

/** Every string a reader sees in a block, joined. */
function visibleText(block: LessonBlock): string {
  switch (block.type) {
    case "paragraph":
      return block.text;
    case "callout":
      return `${block.title} ${block.text}`;
    case "list":
      return block.items.join(" ");
    case "table":
      return [block.caption, ...block.columns, ...block.rows.flat()].join(" ");
    case "formula":
      return [block.caption, block.expression, ...block.where.map((w) => `${w.symbol} ${w.meaning}`)].join(" ");
    case "check":
      return block.questions.flatMap((q) => [q.question, ...q.options, q.explanation]).join(" ");
    case "vectors":
    case "matrix":
    case "flow":
    case "heatmap":
    case "series":
      return `${block.caption} ${block.note ?? ""}`;
    default:
      return "";
  }
}
const allText = blocks.map(visibleText).join(" ");

describe("Positional Encoding lesson structure", () => {
  it("covers the fourteen curriculum topics in order", () => {
    expect(sections.map((s) => s.id)).toEqual([
      "why-position",
      "without-position",
      "where-position-enters",
      "absolute-versus-relative",
      "sinusoidal",
      "frequencies",
      "visualizing",
      "learned",
      "rope",
      "rope-rotation",
      "rope-attention",
      "comparison",
      "misconceptions",
      "pipeline-summary",
    ]);
  });

  it("gives every section a learning objective and addresses a misconception", () => {
    for (const s of sections) {
      expect(s.objective?.trim(), s.id).toBeTruthy();
      const misconception = s.blocks.some((b) => b.type === "callout" && b.tone === "caution" && b.title.startsWith("Misconception:"));
      expect(misconception, `${s.id} has a misconception callout`).toBe(true);
    }
  });

  it("includes knowledge checks", () => {
    expect(blocks.filter((b) => b.type === "check").length).toBeGreaterThanOrEqual(5);
  });

  it("says whether each matrix is example data or exact formula output", () => {
    for (const block of blocks) {
      if (block.type === "matrix") expect(block.note).toMatch(/Educational example|Computed from the formula/);
    }
  });

  it("labels hand-made values in the RoPE examples as educational", () => {
    for (const block of [...section("rope-rotation"), ...section("rope-attention")]) {
      if (block.type === "vectors") expect(block.note).toMatch(/Educational example/);
    }
    expect(tables("rope-attention")[0]?.caption).toMatch(/educational example/);
  });

  it("does not use Markdown emphasis, which lesson text does not render", () => {
    expect(allText).not.toMatch(/\*\*|__/);
  });

  it("cites its primary sources", () => {
    for (const source of ["Attention Is All You Need", "RoFormer", "Positional Interpolation", "Train Short, Test Long", "Llama 3 Herd"]) {
      expect(allText).toContain(source);
    }
  });

  it("names only model configurations that were checked against documentation", () => {
    const models = tables("comparison")[1]?.rows.map((row) => row[0]) ?? [];
    expect(models).toEqual([
      "Transformer (Vaswani et al., 2017)",
      "BERT",
      "GPT-2",
      "RoFormer (Su et al., 2021)",
      "GPT-J",
      "LLaMA",
      "Llama 3",
      "T5",
    ]);
  });
});

describe("Positional Encoding worked examples (hand-checked)", () => {
  it("shows the two word orders giving identical outputs without positions, and different ones with them", () => {
    const [plain, positioned] = tables("without-position");
    // Rows: dog, bites, man; columns: token, output in order A, output in order B.
    for (const row of plain?.rows ?? []) expect(row[1]).toBe(row[2]);
    const dog = positioned?.rows.find((row) => row[0] === "dog");
    expect(dog?.[1]).not.toBe(dog?.[2]);
  });

  it("computes PE(2) for d = 4: [sin 2, cos 2, sin 0.02, cos 0.02]", () => {
    expect(allText).toContain("[0.9093, −0.4161, 0.0200, 0.9998]");
    const values = tables("sinusoidal")[0]?.rows.map((row) => row[4]);
    expect(values).toEqual(["0.9093", "−0.4161", "0.0200", "0.9998"]);
  });

  it("lists frequencies 1, 0.1, 0.01, 0.001 and wavelengths 2π × 1, 10, 100, 1000 for d = 8", () => {
    const rows = tables("frequencies")[0]?.rows ?? [];
    expect(rows.map((row) => row[2])).toEqual(["1.0000", "0.1000", "0.0100", "0.0010"]);
    expect(rows.map((row) => row[3])).toEqual(["6.3", "62.8", "628.3", "6283.2"]);
  });

  it("describes the dot products as not falling steadily (k = 4: 5.56, k = 6: 6.44)", () => {
    expect(allText).toContain("from 5.56 at offset 4 to 6.44 at offset 6");
  });

  it("shows PE(p) · PE(p + k) depending only on k", () => {
    const rows = tables("visualizing")[0]?.rows ?? [];
    expect(rows[0]?.[1]).toBe("8.0000"); // k = 0: d/2 = 8 pairs, each cos 0 = 1
    for (const row of rows) expect(row[1]).toBe(row[2]);
  });

  it("adds position rows to the cat embedding: E[cat] + P[1] and E[cat] + P[3]", () => {
    const rows = tables("learned")[0]?.rows ?? [];
    // cat = [0.8, 0.1, −0.4, 0.3]; P[1] = [0, 0.1, 0.05, 0]; P[3] = [0.1, −0.05, −0.05, 0.05].
    expect(rows[0]?.[3]).toBe("[0.80, 0.20, −0.35, 0.30]");
    expect(rows[1]?.[3]).toBe("[0.90, 0.05, −0.45, 0.35]");
  });

  it("rotates the 2D query by 1 radian: q′ = [cos 1 − 0.5 sin 1, sin 1 + 0.5 cos 1]", () => {
    const plot = section("rope-rotation").find((b): b is Extract<LessonBlock, { type: "vectors" }> => b.type === "vectors");
    const rotated = plot?.points.find((p) => p.label.startsWith("q′"));
    expect(rotated?.x).toBeCloseTo(Math.cos(1) - 0.5 * Math.sin(1), 12);
    expect(rotated?.y).toBeCloseTo(Math.sin(1) + 0.5 * Math.cos(1), 12);
  });

  it("gives the slowest d = 8 pair a full turn every 2π · 1000 ≈ 6,283 positions", () => {
    expect(allText).toContain("a full turn only every 6,283 positions");
  });

  it("explains the marked angle: 10.3° between q and k plus 1 rad (57.3°) gives 67.6°", () => {
    // q = [1, 0.5] at atan(0.5) = 26.57°, k = [0.8, 0.6] at atan(0.75) = 36.87°: 10.3° apart.
    expect(allText).toContain("the original 10.3° between q and k plus the offset n − m = 1 rad (57.3°)");
  });

  it("lists the d = 8 rotation angles at m = 3 as 3, 0.3, 0.03, 0.003 radians", () => {
    const rows = tables("rope-rotation")[0]?.rows ?? [];
    expect(rows.map((row) => row[2])).toEqual(["3.0000", "0.3000", "0.0300", "0.0030"]);
  });

  it("gives equal RoPE scores for equal offsets, the plain score at offset 0, and different ones otherwise", () => {
    const rows = tables("rope-attention")[0]?.rows ?? [];
    const scoreAt = (offset: string) => rows.filter((row) => row[2] === offset).map((row) => row[3]);
    const offsetOne = scoreAt("1");
    expect(offsetOne).toHaveLength(4);
    expect(new Array(offsetOne.length).fill(offsetOne[0])).toEqual(offsetOne);
    // Offset 0: q · k = 1·0.8 + 0.5·0.6 + 0.2·(−0.3) + (−0.4)·0.5 = 0.84.
    expect(scoreAt("0")).toEqual(["0.8400"]);
    expect(scoreAt("3")).toHaveLength(2); // (0, 3) and (10, 13)
    expect(scoreAt("3")[0]).toBe(scoreAt("3")[1]);
    expect(scoreAt("−3")).toHaveLength(1);
    expect(scoreAt("3")[0]).not.toBe(scoreAt("−3")[0]);
    expect(scoreAt("3")[0]).not.toBe(offsetOne[0]);
  });
});
