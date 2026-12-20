import { MULTI_HEAD_EXPLORERS } from "../../components/experiments/multi-head-attention/explorers";
import { MULTI_HEAD_LESSONS } from "../implement/multi-head-attention/lessons";
import { describe, expect, it } from "vitest";
import { EXPLORERS as POSITIONAL_EXPLORERS } from "../../components/experiments/positional-encoding/explorers";
import { EXPLORERS as SELF_ATTENTION_EXPLORERS } from "../../components/experiments/self-attention/explorers";
import { concatenateHeads, headWeights } from "../../lib/attention/multi-head";
import { selfAttention } from "../../lib/attention/self-attention";
import { maxDifference } from "../../lib/attention/test-support";
import { COURSE_LESSONS } from "../implement/self-attention/lessons";
import type { MultiHeadFigure } from "../multi-head-attention/figure-types";
import { CONFIG, D_K, D_MODEL, FIG_COST, FIG_KV, FIG_MASKS, FIG_MATMUL, FIG_PARAMETERS, FIG_ROPE, FIG_SPLIT, H1, H2, RESULT, TOKENS, WIDE } from "../multi-head-attention/lesson-figures";
import { MULTI_HEAD_WEIGHTS, MULTI_HEAD_X } from "../multi-head-attention/example-data";
import { multiHeadAttentionLesson as lesson } from "./multi-head-attention";
import type { LessonBlock } from "./types";

const blocks = lesson.sections.flatMap((s) => s.blocks);
const figures = blocks.flatMap((b): MultiHeadFigure[] => (b.type === "multiHead" ? [b.figure] : []));
const prose = blocks.flatMap((b: LessonBlock) => (b.type === "paragraph" ? [b.text] : b.type === "callout" ? [b.text] : [])).join("\n");

describe("Multi-Head Attention lesson structure", () => {
  it("has 14 sections in 4 chapters, in the order of the curriculum", () => {
    expect(lesson.sections.map((s) => s.id)).toEqual([
      "single-head-limits",
      "why-multiple-heads",
      "learned-patterns",
      "head-dimensions",
      "head-projections",
      "packed-projections",
      "per-head-attention",
      "comparing-heads",
      "concatenation",
      "output-projection",
      "masks",
      "positions",
      "cost",
      "transformer-block",
    ]);
    expect(lesson.chapters).toHaveLength(4);
    expect(lesson.sections.every((s) => s.objective)).toBe(true);
  });

  it("has 20–25 visualizations, each used once, and a knowledge check in every section", () => {
    expect(figures.length).toBeGreaterThanOrEqual(20);
    expect(figures.length).toBeLessThanOrEqual(25);
    const kinds = figures.map((f) => f.kind);
    expect(kinds.filter((k, i) => kinds.indexOf(k) !== i)).toEqual([]);
    for (const section of lesson.sections) expect(section.blocks.some((b) => b.type === "check"), section.id).toBe(true);
  });

  it("links only to explorers and lessons that exist", () => {
    const hrefs = blocks.flatMap((b) => (b.type === "related" ? b.items.map((i) => i.href) : []));
    expect(hrefs.length).toBeGreaterThan(0);
    for (const href of hrefs) {
      const [path, fragment = ""] = href.split("#");
      const ids: readonly string[] =
        path === "/learn/self-attention/experiment"
          ? SELF_ATTENTION_EXPLORERS.map((e) => e.id)
          : path === "/learn/positional-encoding/experiment"
            ? POSITIONAL_EXPLORERS.map((e) => e.id)
            : path === "/learn/self-attention/implement"
              ? COURSE_LESSONS.map((l) => l.id)
              : path === "/learn/multi-head-attention/experiment"
                ? MULTI_HEAD_EXPLORERS.map((e) => e.id)
                : path === "/learn/multi-head-attention/implement"
                  ? MULTI_HEAD_LESSONS.map((l) => l.id)
                  : [];
      expect(ids, href).toContain(fragment);
    }
  });

  it("labels the example's weights as hand-chosen and does not give heads fixed roles", () => {
    expect(prose).toContain("chosen by hand");
    expect(prose).toMatch(/not guaranteed to have simple human-readable roles/);
    expect(prose).not.toMatch(/head \d (is|acts as) (the|a) .*(syntax|grammar|coreference) head/i);
  });
});

describe("the claims in the prose match the library", () => {
  it("§01: one wide head's scores are the two heads' scores added", () => {
    const wide = WIDE.heads[0];
    expect(wide?.scores).toEqual(H1.scores.map((row, i) => row.map((s, j) => s + (H2.scores[i]?.[j] ?? 0))));
    expect(wide?.scale).toBeCloseTo(1 / Math.sqrt(D_MODEL), 15);
  });

  it("§01/§03: head 1 points t₀ at t₁, head 2 keeps t₀ on itself, and the wide head blends", () => {
    const argmax = (row: readonly number[] | undefined) => (row ?? []).indexOf(Math.max(...(row ?? [0])));
    expect(argmax(H1.weights[0])).toBe(1);
    expect(argmax(H1.weights[1])).toBe(0);
    expect(H2.weights.map(argmax)).toEqual([0, 1, 2]);
    // The prose quotes the computed percentages.
    expect(prose).toContain(`${TOKENS[1]} ${Math.round((H1.weights[0]?.[1] ?? 0) * 100)}%`);
  });

  it("§05: each head equals single-head self-attention with that head's weights", () => {
    RESULT.heads.forEach((head, i) => {
      const single = selfAttention(MULTI_HEAD_X, headWeights(MULTI_HEAD_WEIGHTS, CONFIG, i));
      expect(maxDifference(head.output, single.output)).toBeLessThan(1e-12);
    });
  });

  it("§07: the scale is 1/√d_k with the head's d_k", () => {
    expect(H1.scale).toBe(1 / Math.sqrt(D_K));
  });

  it("§10: the example's W_O gives [head₁ + head₂ | head₁ − head₂]", () => {
    RESULT.output.forEach((row, i) => {
      const a = H1.output[i] ?? [];
      const b = H2.output[i] ?? [];
      expect(maxDifference([row], [[...a.map((v, j) => v + (b[j] ?? 0)), ...a.map((v, j) => v - (b[j] ?? 0))]])).toBeLessThan(1e-12);
    });
  });
});

describe("figure data agrees with the library", () => {
  const find = <K extends MultiHeadFigure["kind"]>(kind: K) => figures.find((f): f is Extract<MultiHeadFigure, { kind: K }> => f.kind === kind);

  it("the matmul terms sum to the projected keys", () => {
    if (FIG_MATMUL.kind !== "matmulSteps") throw new Error("wrong figure");
    FIG_MATMUL.partialSums.forEach((row, i) => row.forEach((sums, j) => expect(sums.at(-1)).toBeCloseTo(H1.key[i]?.[j] ?? Number.NaN, 12)));
    const [r, c] = FIG_MATMUL.initialCell ?? [0, 0];
    expect(H1.key[r]?.[c]).not.toBe(0); // the first walk-through adds up to something
    FIG_MATMUL.terms.forEach((row, i) => row.forEach((terms, j) => expect(terms.reduce((s, t) => s + t, 0)).toBeCloseTo(H1.key[i]?.[j] ?? Number.NaN, 12)));
  });

  it("the split parts are the heads' keys, and the concatenation is concatenateHeads", () => {
    if (FIG_SPLIT.kind !== "split") throw new Error("wrong figure");
    expect(FIG_SPLIT.parts.map((p) => p.values)).toEqual(RESULT.heads.map((h) => h.key));
    expect(find("concat")?.result.values).toEqual(concatenateHeads(RESULT.heads.map((h) => h.output)));
  });

  it("the mask figure shows one shared mask, and the fully masked row is zero and flagged", () => {
    if (FIG_MASKS.kind !== "masks") throw new Error("wrong figure");
    const last = FIG_MASKS.variants.at(-1);
    expect(last?.fullyMaskedRows).toEqual([true, false, false]);
    for (const weights of last?.heads ?? []) expect(weights[0]).toEqual([0, 0, 0]);
    // Identical heads are flagged (and explained as a coincidence) only where the numbers really are identical.
    expect(last?.identicalAcrossHeads).toBe(true);
    expect(last?.remark).toMatch(/coincidence/);
    expect(FIG_MASKS.variants[1]?.identicalAcrossHeads).toBe(false);
    expect(FIG_MASKS.variants[1]?.remark).toBeUndefined();
    expect(FIG_MASKS.variants[1]?.allowed).toEqual([
      [true, false, false],
      [true, true, false],
      [true, true, true],
    ]);
  });

  it("RoPE: a common shift keeps the dot product (equal along every diagonal), and the first pair turns 1 radian per position", () => {
    if (FIG_ROPE.kind !== "rope") throw new Error("wrong figure");
    expect(FIG_ROPE.angles.map((a) => a[0])).toEqual(FIG_ROPE.angles.map((_, position) => position));
    for (const head of FIG_ROPE.heads) {
      const p = FIG_ROPE.positions;
      for (let m = 0; m < p; m++) {
        for (let n = 0; n < p; n++) {
          for (let shift = 1; m + shift < p && n + shift < p; shift++) {
            expect(head.scores[m + shift]?.[n + shift]).toBeCloseTo(head.scores[m]?.[n] ?? Number.NaN, 12);
            // The angle between each query pair and key pair is unchanged by the shift too (up to a full turn).
            head.pairAngles[m]?.[n]?.forEach((angle, k) => {
              const shifted = head.pairAngles[m + shift]?.[n + shift]?.[k] ?? Number.NaN;
              expect(Math.cos(shifted - angle)).toBeCloseTo(1, 9);
            });
          }
        }
      }
      // Rotation never changes a vector's length; at equal positions the score is the unrotated score.
      head.rotatedQueries.forEach((q) => expect(Math.hypot(...q)).toBeCloseTo(Math.hypot(...head.query), 12));
      expect(head.scores[0]?.[0]).toBeCloseTo(head.unrotatedScore, 12);
    }
    // Different offsets give different scores, so the figure shows real position dependence.
    const scores = FIG_ROPE.heads[1]?.scores;
    expect(Math.abs((scores?.[0]?.[1] ?? 0) - (scores?.[0]?.[3] ?? 0))).toBeGreaterThan(1e-3);
  });

  it("parameters and multiplications stay constant across head counts while stored weights grow", () => {
    if (FIG_PARAMETERS.kind !== "parameters") throw new Error("wrong figure");
    const rows = FIG_PARAMETERS.rows;
    expect(rows.every((r) => r.parameters === rows[0]?.parameters)).toBe(true);
    expect(rows.every((r) => r.multiplications === rows[0]?.multiplications)).toBe(true);
    expect(rows.map((r) => r.attentionEntries / (rows[0]?.attentionEntries ?? 1))).toEqual(rows.map((r) => r.heads));
  });

  it("the n² attention terms take a growing share as sequences get longer", () => {
    if (FIG_COST.kind !== "cost") throw new Error("wrong figure");
    const shares = FIG_COST.rows.map((r) => r.attention / r.total);
    expect(shares.every((s, i) => i === 0 || s > (shares[i - 1] ?? 0))).toBe(true);
  });

  it("the hero, parallel, one-versus-many and before/after figures carry the library's numbers", () => {
    expect(find("hero")?.heads).toEqual(RESULT.heads.map((h) => h.weights));
    const parallel = find("parallel");
    expect(parallel?.heads.map((h) => h.weights)).toEqual(RESULT.heads.map((h) => h.weights));
    expect(parallel?.output).toEqual(RESULT.output);
    const oneVsMany = find("oneVersusMany");
    oneVsMany?.singleScores.forEach((row, i) => row.forEach((s, j) => expect(s).toBeCloseTo((oneVsMany.headScores[0]?.[i]?.[j] ?? 0) + (oneVsMany.headScores[1]?.[i]?.[j] ?? 0), 12)));
    const compare = find("mixingCompare");
    compare?.contributions.forEach((row, i) => row.forEach((parts, j) => expect(parts.reduce((s, p) => s + p, 0)).toBeCloseTo(RESULT.output[i]?.[j] ?? Number.NaN, 12)));
    expect(find("packedWeights")?.outputName).toBe("K");
  });

  it("sharing keys and values shrinks the cache in proportion to the K/V heads", () => {
    if (FIG_KV.kind !== "kvSharing") throw new Error("wrong figure");
    const { dK, options } = FIG_KV;
    expect(options.map((o) => o.cacheValuesPerToken)).toEqual(options.map((o) => 2 * o.kvHeads * dK));
  });
});
