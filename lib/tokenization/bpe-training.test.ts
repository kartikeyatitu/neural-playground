import { describe, expect, it } from "vitest";
import { BPE_TRAINING_TEXT } from "../../content/experiments/tokenization/vocabularies";
import { bpeTrainingSteps, trainBpe } from "./bpe";
import { preTokenize } from "./text-processing";

const TOY = [
  { word: "hug", count: 10 },
  { word: "pug", count: 5 },
  { word: "pun", count: 12 },
  { word: "bun", count: 4 },
  { word: "hugs", count: 5 },
];

describe("bpeTrainingSteps", () => {
  const steps = bpeTrainingSteps(TOY, 3);

  it("reproduces the lesson's worked example: ug (20), un (16), hug (15)", () => {
    expect(steps).toHaveLength(4);
    expect(steps.slice(1).map((s) => [s.merge?.result, s.pairs[0]?.count])).toEqual([["ug", 20], ["un", 16], ["hug", 15]]);
    expect(steps[3]?.words.map((w) => w.symbols.join("·"))).toEqual(["hug", "p·ug", "p·un", "b·un", "hug·s"]);
    expect(steps[0]?.vocabulary).toEqual(["b", "g", "h", "n", "p", "s", "u"]);
    expect(steps[3]?.vocabulary.slice(7)).toEqual(["ug", "un", "hug"]);
  });

  it("weights each pair by word frequency and lists pairs best-first, ties alphabetical", () => {
    const first = steps[0]?.pairs ?? [];
    expect(first[0]).toEqual({ left: "u", right: "g", count: 20 });
    expect(first.reduce((sum, p) => sum + p.count, 0)).toBe(TOY.reduce((sum, w) => sum + w.count * (w.word.length - 1), 0));
    for (let i = 1; i < first.length; i++) expect((first[i - 1]?.count ?? 0) >= (first[i]?.count ?? 0)).toBe(true);
  });

  it("marks where each merge happened and stops when no pair occurs twice", () => {
    expect(steps[1]?.words.map((w) => w.mergedAt)).toEqual([[1], [1], [], [], [1]]);
    const all = bpeTrainingSteps([{ word: "ab", count: 1 }], 10);
    expect(all).toHaveLength(1); // one occurrence: nothing worth merging
  });

  it("learns the same merges as trainBpe on the same words", () => {
    const chunks = preTokenize(BPE_TRAINING_TEXT, "gpt2-regex");
    const words = chunks.filter((c, i) => chunks.indexOf(c) === i).map((word) => ({ word, count: chunks.filter((c) => c === word).length }));
    const traced = bpeTrainingSteps(words, 40).slice(1).map((s) => s.merge?.result);
    expect(traced).toEqual(trainBpe(BPE_TRAINING_TEXT, { mode: "character", maxMerges: 40 }).merges.map((m) => m.result));
  });

  it("refuses invalid input", () => {
    expect(() => bpeTrainingSteps([], 1)).toThrow(RangeError);
    expect(() => bpeTrainingSteps([{ word: "a", count: 0 }], 1)).toThrow(RangeError);
    expect(() => bpeTrainingSteps(TOY, -1)).toThrow(RangeError);
  });
});
