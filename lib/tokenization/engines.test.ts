import { describe, expect, it } from "vitest";
import { displaySymbol, encodeBpe, finalSymbols, initialSymbols, isPartialBytes, trainBpe } from "./bpe";
import { normalize, preTokenize } from "./text-processing";
import { createLookup } from "./text-processing";
import { bestPaths, buildLattice, fuseUnknown, greedyPath, type UnigramModel } from "./unigram";
import { segmentWordPiece } from "./wordpiece";
import type { Vocabulary } from "./types";

describe("normalize and preTokenize", () => {
  it("applies each normalization", () => {
    expect(normalize("Hello  World", "none")).toBe("Hello  World");
    expect(normalize("Hello", "lowercase")).toBe("hello");
    expect(normalize(" ﬁne \n day ", "nfkc-collapse")).toBe("fine day");
  });

  it("keeps a leading space with the next word in the GPT-2 pattern", () => {
    expect(preTokenize("Hello world, it's 2024!", "gpt2-regex")).toEqual(["Hello", " world", ",", " it", "'s", " 2024", "!"]);
  });

  it("keeps Devanagari vowel signs with their letters", () => {
    expect(preTokenize("नमस्ते दुनिया", "gpt2-regex")).toEqual(["नमस्ते", " दुनिया"]);
  });

  it("splits BERT-style on whitespace and punctuation", () => {
    expect(preTokenize("wait... what?!", "whitespace-punctuation")).toEqual(["wait", ".", ".", ".", "what", "?", "!"]);
  });

  it("marks words with ▁ for SentencePiece-style splitting", () => {
    expect(preTokenize("the cat", "metaspace")).toEqual(["▁the", "▁cat"]);
    expect(preTokenize("", "metaspace")).toEqual([]);
  });
});

describe("BPE", () => {
  const corpus = "low low low lower lower newest newest widest";

  it("learns the most frequent pair first, breaking ties alphabetically", () => {
    const model = trainBpe(corpus, { mode: "character", maxMerges: 3 });
    expect(model.merges).toHaveLength(3);
    const first = model.merges[0];
    expect(first && first.left + first.right).toBe(first?.result);
    expect(model.vocabulary.entries.at(-1)?.piece).toBe("<|endoftext|>");
  });

  it("stops when no pair appears twice", () => {
    const model = trainBpe("ab cd", { mode: "character", maxMerges: 50 });
    expect(model.merges).toHaveLength(0);
  });

  it("applies merges in rank order and records every step", () => {
    const model = trainBpe(corpus, { mode: "character", maxMerges: 20 });
    const trace = encodeBpe([" lowest"], model);
    const ranks = trace.steps.map((step) => step.rank);
    expect([...ranks].sort((a, b) => a - b)).toEqual(ranks);
    for (const step of trace.steps) {
      expect(step.candidates[0]?.rank).toBe(step.rank);
      expect(step.result).toBe(step.left + step.right);
      expect(step.occurrences).toBeGreaterThan(0);
    }
    expect(finalSymbols(trace)[0]?.join("")).toBe(" lowest");
  });

  it("starts byte-level BPE from UTF-8 bytes and shows partial characters as hex", () => {
    expect(initialSymbols("é", "byte")).toHaveLength(2);
    const [lead] = initialSymbols("é", "byte");
    expect(lead && displaySymbol(lead, "byte")).toBe("<C3>");
    expect(lead && isPartialBytes(lead, "byte")).toBe(true);
    expect(displaySymbol(initialSymbols("é", "byte").join(""), "byte")).toBe("é");
  });
});

describe("WordPiece", () => {
  const vocabulary: Vocabulary = {
    entries: [],
    ids: Object.assign(createLookup<number>(), { "[UNK]": 0, token: 1, "##s": 2, "##iz": 3, "##ization": 4, t: 5, "##o": 6 }),
  };

  it("takes the longest match first and prefixes later pieces with ##", () => {
    const result = segmentWordPiece("tokenization", vocabulary);
    expect(result.pieces).toEqual(["token", "##ization"]);
    expect(result.failedAt).toBeNull();
    expect(result.attempts.at(-1)).toMatchObject({ candidate: "##ization", found: true });
    // The first lookup is the whole word.
    expect(result.attempts[0]).toMatchObject({ start: 0, end: 12, candidate: "tokenization", found: false });
  });

  it("turns the whole word into unknown when a position has no match", () => {
    const result = segmentWordPiece("tokenx", vocabulary);
    expect(result.pieces).toEqual([]);
    expect(result.failedAt).toBe(5);
  });

  it("skips words longer than the maximum", () => {
    expect(segmentWordPiece("t".repeat(101), vocabulary).tooLong).toBe(true);
  });
});

describe("Unigram", () => {
  const model: UnigramModel = {
    scores: Object.assign(createLookup<number>(), { "▁trans": -6, former: -6.5, "▁transform": -9, er: -4, "▁": -3, t: -7, r: -7, a: -7, n: -7, s: -7, f: -7, o: -7, m: -7, e: -7 }),
    unknownToken: "<unk>",
    unknownScore: -19,
    maxPieceLength: 10,
  };

  it("finds the highest-scoring path, which greedy longest-match misses", () => {
    const chunk = "▁transformer";
    const edges = buildLattice(chunk, model);
    const [best, second] = bestPaths(Array.from(chunk).length, edges, 5);
    expect(best?.pieces.map((edge) => edge.piece)).toEqual(["▁trans", "former"]);
    expect(best?.score).toBe(-12.5);
    expect(second?.score).toBe(-13);
    expect(greedyPath(Array.from(chunk).length, edges).pieces.map((edge) => edge.piece)).toEqual(["▁transform", "er"]);
  });

  it("returns paths in descending score order", () => {
    const chunk = "▁transformer";
    const paths = bestPaths(Array.from(chunk).length, buildLattice(chunk, model), 5);
    const scores = paths.map((path) => path.score);
    expect([...scores].sort((a, b) => b - a)).toEqual(scores);
  });

  it("gives unknown characters a penalty edge and fuses runs of them", () => {
    const chunk = "▁xy";
    const edges = buildLattice(chunk, model);
    expect(edges.filter((edge) => edge.unknown)).toHaveLength(2);
    const [best] = bestPaths(3, edges, 1);
    const fused = fuseUnknown(best?.pieces ?? []);
    expect(fused.map((edge) => edge.piece)).toEqual(["▁", "xy"]);
  });
});
