import { describe, expect, it } from "vitest";
import { LAB_PRESETS } from "../../content/experiments/tokenization/presets";
import { BPE_MAX_MERGES, BPE_TRAINING_TEXT } from "../../content/experiments/tokenization/vocabularies";
import { finalSymbols, symbolBytes, trainBpe } from "./bpe";
import { bpeModel, compareTokenizers, tokenize } from "./lab";
import { codePointsOf, utf8BytesOf } from "./unicode";
import type { AlgorithmId, BpeMode } from "./types";

const RUNS: readonly [AlgorithmId, BpeMode][] = [
  ["bpe", "character"],
  ["bpe", "byte"],
  ["wordpiece", "character"],
  ["unigram", "character"],
  ["word", "character"],
  ["character", "character"],
];

describe("every tokenizer on every preset", () => {
  for (const preset of LAB_PRESETS) {
    for (const [algorithm, mode] of RUNS) {
      it(`${algorithm}/${mode}: ${preset.label}`, () => {
        const result = tokenize(preset.text, algorithm, mode);
        expect(result.tokens.length).toBeGreaterThan(0);
        for (const token of result.tokens) {
          expect(result.vocabulary.entries[token.id]?.id).toBe(token.id);
          expect(token.chunkIndex).toBeLessThan(Math.max(result.preTokens.length, 1));
        }
        expect(result.unknownCount).toBe(result.tokens.filter((token) => token.kind === "unknown").length);
      });
    }
  }
});

describe("tokenize", () => {
  it("BPE pieces join back into the input", () => {
    for (const preset of LAB_PRESETS) {
      const result = tokenize(preset.text, "bpe", "character");
      expect(result.tokens.map((token) => token.source).join("")).toBe(preset.text);
    }
  });

  it("byte-level BPE covers every UTF-8 byte and never needs an unknown token", () => {
    for (const preset of LAB_PRESETS) {
      const result = tokenize(preset.text, "bpe", "byte");
      expect(result.unknownCount).toBe(0);
      if (result.trace.kind !== "bpe") throw new Error("expected a BPE trace");
      const bytes = finalSymbols(result.trace).flatMap((symbols) => symbols.flatMap(symbolBytes));
      expect(bytes).toEqual(utf8BytesOf(preset.text));
    }
  });

  it("byte-level BPE can split one character across tokens", () => {
    const result = tokenize("😀", "bpe", "byte");
    expect(result.tokens.length).toBeGreaterThan(1);
    expect(result.tokens.every((token) => token.kind === "byte")).toBe(true);
  });

  it("character BPE marks characters missing from training as unknown", () => {
    const result = tokenize("😀", "bpe", "character");
    expect(result.tokens).toHaveLength(1);
    expect(result.tokens[0]).toMatchObject({ text: "<unk>", source: "😀", kind: "unknown" });
  });

  it("learns merges from the training text, deterministically", () => {
    const model = bpeModel("character");
    expect(model.merges.length).toBeGreaterThan(20);
    const retrained = trainBpe(BPE_TRAINING_TEXT, { mode: "character", maxMerges: BPE_MAX_MERGES });
    expect(retrained.merges).toEqual(model.merges);
  });

  it("WordPiece lowercases and uses ## continuations", () => {
    const result = tokenize("Tokenization", "wordpiece");
    expect(result.normalized).toBe("tokenization");
    expect(result.tokens.map((token) => token.text)).toEqual(["token", "##ization"]);
    expect(result.tokens.map((token) => token.kind)).toEqual(["subword", "continuation"]);
  });

  it("WordPiece turns an unmatched word into a single [UNK]", () => {
    const result = tokenize("नमस्ते", "wordpiece");
    expect(result.tokens).toHaveLength(1);
    expect(result.tokens[0]).toMatchObject({ text: "[UNK]", source: "नमस्ते" });
  });

  it("Unigram prefers ▁trans + former over the greedy ▁transform + er", () => {
    const result = tokenize("transformer", "unigram");
    expect(result.tokens.map((token) => token.text)).toEqual(["▁trans", "former"]);
    if (result.trace.kind !== "unigram") throw new Error("expected a Unigram trace");
    expect(result.trace.lattices[0]?.greedy.pieces.map((edge) => edge.piece)).toEqual(["▁transform", "er"]);
  });

  it("word-level looks up whole lowercased words", () => {
    const result = tokenize("The tokenization", "word");
    expect(result.tokens.map((token) => token.text)).toEqual(["the", "[UNK]"]);
    expect(result.tokens[1]?.source).toBe("tokenization");
  });

  it("character-level makes one token per code point", () => {
    const text = "Hi 👋🏽 नमस्ते";
    const result = tokenize(text, "character");
    expect(result.tokens).toHaveLength(codePointsOf(text).length);
    expect(result.tokens.filter((token) => token.kind === "unknown")).toHaveLength(2);
  });

  it("handles empty input", () => {
    for (const [algorithm, mode] of RUNS) {
      const result = tokenize("", algorithm, mode);
      expect(result.tokens).toEqual([]);
      expect(result.preTokens).toEqual([]);
    }
  });
});

describe("compareTokenizers", () => {
  it("runs all six configurations on the same text", () => {
    const rows = compareTokenizers("The transformer reads tokens, not words.");
    expect(rows.map((row) => row.config.id)).toEqual(["character", "word", "bpe", "bpe-byte", "wordpiece", "unigram"]);
    const character = rows.find((row) => row.config.id === "character");
    const word = rows.find((row) => row.config.id === "word");
    expect(character && word && character.tokens > word.tokens).toBe(true);
  });
});
