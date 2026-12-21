import { describe, expect, it } from "vitest";
import { compareTokenizers } from "../../lib/tokenization/lab";
import { utf8BytesOf } from "../../lib/tokenization/unicode";
import { FIG_BPE_TRAINING, FIG_BYTES, FIG_GRANULARITY, FIG_PADDING, FIG_VOCABULARY_SIZE, FIG_WORDPIECE } from "./lesson-figures";
import type { TokenizationFigure } from "./figure-types";

function as<K extends TokenizationFigure["kind"]>(figure: TokenizationFigure, kind: K): Extract<TokenizationFigure, { kind: K }> {
  if (figure.kind !== kind) throw new Error(`expected ${kind}, got ${figure.kind}`);
  return figure as Extract<TokenizationFigure, { kind: K }>;
}

describe("Tokenization lesson figures", () => {
  it("granularity: the counts are the lab tokenizers' own, and the word-level split loses unseen words", () => {
    const figure = as(FIG_GRANULARITY, "granularity");
    const lab = compareTokenizers(figure.text);
    const count = (label: string) => lab.find((row) => row.config.label === label)?.tokens;
    expect(figure.variants.map((v) => v.tokens.length)).toEqual([count("Character-level"), count("Word-level"), count("BPE (characters)"), count("WordPiece")]);
    expect(figure.variants[1]?.tokens.some((t) => t.unknown)).toBe(true);
    expect(figure.variants[2]?.tokens.some((t) => t.unknown)).toBe(false);
    expect(figure.variants[0]?.tokens.map((t) => t.text).join("")).toBe(figure.text);
  });

  it("BPE training: the start state and the merges match the lesson's worked example", () => {
    const { steps } = as(FIG_BPE_TRAINING, "bpeTraining");
    expect(steps[0]?.pairs[0]).toMatchObject({ left: "u", right: "g", count: 20, chosen: false });
    expect(steps.slice(1, 4).map((s) => s.pairs.find((p) => p.chosen)?.count)).toEqual([20, 16, 15]);
    expect(steps[1]?.vocabulary.filter((t) => t.fresh).map((t) => t.text)).toEqual(["ug"]);
    expect(steps[3]?.words.map((w) => w.symbols.map((t) => t.text).join("·"))).toEqual(["hug", "p·ug", "p·un", "b·un", "hug·s"]);
    // every step's corpus still spells the original words
    for (const step of steps) expect(step.words.map((w) => w.symbols.map((t) => t.text).join(""))).toEqual(["hug", "pug", "pun", "bun", "hugs"]);
  });

  it("vocabulary size: more merges never lengthen the sequence, and the pieces always spell the text", () => {
    const { points, text } = as(FIG_VOCABULARY_SIZE, "vocabularySize");
    for (let i = 1; i < points.length; i++) {
      expect(points[i]?.vocabularySize).toBeGreaterThan(points[i - 1]?.vocabularySize ?? Infinity);
      expect(points[i]?.tokens.length).toBeLessThanOrEqual(points[i - 1]?.tokens.length ?? 0);
    }
    for (const p of points) expect(p.tokens.map((t) => t.text).join("")).toBe(text);
    expect(points[0]?.tokens.length).toBe(Array.from(text).length); // no merges: one token per character
  });

  it("bytes: every character's bytes are its UTF-8 encoding", () => {
    const { characters, text } = as(FIG_BYTES, "bytes");
    expect(characters.map((c) => c.char).join("")).toBe(text);
    expect(characters.flatMap((c) => c.bytes).length).toBe(utf8BytesOf(text).length);
    expect(characters.map((c) => c.bytes.length)).toEqual([1, 1, 1, 2, 1, 4]);
    expect(characters.at(-1)?.bytes.map((b) => b.role)).toEqual(["lead", "continuation", "continuation", "continuation"]);
  });

  it("WordPiece: longest match first ends in token ##izer ##s, trying shorter candidates after each miss", () => {
    const { attempts } = as(FIG_WORDPIECE, "wordpiece");
    expect(attempts.at(-1)?.pieces).toEqual(["token", "##izer", "##s"]);
    expect(attempts[0]).toMatchObject({ start: 0, end: 10, found: false });
    for (let i = 1; i < attempts.length; i++) {
      const before = attempts[i - 1];
      const now = attempts[i];
      if (before && now && !before.found) expect(now.end).toBe(before.end - 1);
    }
  });

  it("padding: rows share one length, specials frame each row, and the mask is 0 exactly on [PAD]", () => {
    const { rows } = as(FIG_PADDING, "padding");
    const length = rows[0]?.tokens.length;
    for (const row of rows) {
      expect(row.tokens).toHaveLength(length ?? 0);
      expect(row.mask).toHaveLength(length ?? 0);
      expect(row.tokens[0]?.text).toBe("[CLS]");
      row.tokens.forEach((t, i) => expect(row.mask[i]).toBe(t.text === "[PAD]" ? 0 : 1));
    }
    expect(rows.some((row) => row.mask.includes(0))).toBe(true);
  });
});
