import { describe, expect, it } from "vitest";
import { EXAMPLE_EMBEDDINGS, EXAMPLE_VOCABULARY } from "../../content/embeddings/example-data";
import {
  MAX_LOOKUP_INPUT,
  MAX_LOOKUP_TOKENS,
  lookupSequence,
  oneHotLookup,
  positionsUsingRow,
  tokenizeToy,
} from "./lookup";

const vocabulary = EXAMPLE_VOCABULARY;
const table = EXAMPLE_EMBEDDINGS;

describe("tokenizeToy", () => {
  it("maps the running example to the Learn lesson's IDs", () => {
    const { tokens, truncated } = tokenizeToy("the cat and the dog", vocabulary);
    expect(tokens).toEqual([
      { text: "the", id: 1 },
      { text: "cat", id: 2 },
      { text: "and", id: 6 },
      { text: "the", id: 1 },
      { text: "dog", id: 3 },
    ]);
    expect(truncated).toBe(false);
  });

  it("lowercases, so every spelling of “the” gets ID 1", () => {
    const { tokens } = tokenizeToy("The THE the tHe", vocabulary);
    expect(tokens.map((token) => token.id)).toEqual([1, 1, 1, 1]);
  });

  it("splits punctuation off and marks tokens outside the vocabulary", () => {
    const { tokens } = tokenizeToy("The cat sat on the mat.", vocabulary);
    expect(tokens.map((token) => token.text)).toEqual(["the", "cat", "sat", "on", "the", "mat", "."]);
    expect(tokens.map((token) => token.id)).toEqual([1, 2, 4, null, 1, null, null]);
  });

  it("never matches the padding token from typed text", () => {
    expect(tokenizeToy("<pad>", vocabulary).tokens.every((token) => token.id === null)).toBe(true);
  });

  it("handles empty and whitespace-only text", () => {
    expect(tokenizeToy("", vocabulary)).toEqual({ tokens: [], truncated: false });
    expect(tokenizeToy("   \n ", vocabulary)).toEqual({ tokens: [], truncated: false });
  });

  it("keeps at most MAX_LOOKUP_TOKENS tokens and reports truncation", () => {
    const { tokens, truncated } = tokenizeToy(Array.from({ length: 20 }, () => "dog").join(" "), vocabulary);
    expect(tokens).toHaveLength(MAX_LOOKUP_TOKENS);
    expect(truncated).toBe(true);
  });

  it("ignores text past MAX_LOOKUP_INPUT", () => {
    const text = `${"x".repeat(MAX_LOOKUP_INPUT)} cat`;
    expect(tokenizeToy(text, vocabulary).tokens.map((token) => token.text)).toEqual(["x".repeat(MAX_LOOKUP_INPUT)]);
  });
});

describe("lookupSequence", () => {
  const steps = lookupSequence(table, tokenizeToy("the cat and the dog", vocabulary).tokens);

  it("returns one vector per token, in order, equal to the selected rows", () => {
    expect(steps.map((step) => step.position)).toEqual([0, 1, 2, 3, 4]);
    expect(steps.map((step) => step.vector)).toEqual([table[1], table[2], table[6], table[1], table[3]]);
  });

  it("gives repeated tokens the identical row", () => {
    expect(steps[0]?.vector).toBe(steps[3]?.vector);
    expect(positionsUsingRow(steps, 1)).toEqual([0, 3]);
    expect(positionsUsingRow(steps, 5)).toEqual([]);
  });

  it("keeps unknown tokens in place without a vector", () => {
    const withUnknown = lookupSequence(table, tokenizeToy("cat on mat", vocabulary).tokens);
    expect(withUnknown.map((step) => [step.position, step.id, step.vector === null])).toEqual([
      [0, 2, false],
      [1, null, true],
      [2, null, true],
    ]);
  });
});

describe("oneHotLookup", () => {
  it("multiplying a one-hot row by E returns the same row as indexing", () => {
    for (let id = 0; id < table.length; id++) {
      const { oneHot, product } = oneHotLookup(table, id);
      expect(oneHot.reduce((a, b) => a + b, 0)).toBe(1);
      expect(oneHot[id]).toBe(1);
      product.forEach((value, column) => expect(value).toBeCloseTo(table[id]![column]!, 12));
    }
  });

  it("rejects an ID outside the table", () => {
    expect(() => oneHotLookup(table, table.length)).toThrow(RangeError);
  });
});
