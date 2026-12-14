import { describe, expect, it } from "vitest";
import { EXAMPLE_EMBEDDINGS, EXAMPLE_POSITIONS } from "../../content/embeddings/example-data";
import { addPositions } from "./positional";
import { lookupRows } from "./vector-math";

const rows = lookupRows(EXAMPLE_EMBEDDINGS, [1, 2, 6, 1, 3]); // the cat and the dog

describe("addPositions", () => {
  it("adds each position's row to that position's token vector (worked by hand)", () => {
    const x = addPositions(rows, EXAMPLE_POSITIONS);
    // the + P[0] = [0.10+0.05, −0.30+0, 0.20+0.10, 0.05−0.05]
    [0.15, -0.3, 0.3, 0].forEach((v, i) => expect(x[0]?.[i]).toBeCloseTo(v, 12));
    // the + P[3] = [0.10+0.10, −0.30−0.05, 0.20−0.05, 0.05+0.05]
    [0.2, -0.35, 0.15, 0.1].forEach((v, i) => expect(x[3]?.[i]).toBeCloseTo(v, 12));
  });

  it("gives identical tokens different inputs at different positions", () => {
    expect(rows[0]).toEqual(rows[3]);
    const x = addPositions(rows, EXAMPLE_POSITIONS);
    expect(x[0]).not.toEqual(x[3]);
  });

  it("rejects sequences longer than the table and mismatched dimensions", () => {
    expect(() => addPositions([...rows, rows[0]!], EXAMPLE_POSITIONS)).toThrow(RangeError);
    expect(() => addPositions([[1, 2]], [[1, 2, 3]])).toThrow(RangeError);
  });

  it("returns an empty input for an empty sequence and never changes its inputs", () => {
    expect(addPositions([], EXAMPLE_POSITIONS)).toEqual([]);
    const before = JSON.stringify(EXAMPLE_POSITIONS);
    addPositions(rows, EXAMPLE_POSITIONS);
    expect(JSON.stringify(EXAMPLE_POSITIONS)).toBe(before);
  });
});
