import { describe, expect, it } from "vitest";
import { ropeAttentionScore } from "../../../lib/positional/rope";
import { COORDINATE_LIMIT, INITIAL_ROPE_STATE, MAX_ROPE_POSITION, MAX_SHIFT, ropeReducer, shiftRows } from "./rope-state";

describe("ropeReducer", () => {
  it("starts from the lesson's 4D example", () => {
    expect(INITIAL_ROPE_STATE.query).toEqual([1, 0.5, 0.2, -0.4]);
    expect(INITIAL_ROPE_STATE.key).toEqual([0.8, 0.6, -0.3, 0.5]);
  });

  it("edits one coordinate, clears the preset label, and clamps to ±2", () => {
    const state = ropeReducer(INITIAL_ROPE_STATE, { type: "setCoordinate", vector: "key", index: 1, raw: "-0.25" });
    expect(state.key).toEqual([0.8, -0.25, -0.3, 0.5]);
    expect(state.preset).toBeNull();
    expect(ropeReducer(state, { type: "setCoordinate", vector: "query", index: 0, raw: "9" }).query[0]).toBe(COORDINATE_LIMIT);
  });

  it("ignores half-typed text and coordinates that do not exist", () => {
    expect(ropeReducer(INITIAL_ROPE_STATE, { type: "setCoordinate", vector: "query", index: 0, raw: "−" })).toBe(INITIAL_ROPE_STATE);
    expect(ropeReducer(INITIAL_ROPE_STATE, { type: "setCoordinate", vector: "query", index: 4, raw: "1" })).toBe(INITIAL_ROPE_STATE);
  });

  it("clamps positions and the shift to whole numbers in range", () => {
    expect(ropeReducer(INITIAL_ROPE_STATE, { type: "setPosition", which: "m", value: 7.6 }).m).toBe(8);
    expect(ropeReducer(INITIAL_ROPE_STATE, { type: "setPosition", which: "n", value: 1e9 }).n).toBe(MAX_ROPE_POSITION);
    expect(ropeReducer(INITIAL_ROPE_STATE, { type: "setPosition", which: "n", value: -4 }).n).toBe(0);
    expect(ropeReducer(INITIAL_ROPE_STATE, { type: "setShift", value: 5000 }).shift).toBe(MAX_SHIFT);
  });

  it("grows and shrinks d, keeping existing coordinates and the selected pair in range", () => {
    const edited = ropeReducer(INITIAL_ROPE_STATE, { type: "setCoordinate", vector: "query", index: 0, raw: "1.5" });
    const wide = ropeReducer({ ...edited, pair: 1 }, { type: "setD", d: 8 });
    expect(wide.query).toEqual([1.5, 0.5, 0.2, -0.4, 0.6, 0.3, -0.5, 0.8]);
    expect(wide.pair).toBe(1);
    const narrow = ropeReducer({ ...wide, pair: 3 }, { type: "setD", d: 2 });
    expect(narrow.query).toEqual([1.5, 0.5]);
    expect(narrow.pair).toBe(0);
    expect(ropeReducer(INITIAL_ROPE_STATE, { type: "setD", d: 5 })).toBe(INITIAL_ROPE_STATE);
  });

  it("accepts only the offered bases, pairings and pairs", () => {
    expect(ropeReducer(INITIAL_ROPE_STATE, { type: "setBase", base: 100 }).base).toBe(100);
    expect(ropeReducer(INITIAL_ROPE_STATE, { type: "setBase", base: 7 })).toBe(INITIAL_ROPE_STATE);
    expect(ropeReducer(INITIAL_ROPE_STATE, { type: "setPairing", pairing: "split-half" }).pairing).toBe("split-half");
    expect(ropeReducer(INITIAL_ROPE_STATE, { type: "setPair", pair: 1 }).pair).toBe(1);
    expect(ropeReducer(INITIAL_ROPE_STATE, { type: "setPair", pair: 2 })).toBe(INITIAL_ROPE_STATE);
  });

  it("loads presets at the current dimension", () => {
    const state = ropeReducer({ ...INITIAL_ROPE_STATE, d: 2, query: [1, 1], key: [1, 1] }, { type: "loadPreset", id: "perpendicular" });
    expect(state.query).toEqual([1, 0]);
    expect(state.key).toEqual([0, 1]);
    expect(state.preset).toBe("perpendicular");
  });
});

describe("shiftRows (common-position-shift invariance)", () => {
  it("moves both positions together by several shifts, without duplicates", () => {
    expect(shiftRows({ m: 2, n: 5, shift: 10 })).toEqual([
      { m: 2, n: 5, shift: 0 },
      { m: 12, n: 15, shift: 10 },
      { m: 102, n: 105, shift: 100 },
      { m: 1002, n: 1005, shift: 1000 },
    ]);
  });

  it("gives one RoPE score for every row, because the offset never changes", () => {
    const { query, key } = INITIAL_ROPE_STATE;
    const scores = shiftRows({ m: 2, n: 5, shift: 37 }).map((row) => ropeAttentionScore(query, key, row.m, row.n));
    for (const score of scores) expect(score).toBeCloseTo(scores[0] ?? NaN, 9);
  });
});
