import { describe, expect, it } from "vitest";
import { EXAMPLE_POSITIONS } from "../../../content/embeddings/example-data";
import {
  COMPARE_LIMITS,
  FREQUENCY_LIMITS,
  INITIAL_COMPARE_STATE,
  INITIAL_FREQUENCY_STATE,
  INITIAL_LEARNED_STATE,
  INITIAL_ORDER_STATE,
  INITIAL_SINUSOIDAL_STATE,
  LEARNED_MAX_POSITION,
  MAX_ORDER_TOKENS,
  SINUSOIDAL_LIMITS,
  compareReducer,
  frequencyReducer,
  learnedReducer,
  orderReducer,
  reorderIndices,
  sinusoidalReducer,
  type OrderAction,
  type OrderState,
} from "./lab-state";

const run = (state: OrderState, ...actions: OrderAction[]) => actions.reduce(orderReducer, state);

describe("sequence order", () => {
  it("builds B from A by reversing, swapping the ends or rotating", () => {
    expect(reorderIndices("reverse", 4)).toEqual([3, 2, 1, 0]);
    expect(reorderIndices("swap-ends", 4)).toEqual([3, 1, 2, 0]);
    expect(reorderIndices("rotate", 4)).toEqual([1, 2, 3, 0]);
    expect(reorderIndices("reverse", 1)).toEqual([0]);
  });

  it("appends tokens up to the limit and removes them down to one", () => {
    let state = INITIAL_ORDER_STATE;
    for (let i = 0; i < 10; i += 1) state = orderReducer(state, { type: "append", token: "the" });
    expect(state.tokens).toHaveLength(MAX_ORDER_TOKENS);
    for (let i = 0; i < 10; i += 1) state = orderReducer(state, { type: "removeAt", index: 0 });
    expect(state.tokens).toHaveLength(1);
  });

  it("moves a token left or right, never past either end", () => {
    expect(run(INITIAL_ORDER_STATE, { type: "move", index: 0, by: 1 }).tokens).toEqual(["bites", "dog", "man"]);
    expect(run(INITIAL_ORDER_STATE, { type: "move", index: 2, by: -1 }).tokens).toEqual(["dog", "man", "bites"]);
    expect(run(INITIAL_ORDER_STATE, { type: "move", index: 0, by: -1 })).toBe(INITIAL_ORDER_STATE);
    expect(run(INITIAL_ORDER_STATE, { type: "move", index: 2, by: 1 })).toBe(INITIAL_ORDER_STATE);
  });

  it("loads presets, switches options and resets", () => {
    const state = run(
      INITIAL_ORDER_STATE,
      { type: "loadPreset", id: "repeated" },
      { type: "setReorder", reorder: "rotate" },
      { type: "setPositions", positions: "learned" },
    );
    expect(state).toEqual({ tokens: ["the", "dog", "bites", "the", "man"], reorder: "rotate", positions: "learned" });
    expect(run(state, { type: "loadPreset", id: "nope" })).toBe(state);
    expect(run(state, { type: "reset" })).toBe(INITIAL_ORDER_STATE);
  });

  it("ignores invalid indices", () => {
    expect(run(INITIAL_ORDER_STATE, { type: "removeAt", index: 7 })).toBe(INITIAL_ORDER_STATE);
    expect(run(INITIAL_ORDER_STATE, { type: "removeAt", index: 0.5 })).toBe(INITIAL_ORDER_STATE);
  });
});

describe("sinusoidal matrix", () => {
  it("clamps length and d, and keeps the selection inside them", () => {
    const state = sinusoidalReducer({ ...INITIAL_SINUSOIDAL_STATE, position: 30, dimension: 15 }, { type: "setLength", value: 10 });
    expect(state.length).toBe(10);
    expect(state.position).toBe(9);
    const narrower = sinusoidalReducer(state, { type: "setD", value: 4 });
    expect(narrower.d).toBe(4);
    expect(narrower.dimension).toBe(3);
    expect(sinusoidalReducer(state, { type: "setLength", value: 999 }).length).toBe(SINUSOIDAL_LIMITS.length.max);
    expect(sinusoidalReducer(state, { type: "setD", value: 0 }).d).toBe(SINUSOIDAL_LIMITS.d.min);
  });

  it("selects a cell, clamped to the table", () => {
    expect(sinusoidalReducer(INITIAL_SINUSOIDAL_STATE, { type: "selectCell", position: 5, dimension: 7 })).toMatchObject({ position: 5, dimension: 7 });
    expect(sinusoidalReducer(INITIAL_SINUSOIDAL_STATE, { type: "selectCell", position: 99, dimension: 99 })).toMatchObject({ position: 31, dimension: 15 });
  });

  it("ignores values that are not numbers", () => {
    expect(sinusoidalReducer(INITIAL_SINUSOIDAL_STATE, { type: "setPosition", value: Number.NaN })).toBe(INITIAL_SINUSOIDAL_STATE);
    expect(sinusoidalReducer(INITIAL_SINUSOIDAL_STATE, { type: "setD", value: Number.NaN })).toBe(INITIAL_SINUSOIDAL_STATE);
  });
});

describe("frequencies", () => {
  it("keeps d even and within limits", () => {
    expect(frequencyReducer(INITIAL_FREQUENCY_STATE, { type: "setD", value: 9 }).d % 2).toBe(0);
    expect(frequencyReducer(INITIAL_FREQUENCY_STATE, { type: "setD", value: 1000 }).d).toBe(FREQUENCY_LIMITS.d.max);
  });

  it("drops dimensions that no longer exist when d shrinks, keeping at least one", () => {
    const state = frequencyReducer({ ...INITIAL_FREQUENCY_STATE, selected: [10, 12], focus: 12 }, { type: "setD", value: 8 });
    expect(state.selected).toEqual([0]);
    expect(state.focus).toBe(0);
  });

  it("compares up to three dimensions and focuses the one just added", () => {
    let state = frequencyReducer(INITIAL_FREQUENCY_STATE, { type: "toggle", dimension: 8 });
    expect(state.selected).toEqual([0, 4, 8]);
    expect(state.focus).toBe(8);
    expect(frequencyReducer(state, { type: "toggle", dimension: 2 })).toBe(state);
    state = frequencyReducer(state, { type: "toggle", dimension: 8 });
    expect(state.selected).toEqual([0, 4]);
    expect(state.focus).toBe(0);
  });

  it("never removes the last selected dimension, and focuses only selected ones", () => {
    const single = { ...INITIAL_FREQUENCY_STATE, selected: [3], focus: 3 };
    expect(frequencyReducer(single, { type: "toggle", dimension: 3 })).toBe(single);
    expect(frequencyReducer(INITIAL_FREQUENCY_STATE, { type: "focus", dimension: 4 }).focus).toBe(4);
    expect(frequencyReducer(INITIAL_FREQUENCY_STATE, { type: "focus", dimension: 5 })).toBe(INITIAL_FREQUENCY_STATE);
    expect(frequencyReducer(INITIAL_FREQUENCY_STATE, { type: "toggle", dimension: 16 })).toBe(INITIAL_FREQUENCY_STATE);
  });

  it("clamps the span", () => {
    expect(frequencyReducer(INITIAL_FREQUENCY_STATE, { type: "setSpan", value: 1 }).span).toBe(FREQUENCY_LIMITS.span.min);
  });
});

describe("learned table", () => {
  it("edits one cell and leaves the shared example data untouched", () => {
    const state = learnedReducer(INITIAL_LEARNED_STATE, { type: "setCell", row: 1, column: 2, raw: "0.5" });
    expect(state.table[1]?.[2]).toBe(0.5);
    expect(EXAMPLE_POSITIONS[1]?.[2]).toBe(0.05);
    expect(state.table[0]).toBe(INITIAL_LEARNED_STATE.table[0]);
  });

  it("ignores half-typed values and cells outside the table, and clamps to ±1", () => {
    expect(learnedReducer(INITIAL_LEARNED_STATE, { type: "setCell", row: 1, column: 2, raw: "-" })).toBe(INITIAL_LEARNED_STATE);
    expect(learnedReducer(INITIAL_LEARNED_STATE, { type: "setCell", row: 9, column: 0, raw: "1" })).toBe(INITIAL_LEARNED_STATE);
    expect(learnedReducer(INITIAL_LEARNED_STATE, { type: "setCell", row: 0, column: 0, raw: "5" }).table[0]?.[0]).toBe(1);
  });

  it("allows positions past the table's end, to show that they have no row", () => {
    const state = learnedReducer(INITIAL_LEARNED_STATE, { type: "setPosition", value: 6 });
    expect(state.position).toBe(6);
    expect(learnedReducer(state, { type: "setPosition", value: 99 }).position).toBe(LEARNED_MAX_POSITION);
  });

  it("randomises with a new seed each time and returns to the example", () => {
    const first = learnedReducer(INITIAL_LEARNED_STATE, { type: "randomise" });
    const second = learnedReducer(first, { type: "randomise" });
    expect(first.source).toBe("random");
    expect(second.seed).toBe(first.seed + 1);
    expect(second.table).not.toEqual(first.table);
    expect(learnedReducer(second, { type: "loadExample" }).table).toBe(EXAMPLE_POSITIONS);
  });

  it("selects real tokens only, never the padding row", () => {
    expect(learnedReducer(INITIAL_LEARNED_STATE, { type: "setToken", id: 3 }).token).toBe(3);
    expect(learnedReducer(INITIAL_LEARNED_STATE, { type: "setToken", id: 0 })).toBe(INITIAL_LEARNED_STATE);
    expect(learnedReducer(INITIAL_LEARNED_STATE, { type: "setToken", id: 7 })).toBe(INITIAL_LEARNED_STATE);
  });
});

describe("method comparison", () => {
  it("sets tokens and clamps positions and the shift", () => {
    let state = compareReducer(INITIAL_COMPARE_STATE, { type: "setToken", slot: "second", id: 5 });
    expect(state.second).toBe(5);
    state = compareReducer(state, { type: "setPosition", slot: "j", value: 50 });
    expect(state.j).toBe(COMPARE_LIMITS.position);
    state = compareReducer(state, { type: "setShift", value: -3 });
    expect(state.shift).toBe(0);
    expect(compareReducer(state, { type: "setToken", slot: "first", id: 0 })).toBe(state);
    expect(compareReducer(state, { type: "reset" })).toBe(INITIAL_COMPARE_STATE);
  });
});
