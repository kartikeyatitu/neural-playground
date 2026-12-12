import { describe, expect, it } from "vitest";
import { EXAMPLE_EMBEDDINGS, EXAMPLE_VOCABULARY } from "../../../content/embeddings/example-data";
import { EXTENDED_VOCABULARY, LOOKUP_PRESETS } from "../../../content/experiments/embeddings/presets";
import { MAX_LOOKUP_INPUT, tokenizeToy } from "../../../lib/embeddings/lookup";
import {
  DIMENSION_LIMITS,
  INITIAL_DIMENSION_STATE,
  INITIAL_LOOKUP_STATE,
  INITIAL_TABLE_STATE,
  dimensionReducer,
  isTableEdited,
  lookupReducer,
  selectedRowId,
  tableReducer,
} from "./lab-state";

describe("tableReducer", () => {
  it("edits one cell and leaves the shared example data untouched", () => {
    const state = tableReducer(INITIAL_TABLE_STATE, { type: "editCell", row: 2, column: 0, raw: "0.25" });
    expect(state.values[2]).toEqual([0.25, 0.1, -0.4, 0.3]);
    expect(EXAMPLE_EMBEDDINGS[2]).toEqual([0.8, 0.1, -0.4, 0.3]);
    expect(isTableEdited(state)).toBe(true);
  });

  it("ignores half-typed, invalid and out-of-range edits", () => {
    for (const raw of ["", "-", "abc", "1e5"]) {
      expect(tableReducer(INITIAL_TABLE_STATE, { type: "editCell", row: 2, column: 0, raw })).toBe(INITIAL_TABLE_STATE);
    }
    expect(tableReducer(INITIAL_TABLE_STATE, { type: "editCell", row: 99, column: 0, raw: "1" })).toBe(INITIAL_TABLE_STATE);
    expect(tableReducer(INITIAL_TABLE_STATE, { type: "editCell", row: 2, column: 4, raw: "1" })).toBe(INITIAL_TABLE_STATE);
  });

  it("does not report an edit when the value is unchanged", () => {
    expect(tableReducer(INITIAL_TABLE_STATE, { type: "editCell", row: 2, column: 0, raw: "0.80" })).toBe(INITIAL_TABLE_STATE);
  });

  it("resets to the example values", () => {
    const edited = tableReducer(INITIAL_TABLE_STATE, { type: "editCell", row: 1, column: 1, raw: "1" });
    const reset = tableReducer(edited, { type: "resetTable" });
    expect(reset.values).toBe(EXAMPLE_EMBEDDINGS);
    expect(isTableEdited(reset)).toBe(false);
  });
});

describe("lookupReducer", () => {
  it("starts on “cat” in “the cat and the dog”", () => {
    const ids = tokenizeToy(INITIAL_LOOKUP_STATE.text, EXAMPLE_VOCABULARY).tokens.map((token) => token.id);
    expect(selectedRowId(INITIAL_LOOKUP_STATE.selection, ids)).toBe(2);
  });

  it("clears the selection when the text changes, and caps its length", () => {
    const state = lookupReducer(INITIAL_LOOKUP_STATE, { type: "setText", text: "x".repeat(500) });
    expect(state.selection).toBeNull();
    expect(state.text).toHaveLength(MAX_LOOKUP_INPUT);
  });

  it("toggles a position or a row on repeated selection", () => {
    let state = lookupReducer(INITIAL_LOOKUP_STATE, { type: "selectPosition", position: 3 });
    expect(state.selection).toEqual({ kind: "position", position: 3 });
    state = lookupReducer(state, { type: "selectPosition", position: 3 });
    expect(state.selection).toBeNull();
    state = lookupReducer(state, { type: "selectRow", id: 5 });
    expect(state.selection).toEqual({ kind: "row", id: 5 });
    state = lookupReducer(state, { type: "selectRow", id: 5 });
    expect(state.selection).toBeNull();
  });

  it("ignores invalid positions and rows", () => {
    expect(lookupReducer(INITIAL_LOOKUP_STATE, { type: "selectPosition", position: -1 })).toBe(INITIAL_LOOKUP_STATE);
    expect(lookupReducer(INITIAL_LOOKUP_STATE, { type: "selectRow", id: 1.5 })).toBe(INITIAL_LOOKUP_STATE);
  });

  it("clears the selection on request", () => {
    expect(lookupReducer(INITIAL_LOOKUP_STATE, { type: "clearSelection" }).selection).toBeNull();
  });
});

describe("selectedRowId", () => {
  const ids = [1, 2, null, 1];

  it("resolves a position to its token's row, and a row to itself", () => {
    expect(selectedRowId({ kind: "position", position: 3 }, ids)).toBe(1);
    expect(selectedRowId({ kind: "row", id: 6 }, ids)).toBe(6);
    expect(selectedRowId(null, ids)).toBeNull();
  });

  it("returns null for an unknown token or a position past the end", () => {
    expect(selectedRowId({ kind: "position", position: 2 }, ids)).toBeNull();
    expect(selectedRowId({ kind: "position", position: 9 }, ids)).toBeNull();
  });
});

describe("dimensionReducer", () => {
  it("starts at the example table's 7 × 4", () => {
    expect(INITIAL_DIMENSION_STATE).toEqual({ v: 7, d: 4 });
  });

  it("clamps V and d to readable limits", () => {
    expect(dimensionReducer(INITIAL_DIMENSION_STATE, { type: "setV", value: 100 }).v).toBe(DIMENSION_LIMITS.v.max);
    expect(dimensionReducer(INITIAL_DIMENSION_STATE, { type: "setV", value: 0 }).v).toBe(DIMENSION_LIMITS.v.min);
    expect(dimensionReducer(INITIAL_DIMENSION_STATE, { type: "setD", value: 9.4 }).d).toBe(9);
    expect(dimensionReducer(INITIAL_DIMENSION_STATE, { type: "setD", value: Number.NaN }).d).toBe(DIMENSION_LIMITS.d.min);
  });
});

describe("lookup presets", () => {
  it("each demonstrate what they claim", () => {
    const tokenize = (id: string) =>
      tokenizeToy(LOOKUP_PRESETS.find((preset) => preset.id === id)?.text ?? "", EXAMPLE_VOCABULARY).tokens;
    expect(tokenize("repeated").filter((token) => token.id === 1)).toHaveLength(2);
    expect(tokenize("case").filter((token) => token.id === 1)).toHaveLength(2);
    expect(tokenize("unknown").some((token) => token.id === null)).toBe(true);
    expect(tokenize("same").map((token) => token.id)).toEqual([3, 3, 3]);
  });
});

describe("matrix size presets", () => {
  it("label enough rows for the largest V, starting with the example vocabulary", () => {
    expect(EXTENDED_VOCABULARY.length).toBeGreaterThanOrEqual(DIMENSION_LIMITS.v.max);
    expect(EXTENDED_VOCABULARY.slice(0, EXAMPLE_VOCABULARY.length)).toEqual([...EXAMPLE_VOCABULARY]);
  });
});

describe("extended vocabulary", () => {
  it("does not contain the words the “Unknown words” example relies on being missing", () => {
    const unknown = tokenizeToy(LOOKUP_PRESETS.find((preset) => preset.id === "unknown")?.text ?? "", EXAMPLE_VOCABULARY)
      .tokens.filter((token) => token.id === null)
      .map((token) => token.text);
    expect(unknown.length).toBeGreaterThan(0);
    for (const word of unknown) expect(EXTENDED_VOCABULARY).not.toContain(word);
  });
});
