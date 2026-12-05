import { describe, expect, it } from "vitest";
import { INITIAL_LAB_STATE, isDirty, labReducer, type LabAction, type LabState } from "./lab-state";

const run = (actions: readonly LabAction[], state: LabState = INITIAL_LAB_STATE) => actions.reduce(labReducer, state);

describe("input", () => {
  it("edits the draft without changing the results until Run", () => {
    const edited = run([{ type: "edit", text: "hello" }]);
    expect(edited.draft).toBe("hello");
    expect(edited.text).toBe(INITIAL_LAB_STATE.text);
    expect(isDirty(edited)).toBe(true);

    const ran = labReducer(edited, { type: "run" });
    expect(ran.text).toBe("hello");
    expect(isDirty(ran)).toBe(false);
  });

  it("loads a preset and runs it immediately", () => {
    const state = run([{ type: "selectToken", index: 2, chunkIndex: 1 }, { type: "loadPreset", text: "नमस्ते" }]);
    expect(state.draft).toBe("नमस्ते");
    expect(state.text).toBe("नमस्ते");
    expect(state.selectedToken).toBeNull();
  });

  it("clears only the editor", () => {
    const state = run([{ type: "clear" }]);
    expect(state.draft).toBe("");
    expect(state.text).toBe(INITIAL_LAB_STATE.text);
  });

  it("resets everything", () => {
    const state = run([
      { type: "loadPreset", text: "x" },
      { type: "selectAlgorithm", algorithm: "unigram" },
      { type: "selectStage", stage: "ids" },
      { type: "reset" },
    ]);
    expect(state).toEqual(INITIAL_LAB_STATE);
  });
});

describe("algorithm switching", () => {
  it("switches algorithm and clears result-dependent state", () => {
    const state = run([
      { type: "selectToken", index: 3, chunkIndex: 2 },
      { type: "bpeStep", target: "next", total: 5 },
      { type: "selectAlgorithm", algorithm: "wordpiece" },
    ]);
    expect(state.algorithm).toBe("wordpiece");
    expect(state.selectedToken).toBeNull();
    expect(state.bpeStep).toBe(0);
    expect(state.focusChunk).toBe(0);
  });

  it("keeps state when the same algorithm is chosen again", () => {
    const before = run([{ type: "selectToken", index: 1, chunkIndex: 0 }]);
    expect(labReducer(before, { type: "selectAlgorithm", algorithm: "bpe" })).toBe(before);
  });

  it("switches BPE between characters and bytes", () => {
    const state = run([{ type: "bpeStep", target: "end", total: 4 }, { type: "setBpeMode", mode: "byte" }]);
    expect(state.bpeMode).toBe("byte");
    expect(state.bpeStep).toBe(0);
  });
});

describe("token selection and pipeline stages", () => {
  it("selects a token, focuses its chunk, and toggles off on a second press", () => {
    const selected = run([{ type: "selectToken", index: 4, chunkIndex: 2 }]);
    expect(selected.selectedToken).toBe(4);
    expect(selected.focusChunk).toBe(2);
    expect(labReducer(selected, { type: "selectToken", index: 4, chunkIndex: 2 }).selectedToken).toBeNull();
    expect(labReducer(selected, { type: "clearSelection" }).selectedToken).toBeNull();
  });

  it("selects a pipeline stage", () => {
    expect(run([{ type: "selectStage", stage: "normalization" }]).stage).toBe("normalization");
  });
});

describe("BPE step navigation", () => {
  const total = 3;

  it("moves forward and back within bounds", () => {
    expect(run([{ type: "bpeStep", target: "previous", total }]).bpeStep).toBe(0);
    const forward = run([
      { type: "bpeStep", target: "next", total },
      { type: "bpeStep", target: "next", total },
      { type: "bpeStep", target: "next", total },
      { type: "bpeStep", target: "next", total },
    ]);
    expect(forward.bpeStep).toBe(3);
    expect(labReducer(forward, { type: "bpeStep", target: "previous", total }).bpeStep).toBe(2);
  });

  it("jumps to the start, the end and any step", () => {
    expect(run([{ type: "bpeStep", target: "end", total }]).bpeStep).toBe(3);
    expect(run([{ type: "bpeStep", target: 2, total }]).bpeStep).toBe(2);
    expect(run([{ type: "bpeStep", target: 99, total }]).bpeStep).toBe(3);
    expect(run([{ type: "bpeStep", target: "end", total }, { type: "bpeStep", target: "start", total }]).bpeStep).toBe(0);
  });

  it("plays one step per tick and stops at the end", () => {
    let state = run([{ type: "play", total }]);
    expect(state.playing).toBe(true);
    state = run([{ type: "tick", total }, { type: "tick", total }], state);
    expect(state.bpeStep).toBe(2);
    expect(state.playing).toBe(true);
    state = labReducer(state, { type: "tick", total });
    expect(state.bpeStep).toBe(3);
    expect(state.playing).toBe(false);
    expect(labReducer(state, { type: "tick", total }).bpeStep).toBe(3);
  });

  it("pauses, and manual steps stop playback", () => {
    expect(run([{ type: "play", total }, { type: "pause" }]).playing).toBe(false);
    expect(run([{ type: "play", total }, { type: "bpeStep", target: "next", total }]).playing).toBe(false);
  });

  it("replays from the start when played at the end, and ignores play with no merges", () => {
    const replay = run([{ type: "bpeStep", target: "end", total }, { type: "play", total }]);
    expect(replay).toMatchObject({ bpeStep: 0, playing: true });
    expect(run([{ type: "play", total: 0 }]).playing).toBe(false);
  });

  it("resets the step when new text runs", () => {
    const state = run([{ type: "bpeStep", target: "end", total }, { type: "edit", text: "new" }, { type: "run" }]);
    expect(state.bpeStep).toBe(0);
  });
});
