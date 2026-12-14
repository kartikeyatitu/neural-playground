import { describe, expect, it } from "vitest";
import { INITIAL_PROGRESS, isLessonComplete, progressReducer } from "./course-progress-state";

describe("progressReducer", () => {
  it("marks lessons complete once, in the order completed", () => {
    let state = progressReducer(INITIAL_PROGRESS, { type: "complete", lessonId: "vectors" });
    state = progressReducer(state, { type: "complete", lessonId: "how-this-lab-works" });
    expect(state.completed).toEqual(["vectors", "how-this-lab-works"]);
    expect(progressReducer(state, { type: "complete", lessonId: "vectors" })).toBe(state);
  });

  it("ignores blank lesson IDs", () => {
    expect(progressReducer(INITIAL_PROGRESS, { type: "complete", lessonId: " " })).toBe(INITIAL_PROGRESS);
  });

  it("resets", () => {
    const done = progressReducer(INITIAL_PROGRESS, { type: "complete", lessonId: "vectors" });
    expect(progressReducer(done, { type: "reset" })).toEqual(INITIAL_PROGRESS);
    expect(progressReducer(INITIAL_PROGRESS, { type: "reset" })).toBe(INITIAL_PROGRESS);
  });

  it("answers whether a lesson is complete", () => {
    const done = progressReducer(INITIAL_PROGRESS, { type: "complete", lessonId: "vectors" });
    expect(isLessonComplete(done, "vectors")).toBe(true);
    expect(isLessonComplete(done, "similarity")).toBe(false);
  });
});
