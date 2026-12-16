import { describe, expect, it } from "vitest";
import { showsDraft } from "./number-draft";

describe("showsDraft", () => {
  it("shows nothing typed when not editing", () => {
    expect(showsDraft(null, 1)).toBe(false);
  });

  it("keeps half-typed text visible while the learner is typing", () => {
    for (const draft of ["", "-", "−", "."]) expect(showsDraft(draft, 1), JSON.stringify(draft)).toBe(true);
  });

  it("keeps typed text that matches the stored value", () => {
    expect(showsDraft("-1", -1)).toBe(true);
    expect(showsDraft("3.0", 3)).toBe(true);
    expect(showsDraft("−0.5", -0.5)).toBe(true);
    // Typing towards 0.5: "0" has already stored 0, so "0." still matches.
    expect(showsDraft("0.", 0)).toBe(true);
  });

  it("drops stale text when the value changed some other way", () => {
    // Typed −1, then a preset set the value back to 1.
    expect(showsDraft("-1", 1)).toBe(false);
    // Typed 40, but the value was clamped to 5.
    expect(showsDraft("40", 5)).toBe(false);
  });
});
